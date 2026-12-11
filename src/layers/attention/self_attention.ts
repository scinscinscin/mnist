import { Matrix, MatrixSerialized } from "../../matrix";
import {
  Description,
  Layer,
  LayerPropogationOutput,
  Patch,
  Tensor,
  Tensor2D,
  Tensor3D,
  register_layer,
  validate_step_mask,
} from "../../network";
import type { Optimizer } from "../../loss/adamw";
import { Seed, create_seed, mulberry32 } from "../../utils/rng";

// Multi-head scaled dot-product self-attention over a whole sequence. The input is a
// Tensor3D of T steps, each a 1 x input_size row, and the output is T steps of
// 1 x input_size: whatever the input dimensions are, the layer preserves them.
//
// Each head h owns its own W_q, W_k, W_v of shape input_size x d (no bias), so
// its sub-layer is the scaled dot product
//   O_h = softmax((Q K^T) / sqrt(d)) V,   Q = X W_q, K = X W_k, V = X W_v
// where X is the T x input_size matrix of the stacked steps. The n head outputs
// (each T x d) are concatenated per step into O (T x n * d), then projected
// back to the input dimension by W_o (n * d x input_size):
//   Y = O W_o
//
// When dropout_rate is in (0, 1], each head's attention matrix (after the
// padding mask) is additionally subjected to inverted dropout: every entry is
// kept with probability 1 - dropout_rate and the kept entries are rescaled by
// 1 / (1 - dropout_rate), so the expectation of the dropped matrix equals the
// original. The per-entry mask is stored with the forward activations and
// reused in get_updates, so the gradients flow through exactly the same mask.
// A dropout_rate of 0 disables this and the layer behaves exactly as before.
//
// Backpropagation follows the codebase convention: the incoming "error" is the
// negative loss gradient (-dL/doutput) and get_updates returns the negative
// gradients (-dL/dW as the patch, -dL/dinput as new_error), so Layer.update /
// the optimizer add them to the weights to descend.
export class SelfAttentionLayer extends Layer<SelfAttentionLayerSerialized> {
  readonly type = "SelfAttentionLayer";
  W_query: Matrix[] = []; // n matrices, each input_size x d
  W_key: Matrix[] = [];
  W_value: Matrix[] = [];
  W_projection: Matrix; // (n * d) x input_size output projection

  // dedicated RNG for the dropout masks, derived from the (already advanced)
  // seed so every layer gets a distinct but deterministic stream; null when
  // dropout is disabled
  private dropout_rng: (() => number) | null = null;

  constructor(
    public readonly input_size: number,
    public readonly head_dim: number,
    public readonly head_count: number,
    seed: Seed,
    public readonly dropout_rate: number = 0,
  ) {
    super();

    if (dropout_rate < 0 || dropout_rate > 1)
      throw new Error(`SelfAttentionLayer dropout_rate must be between 0 and 1, got ${dropout_rate}`);

    const scale = 1 / Math.sqrt(input_size);
    for (let h = 0; h < head_count; h++) {
      this.W_query.push(Matrix.from_uniform(input_size, head_dim, seed, scale));
      this.W_key.push(Matrix.from_uniform(input_size, head_dim, seed, scale));
      this.W_value.push(Matrix.from_uniform(input_size, head_dim, seed, scale));
    }
    this.W_projection = Matrix.from_uniform(
      head_count * head_dim,
      input_size,
      seed,
      1 / Math.sqrt(head_count * head_dim),
    );

    // only set up the dropout stream when it is actually used, so a
    // dropout_rate of 0 leaves the seed stream (and hence all downstream
    // behaviour) untouched
    if (dropout_rate > 0) this.dropout_rng = mulberry32(seed);
  }

  forward(input: Tensor, is_training: boolean, mask?: Tensor2D): SelfAttentionLayerOutput {
    if (input instanceof Tensor3D == false) throw new Error("Input not suitable for SelfAttentionLayer.");

    const input_steps = input.matrix;
    if (input_steps.length === 0) throw new Error("SelfAttentionLayer expects at least one time step");

    // make sure that all steps have the same size
    const { rows: step_rows, cols: step_cols } = input_steps[0];
    const matches = input_steps.every((step) => step.rows == step_rows && step.cols == step_cols);
    if (!matches) throw new Error("Input tensor matrices do not have consistent row and col count");
    if (step_rows !== 1) throw new Error(`SelfAttentionLayer expects one row per time step, got ${step_rows}`);
    if (step_cols !== this.input_size)
      throw new Error(`SelfAttentionLayer has mismatch between input ${this.input_size} and ${step_cols}`);

    // optional 1 x T mask marking which time steps are valid; padded steps
    // must not receive attention from the valid ones
    const mask_row = validate_step_mask(mask, input_steps.length, "SelfAttentionLayer");

    // X stacks all steps into a T x input_size matrix
    const X = Matrix.from_existing(input_steps.map((step) => step.row(0)));
    const num_steps = X.rows;
    const scale = 1 / Math.sqrt(this.head_dim);

    const Q_heads = [] as Matrix[];
    const K_heads = [] as Matrix[];
    const V_heads = [] as Matrix[];
    const A_heads = [] as Matrix[]; // pre-dropout attention (after padding mask), rows sum to 1
    const O_heads = [] as Matrix[];
    // per-head T x T dropout masks (0/1); null when dropout is disabled
    const D_heads: Matrix[] | null = this.dropout_rate > 0 ? [] : null;

    for (let head_idx = 0; head_idx < this.head_count; head_idx++) {
      // Q K V are T x d
      const Query = X.multiply(this.W_query[head_idx]);
      const Key = X.multiply(this.W_key[head_idx]);
      const Value = X.multiply(this.W_value[head_idx]);

      // S = (Q K^T) / sqrt(d); A = row-wise softmax(S); O_h = A V
      // S dimensions is T x T
      const S = Query.multiply(Key.transpose()).multiply_scalar(scale);

      // A retains the same dimension as S and answers how much each token influences the other
      let Attention = softmax_rows(S);
      if (mask_row != null) Attention = mask_attention(Attention, mask_row);

      // optional inverted dropout on the attention weights: every entry is kept
      // with probability keep_prob and the kept ones are rescaled by
      // 1 / keep_prob, so the expected value of the dropped matrix equals A;
      // the mask is stored so get_updates reuses exactly the same one
      let Attention_out = Attention;
      if (D_heads != null && is_training) {
        const keep_prob = 1 - this.dropout_rate;
        const D = Matrix.init(num_steps, num_steps);
        const rng = this.dropout_rng!;
        for (let i = 0; i < D.data.length; i++) D.data[i] = rng() < keep_prob ? 1 : 0;
        D_heads.push(D);
        Attention_out = elementwise_scaled(Attention, D, keep_prob);
      }

      // O_h dimensions is T x d
      const O_h = Attention_out.multiply(Value);

      Q_heads.push(Query);
      K_heads.push(Key);
      V_heads.push(Value);
      A_heads.push(Attention);
      O_heads.push(O_h);
    }

    // concatenate the head outputs per step: O is T x (n * d) with step t being
    // [O_0[t], O_1[t], ...], then project back to the input dimension
    const O_rows = [] as ArrayLike<number>[];
    for (let t = 0; t < num_steps; t++) {
      // concatenate this step's head outputs: [O_0[t], O_1[t], ...]
      const row: number[] = [];
      for (const O_head of O_heads) row.push(...O_head.row(t));
      O_rows.push(row);
    }

    const O_concat = Matrix.from_existing(O_rows); // T x (head_count * d)
    const Y = O_concat.multiply(this.W_projection); // T x input_size

    const output_steps = [] as Matrix[];
    for (let t = 0; t < num_steps; t++) output_steps.push(Matrix.from_existing([Y.row(t)]));

    return new SelfAttentionLayerOutput(X, Q_heads, K_heads, V_heads, A_heads, D_heads, O_concat, output_steps);
  }

  get_updates(error: Tensor, propogation_output: LayerPropogationOutput, mask?: Tensor2D) {
    if (error instanceof Tensor3D == false || propogation_output instanceof SelfAttentionLayerOutput == false)
      throw new Error("Incorrect classes passed to get_updates");

    const { X, Q_heads, K_heads, V_heads, A_heads, D_heads, O_concat } = propogation_output;
    const num_steps = X.rows;

    const error_steps = error.matrix;
    if (error_steps.length !== num_steps)
      throw new Error(`SelfAttentionLayer expected ${num_steps} error steps, got ${error_steps.length}`);

    const { head_dim: d, head_count: n } = this;
    for (let t = 0; t < num_steps; t++) {
      if (error_steps[t].cols !== this.input_size)
        throw new Error(
          `SelfAttentionLayer expected error rows of ${this.input_size} columns, got ${error_steps[t].cols}`,
        );
    }

    // E stacks the error rows: T x input_size
    const E = Matrix.from_existing(error_steps.map((step) => step.row(0)));

    // padded steps carry no error. Zeroing their rows also zeros every
    // downstream gradient term (e_A, e_S, e_Q/e_K/e_V, the weight updates and
    // dX), since all of them derive from E and the masked attention rows
    const mask_row = validate_step_mask(mask, num_steps, "SelfAttentionLayer");
    if (mask_row != null) {
      const e = E.data;
      for (let t = 0; t < num_steps; t++) {
        if (mask_row[t] === 0) for (let j = 0; j < this.input_size; j++) e[t * this.input_size + j] = 0;
      }
    }

    // backprop through the output projection: e_O = E W_o^T (T x n * d),
    // dW_o = O^T E (n * d x input_size)
    const e_O = E.multiply(this.W_projection.transpose());
    const W_o_updates = O_concat.transpose().multiply(E);

    const scale = 1 / Math.sqrt(d);

    const W_q_updates = [] as Matrix[];
    const W_k_updates = [] as Matrix[];
    const W_v_updates = [] as Matrix[];
    const dX = Matrix.init(num_steps, this.input_size);

    for (let h = 0; h < n; h++) {
      // slice this head's columns out of the projected error rows -> E_h (T x d)
      const E_h = Matrix.init(num_steps, d);
      {
        const eh = E_h.data;
        const eo = e_O.data;
        for (let t = 0; t < num_steps; t++) for (let j = 0; j < d; j++) eh[t * d + j] = eo[t * e_O.cols + h * d + j];
      }

      const Q = Q_heads[h];
      const K = K_heads[h];
      const V = V_heads[h];
      const A = A_heads[h]; // pre-dropout attention, as used by the softmax Jacobian
      const D = D_heads != null ? D_heads[h] : null; // this head's dropout mask
      const keep_prob = 1 - this.dropout_rate;

      // error wrt the attention matrix used to produce O_h: e_A_drop = E_h V^T (T x T)
      const e_A_drop = E_h.multiply(V.transpose());

      // chain the error back through the inverted dropout to the pre-dropout
      // attention: e_A = e_A_drop * D / keep_prob (elementwise); identical to
      // e_A_drop when no dropout was applied in the forward
      const e_A = D != null ? elementwise_scaled(e_A_drop, D, keep_prob) : e_A_drop;

      // row-wise softmax Jacobian in the (negative) error convention:
      // e_S = sqrt(d) * A o (e_A - rowsum(e_A A))   [scale 1/sqrt(d) from S]
      const e_S = Matrix.init(num_steps, num_steps);
      {
        const a = A.data;
        const ea = e_A.data;
        const es = e_S.data;
        for (let i = 0; i < num_steps; i++) {
          const off = i * num_steps;
          let row_sum = 0;
          for (let j = 0; j < num_steps; j++) row_sum += a[off + j] * ea[off + j];
          for (let j = 0; j < num_steps; j++) es[off + j] = scale * a[off + j] * (ea[off + j] - row_sum);
        }
      }

      const e_Q = e_S.multiply(K);
      const e_K = e_S.transpose().multiply(Q);
      // O_h was computed from the dropped attention, so the error flowing to V
      // must go through the same mask
      const e_V = (D != null ? elementwise_scaled(A, D, keep_prob) : A).transpose().multiply(E_h);

      W_q_updates.push(X.transpose().multiply(e_Q));
      W_k_updates.push(X.transpose().multiply(e_K));
      W_v_updates.push(X.transpose().multiply(e_V));

      // this head's contribution to the error wrt the stacked input X
      const dX_head = e_Q
        .multiply(this.W_query[h].transpose())
        .add(e_K.multiply(this.W_key[h].transpose()))
        .add(e_V.multiply(this.W_value[h].transpose()));
      dX.add_into(dX_head);
    }

    const new_error_steps = [] as Matrix[];
    for (let t = 0; t < num_steps; t++) new_error_steps.push(Matrix.from_existing([dX.row(t)]));

    return {
      new_error: new Tensor3D(new_error_steps),
      patch: new SelfAttentionLayerPatch(W_q_updates, W_k_updates, W_v_updates, W_o_updates),
    };
  }

  update(changes: Patch) {
    if (changes instanceof SelfAttentionLayerPatch) {
      for (let h = 0; h < this.head_count; h++) {
        this.W_query[h] = this.W_query[h].add(changes.W_q_updates[h]);
        this.W_key[h] = this.W_key[h].add(changes.W_k_updates[h]);
        this.W_value[h] = this.W_value[h].add(changes.W_v_updates[h]);
      }
      this.W_projection = this.W_projection.add(changes.W_o_updates);
    } else throw new Error("Incorrect class");
  }

  accept(optimizer: Optimizer, changes: Patch) {
    if (changes instanceof SelfAttentionLayerPatch == false) throw new Error("Incorrect class");

    const pairs = [] as [Matrix, Matrix][];
    for (let h = 0; h < this.head_count; h++) {
      pairs.push([this.W_query[h], changes.W_q_updates[h]]);
      pairs.push([this.W_key[h], changes.W_k_updates[h]]);
      pairs.push([this.W_value[h], changes.W_v_updates[h]]);
    }
    pairs.push([this.W_projection, changes.W_o_updates]);
    const updated = optimizer.step_pairs(this, pairs);

    let idx = 0;
    for (let h = 0; h < this.head_count; h++) {
      this.W_query[h] = updated[idx++];
      this.W_key[h] = updated[idx++];
      this.W_value[h] = updated[idx++];
    }
    this.W_projection = updated[idx];
  }

  accept_inplace(optimizer: Optimizer, changes: Patch) {
    if (changes instanceof SelfAttentionLayerPatch == false) throw new Error("Incorrect class");
    const pairs = [] as [Matrix, Matrix][];
    for (let h = 0; h < this.head_count; h++) {
      pairs.push([this.W_query[h], changes.W_q_updates[h]]);
      pairs.push([this.W_key[h], changes.W_k_updates[h]]);
      pairs.push([this.W_value[h], changes.W_v_updates[h]]);
    }
    pairs.push([this.W_projection, changes.W_o_updates]);
    optimizer.step_pairs_inplace(this, pairs);
  }

  make_patch(gradients: Matrix[]) {
    const W_q = [] as Matrix[];
    const W_k = [] as Matrix[];
    const W_v = [] as Matrix[];
    let idx = 0;
    for (let h = 0; h < this.head_count; h++) {
      W_q.push(gradients[idx++]);
      W_k.push(gradients[idx++]);
      W_v.push(gradients[idx++]);
    }
    return new SelfAttentionLayerPatch(W_q, W_k, W_v, gradients[idx]);
  }

  get_params() {
    return { input_size: this.input_size, d: this.head_dim, n: this.head_count, dropout_rate: this.dropout_rate };
  }

  get_number_parameters() {
    let count = this.W_projection.rows * this.W_projection.cols;
    for (let h = 0; h < this.head_count; h++) {
      count += this.W_query[h].rows * this.W_query[h].cols;
      count += this.W_key[h].rows * this.W_key[h].cols;
      count += this.W_value[h].rows * this.W_value[h].cols;
    }
    return count;
  }

  // order matches accept's pair order: per head (W_q, W_k, W_v), then W_o
  param_matrices(): Matrix[] {
    const flat = [] as Matrix[];
    for (let h = 0; h < this.head_count; h++) {
      flat.push(this.W_query[h]);
      flat.push(this.W_key[h]);
      flat.push(this.W_value[h]);
    }
    flat.push(this.W_projection);
    return flat;
  }

  set_param_matrices(ms: Matrix[]) {
    let idx = 0;
    for (let h = 0; h < this.head_count; h++) {
      this.W_query[h] = ms[idx++];
      this.W_key[h] = ms[idx++];
      this.W_value[h] = ms[idx++];
    }
    this.W_projection = ms[idx];
  }

  accumulate_gradients(patch: Patch, accum: Matrix[]) {
    if (patch instanceof SelfAttentionLayerPatch == false) throw new Error("Not SelfAttentionLayerPatch");
    let idx = 0;
    for (let h = 0; h < this.head_count; h++) {
      accum[idx++].add_into(patch.W_q_updates[h]);
      accum[idx++].add_into(patch.W_k_updates[h]);
      accum[idx++].add_into(patch.W_v_updates[h]);
    }
    accum[idx].add_into(patch.W_o_updates);
  }

  to_json(): SelfAttentionLayerSerialized {
    return {
      W_q: this.W_query.map((m) => m.to_json()),
      W_k: this.W_key.map((m) => m.to_json()),
      W_v: this.W_value.map((m) => m.to_json()),
      W_o: this.W_projection.to_json(),
    };
  }

  describe(c: Description) {
    if (c.channels == null) throw new Error("SelfAttentionLayer expects a sequence (channels = time steps)");
    if (c.rows !== 1) throw new Error(`SelfAttentionLayer expects one row per time step, got ${c.rows}`);
    if (c.columns !== this.input_size)
      throw new Error(`SelfAttentionLayer has mismatch between input ${this.input_size} and ${c.columns}`);

    const dropout = this.dropout_rate > 0 ? `, dropout ${this.dropout_rate}` : "";
    const str = `SelfAttentionLayer (${c.channels} steps, ${this.input_size} -> ${this.input_size}, ${this.head_count} heads x ${this.head_dim}${dropout})`;
    const next: Description = { rows: 1, columns: this.input_size, channels: c.channels };
    return { str, next };
  }
}

// Keep attention away from padded steps: zero the attention columns of the
// padding steps and renormalize each row over the valid steps, so the rows
// still sum to 1. Equivalent to masking S with -inf before the softmax,
// without the NaN edge cases; a row with no valid steps is left as zeros.
// Mutates `a` in place (it must be a fresh matrix from softmax_rows).
function mask_attention(a: Matrix, mask_row: Float64Array): Matrix {
  const r = a.data;
  for (let i = 0; i < a.rows; i++) {
    const off = i * a.cols;
    let sum = 0;
    for (let j = 0; j < a.cols; j++) {
      if (mask_row[j] === 0) r[off + j] = 0;
      else sum += r[off + j];
    }
    if (sum > 0) for (let j = 0; j < a.cols; j++) r[off + j] /= sum;
  }
  return a;
}

// Elementwise x * y / keep_prob into a fresh matrix. With a 0/1 mask this is
// the inverted-dropout rescaling; when keep_prob is 0 the mask is all zeros and
// the result is left zeroed (matching the degenerate dropout_rate == 1 case,
// where the forward also produces a zeroed matrix).
function elementwise_scaled(x: Matrix, y: Matrix, keep_prob: number): Matrix {
  const out = Matrix.init(x.rows, x.cols);
  const o = out.data;
  const xv = x.data;
  const yv = y.data;
  if (keep_prob > 0) for (let i = 0; i < o.length; i++) o[i] = (xv[i] * yv[i]) / keep_prob;
  return out;
}

// row-wise softmax with max subtraction for numerical stability
function softmax_rows(m: Matrix): Matrix {
  const result = Matrix.init(m.rows, m.cols);
  const a = m.data;
  const r = result.data;
  for (let i = 0; i < m.rows; i++) {
    const off = i * m.cols;
    let max = -Infinity;
    for (let j = 0; j < m.cols; j++) if (a[off + j] > max) max = a[off + j];
    let sum = 0;
    for (let j = 0; j < m.cols; j++) sum += Math.exp(a[off + j] - max);
    for (let j = 0; j < m.cols; j++) r[off + j] = Math.exp(a[off + j] - max) / sum;
  }
  return result;
}

export class SelfAttentionLayerOutput extends LayerPropogationOutput {
  constructor(
    public readonly X: Matrix, // T x input_size, the stacked steps
    public readonly Q_heads: Matrix[], // T x d per head
    public readonly K_heads: Matrix[], // T x d per head
    public readonly V_heads: Matrix[], // T x d per head
    public readonly A_heads: Matrix[], // T x T per head, rows sum to 1 (pre-dropout)
    public readonly D_heads: Matrix[] | null, // T x T per head dropout mask (0/1), null when disabled
    public readonly O_concat: Matrix, // T x (n * d), concatenated head outputs
    public readonly output_steps: Matrix[], // 1 x input_size per step
  ) {
    super();
  }

  get_output(): Tensor {
    return new Tensor3D(this.output_steps);
  }
}

export class SelfAttentionLayerPatch extends Patch {
  constructor(
    public readonly W_q_updates: Matrix[], // n matrices, each input_size x d
    public readonly W_k_updates: Matrix[],
    public readonly W_v_updates: Matrix[],
    public readonly W_o_updates: Matrix, // (n * d) x input_size
  ) {
    super();
  }

  add(other: Patch): Patch {
    if (other instanceof SelfAttentionLayerPatch == false) throw new Error("Not SelfAttentionLayerPatch");
    return new SelfAttentionLayerPatch(
      this.W_q_updates.map((u, h) => u.add(other.W_q_updates[h])),
      this.W_k_updates.map((u, h) => u.add(other.W_k_updates[h])),
      this.W_v_updates.map((u, h) => u.add(other.W_v_updates[h])),
      this.W_o_updates.add(other.W_o_updates),
    );
  }

  add_into(other: Patch) {
    if (other instanceof SelfAttentionLayerPatch == false) throw new Error("Not SelfAttentionLayerPatch");
    for (let h = 0; h < this.W_q_updates.length; h++) {
      this.W_q_updates[h].add_into(other.W_q_updates[h]);
      this.W_k_updates[h].add_into(other.W_k_updates[h]);
      this.W_v_updates[h].add_into(other.W_v_updates[h]);
    }
    this.W_o_updates.add_into(other.W_o_updates);
  }

  scale(factor: number) {
    return new SelfAttentionLayerPatch(
      this.W_q_updates.map((u) => u.multiply_scalar(factor)),
      this.W_k_updates.map((u) => u.multiply_scalar(factor)),
      this.W_v_updates.map((u) => u.multiply_scalar(factor)),
      this.W_o_updates.multiply_scalar(factor),
    );
  }
}

export interface SelfAttentionLayerSerialized {
  W_q: MatrixSerialized[];
  W_k: MatrixSerialized[];
  W_v: MatrixSerialized[];
  W_o: MatrixSerialized;
}

// Rebuild a SelfAttentionLayer from its serialized head weights; input_size,
// d and n are derived from the matrix shapes. dropout_rate comes from the
// params section (default 0, so weights files written before dropout existed
// still load as no-dropout layers).
export function self_attention_layer_from_serialized(
  data: SelfAttentionLayerSerialized,
  dropout_rate = 0,
  seed?: Seed,
): SelfAttentionLayer {
  const n = data.W_q.length;
  const d = data.W_q[0].cols;
  const input_size = data.W_q[0].rows;
  const layer = new SelfAttentionLayer(input_size, d, n, seed ?? create_seed(0), dropout_rate);
  layer.W_query = data.W_q.map((m) => Matrix.from_existing(m.data));
  layer.W_key = data.W_k.map((m) => Matrix.from_existing(m.data));
  layer.W_value = data.W_v.map((m) => Matrix.from_existing(m.data));
  layer.W_projection = Matrix.from_existing(data.W_o.data);
  return layer;
}

register_layer("SelfAttentionLayer", (data, seed) =>
  self_attention_layer_from_serialized(data, data.params?.dropout_rate ?? 0, seed),
);
