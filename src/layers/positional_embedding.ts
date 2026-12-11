import { Matrix, MatrixSerialized } from "../matrix";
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
} from "../network";
import type { Optimizer } from "../loss/adamw";
import { Seed, create_seed } from "../utils/rng";

/**
 * Learnable positional embeddings added to a sequence of token embeddings.
 *
 * The input is a Tensor3D of T steps, each a 1 x embedding_size row (one token
 * embedding per timestep), with T <= sequence_length. The layer owns
 * sequence_length embeddings, each 1 x embedding_size: step t receives the
 * t-th embedding, so output = input + pos_t per step. Backpropagation follows
 * the codebase convention: the incoming error is -dL/doutput, the patch is
 * -dL/dpos (nonzero only for the positions present in the input), and
 * new_error is the error itself since the input passes through unchanged.
 */
export class PositionalEmbeddingLayer extends Layer<PositionalEmbeddingLayerSerialized> {
  readonly type = "PositionalEmbeddingLayer";
  // sequence_length x embedding_size; row t is the embedding for timestep t
  matrix: Matrix;

  constructor(
    public readonly embedding_size: number,
    public readonly sequence_length: number,
    seed: Seed,
  ) {
    super();
    if (embedding_size < 1) throw new Error("embedding_size must be greater than or equal to 1");
    if (sequence_length < 1) throw new Error("sequence_length must be greater than or equal to 1");

    this.matrix = Matrix.from_uniform(sequence_length, embedding_size, seed, 1 / Math.sqrt(embedding_size));
  }

  forward(input: Tensor, is_training: boolean, mask?: Tensor2D): PositionalEmbeddingLayerOutput {
    if (input instanceof Tensor3D == false) throw new Error("Input not suitable for PositionalEmbeddingLayer.");

    const input_steps = input.matrix;
    if (input_steps.length === 0) throw new Error("PositionalEmbeddingLayer expects at least one time step");
    // sequences are kept at their natural length: the layer only needs the
    // first T rows of the table, and rows beyond T receive no update
    if (input_steps.length > this.sequence_length)
      throw new Error(
        `PositionalEmbeddingLayer expects at most ${this.sequence_length} time steps, got ${input_steps.length}`,
      );
    validate_step_mask(mask, input_steps.length, "PositionalEmbeddingLayer");

    const { rows: step_rows, cols: step_cols } = input_steps[0];
    if (input_steps.some((step) => step.rows !== step_rows || step.cols !== step_cols))
      throw new Error("Input tensor matrices do not have consistent row and col count");
    if (step_rows !== 1) throw new Error(`PositionalEmbeddingLayer expects one row per time step, got ${step_rows}`);
    if (step_cols !== this.embedding_size)
      throw new Error(
        `PositionalEmbeddingLayer has mismatch between embedding size ${this.embedding_size} and ${step_cols}`,
      );

    const output_steps = [] as Matrix[];
    for (let t = 0; t < input_steps.length; t++) {
      const input_row = input_steps[t].row(0);
      const pos_row = this.matrix.row(t);
      const out_row = new Float64Array(this.embedding_size);
      for (let j = 0; j < this.embedding_size; j++) out_row[j] = input_row[j] + pos_row[j];
      output_steps.push(Matrix.from_existing([out_row]));
    }

    return new PositionalEmbeddingLayerOutput(output_steps);
  }

  get_updates(error: Tensor, propogation_output: LayerPropogationOutput, mask?: Tensor2D) {
    if (error instanceof Tensor3D == false || propogation_output instanceof PositionalEmbeddingLayerOutput == false)
      throw new Error("Incorrect classes passed to get_updates");

    const error_steps = error.matrix;
    if (error_steps.length === 0)
      throw new Error("PositionalEmbeddingLayer expects at least one time step in the error");
    if (error_steps.length > this.sequence_length)
      throw new Error(
        `PositionalEmbeddingLayer expects at most ${this.sequence_length} error steps, got ${error_steps.length}`,
      );
    for (let t = 0; t < error_steps.length; t++)
      if (error_steps[t].rows !== 1 || error_steps[t].cols !== this.embedding_size)
        throw new Error(
          `PositionalEmbeddingLayer expected error rows of ${this.embedding_size} columns, got ${error_steps[t].cols}`,
        );
    const mask_row = validate_step_mask(mask, error_steps.length, "PositionalEmbeddingLayer");

    // output_t = input_t + pos_t, so -dL/dpos_t = the error at step t for the
    // positions present in the input; positions beyond the input length get
    // no update (they stay zero)
    const updates = Matrix.init(this.sequence_length, this.embedding_size);
    const u = updates.data;
    for (let t = 0; t < error_steps.length; t++) {
      // padded steps carry no error, so their embeddings get no update
      if (mask_row != null && mask_row[t] === 0) continue;
      u.set(error_steps[t].row(0), t * this.embedding_size);
    }

    // the input passes through unchanged, so the error propagates as-is;
    // with a mask, padding steps are zeroed so they don't train the layers
    // before this one
    if (mask_row != null) {
      const new_error_steps = [] as Matrix[];
      for (let t = 0; t < error_steps.length; t++)
        new_error_steps.push(mask_row[t] === 0 ? Matrix.init(1, this.embedding_size) : error_steps[t]);
      return { new_error: new Tensor3D(new_error_steps), patch: new PositionalEmbeddingLayerPatch(updates) };
    }

    return { new_error: error, patch: new PositionalEmbeddingLayerPatch(updates) };
  }

  update(changes: Patch) {
    if (changes instanceof PositionalEmbeddingLayerPatch) this.matrix = this.matrix.add(changes.updates);
    else throw new Error("Incorrect class");
  }

  accept(optimizer: Optimizer, changes: Patch) {
    if (changes instanceof PositionalEmbeddingLayerPatch == false) throw new Error("Incorrect class");
    const [weights] = optimizer.step_pairs(this, [[this.matrix, changes.updates]]);
    this.matrix = weights;
  }

  accept_inplace(optimizer: Optimizer, changes: Patch) {
    if (changes instanceof PositionalEmbeddingLayerPatch == false) throw new Error("Incorrect class");
    optimizer.step_pairs_inplace(this, [[this.matrix, changes.updates]]);
  }

  make_patch(gradients: Matrix[]) {
    return new PositionalEmbeddingLayerPatch(gradients[0]);
  }

  get_params() {
    return { embedding_size: this.embedding_size, sequence_length: this.sequence_length };
  }

  get_number_parameters() {
    return this.sequence_length * this.embedding_size;
  }

  // positional embeddings are lookup-table-like parameters; decaying them
  // biases every position toward zero, so they opt out of weight decay
  weight_decay_rates() {
    return [0];
  }

  param_matrices(): Matrix[] {
    return [this.matrix];
  }

  set_param_matrices(ms: Matrix[]) {
    this.matrix = ms[0];
  }

  accumulate_gradients(patch: Patch, accum: Matrix[]) {
    if (patch instanceof PositionalEmbeddingLayerPatch == false) throw new Error("Not PositionalEmbeddingLayerPatch");
    accum[0].add_into(patch.updates);
  }

  to_json(): PositionalEmbeddingLayerSerialized {
    return { embeddings: this.matrix.to_json() };
  }

  describe(c: Description) {
    if (c.columns !== this.embedding_size)
      throw new Error(
        `PositionalEmbeddingLayer has mismatch between embedding size ${this.embedding_size} and ${c.columns}`,
      );

    // the embeddings are added element-wise, so the output has the input's shape
    const next: Description =
      c.channels != null
        ? { rows: c.rows, columns: c.columns, channels: c.channels }
        : { rows: c.rows, columns: c.columns };
    return { str: `PositionalEmbeddingLayer (${this.sequence_length} x ${this.embedding_size})`, next };
  }
}

export class PositionalEmbeddingLayerOutput extends LayerPropogationOutput {
  constructor(public readonly output: Matrix[]) {
    super();
  }

  get_output(): Tensor {
    return new Tensor3D(this.output);
  }
}

export class PositionalEmbeddingLayerPatch extends Patch {
  constructor(public readonly updates: Matrix) {
    super();
  }

  add(p: Patch): Patch {
    if (p instanceof PositionalEmbeddingLayerPatch == false) throw new Error("Not PositionalEmbeddingLayerPatch");
    return new PositionalEmbeddingLayerPatch(this.updates.add(p.updates));
  }

  add_into(p: Patch) {
    if (p instanceof PositionalEmbeddingLayerPatch == false) throw new Error("Not PositionalEmbeddingLayerPatch");
    this.updates.add_into(p.updates);
  }

  scale(c: number): Patch {
    return new PositionalEmbeddingLayerPatch(this.updates.multiply_scalar(c));
  }
}

export interface PositionalEmbeddingLayerSerialized {
  embeddings: MatrixSerialized;
}

register_layer("PositionalEmbeddingLayer", (data) => {
  const layer = new PositionalEmbeddingLayer(data.params.embedding_size, data.params.sequence_length, create_seed(0));
  layer.matrix = Matrix.from_existing(data.embeddings.data);
  return layer;
});
