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

export class LayerNormLayer extends Layer<LayerNormLayerSerialized> {
  readonly type = "LayerNormLayer";
  // 1 x columns learnable scale and shift, applied after the normalization
  gamma: Matrix;
  beta: Matrix;

  constructor(
    public readonly columns: number,
    public readonly epsilon: number = 1e-5,
  ) {
    super();

    this.gamma = Matrix.init(1, columns);
    for (let j = 0; j < columns; j++) this.gamma.set(0, j, 1);
    this.beta = Matrix.init(1, columns);
  }

  forward(input: Tensor, is_training: boolean, mask?: Tensor2D): LayerNormLayerOutput {
    let is_2d = false;
    let input_channels: Matrix[];
    if (input instanceof Tensor2D) {
      is_2d = true;
      input_channels = [input.matrix];
    } else if (input instanceof Tensor3D) input_channels = input.matrix;
    else throw new Error("Input not suitable for LayerNormLayer");

    const { rows, cols } = input_channels[0];
    if (input_channels.some((m) => m.rows !== rows || m.cols !== cols))
      throw new Error("Input tensor matrices do not have consistent row and col count");
    if (cols !== this.columns) throw new Error(`LayerNormLayer expects ${this.columns} columns, got ${cols}`);

    // the mask marks valid time steps, which only exist for sequence inputs
    if (mask != null) {
      if (is_2d) throw new Error("LayerNormLayer does not accept a mask with a Tensor2D input");
      validate_step_mask(mask, input_channels.length, "LayerNormLayer");
    }

    const output_channels = [] as Matrix[];
    const normalized_channels = [] as Matrix[];
    const inv_std = [] as number[][];

    // Each row of every channel is one vector to normalize: mean and (biased)
    // variance are taken over the columns, so the output keeps the input shape
    for (const channel of input_channels) {
      const output_channel = Matrix.init(rows, cols);
      const norm_channel = Matrix.init(rows, cols);
      const row_inv_std = new Array<number>(rows);

      const gamma = this.gamma.row(0);
      const beta = this.beta.row(0);

      // For each row in the channel, apply the calculation
      for (let i = 0; i < rows; i++) {
        const current_row = channel.row(i);
        const output_row = output_channel.row(i);
        const norm_row = norm_channel.row(i);

        // Compute the total of the row
        let total = 0;
        for (let j = 0; j < cols; j++) total += current_row[j];
        const mean = total / cols;

        // Compute the variance of the row
        let variance = 0;
        for (let j = 0; j < cols; j++) {
          const d = current_row[j] - mean;
          variance += d * d;
        }
        variance /= cols;

        const inv = 1 / Math.sqrt(variance + this.epsilon);
        row_inv_std[i] = inv;

        for (let j = 0; j < cols; j++) {
          const y = (current_row[j] - mean) * inv;
          norm_row[j] = y;
          output_row[j] = gamma[j] * y + beta[j];
        }
      }

      output_channels.push(output_channel);
      normalized_channels.push(norm_channel);
      inv_std.push(row_inv_std);
    }

    return new LayerNormLayerOutput(output_channels, normalized_channels, inv_std, is_2d);
  }

  update(changes: Patch) {
    if (changes instanceof LayerNormLayerPatch == false) throw new Error("Incorrect class");
    this.gamma = this.gamma.add(changes.gamma);
    this.beta = this.beta.add(changes.beta);
  }

  accept(optimizer: Optimizer, changes: Patch) {
    if (changes instanceof LayerNormLayerPatch == false) throw new Error("Incorrect class");
    const [gamma, beta] = optimizer.step_pairs(this, [
      [this.gamma, changes.gamma],
      [this.beta, changes.beta],
    ]);
    this.gamma = gamma;
    this.beta = beta;
  }

  accept_inplace(optimizer: Optimizer, changes: Patch) {
    if (changes instanceof LayerNormLayerPatch == false) throw new Error("Incorrect class");
    optimizer.step_pairs_inplace(this, [
      [this.gamma, changes.gamma],
      [this.beta, changes.beta],
    ]);
  }

  make_patch(gradients: Matrix[]) {
    return new LayerNormLayerPatch(gradients[0], gradients[1]);
  }

  get_updates(error: Tensor, propogation_output: LayerPropogationOutput, mask?: Tensor2D) {
    if (propogation_output instanceof LayerNormLayerOutput == false)
      throw new Error("Incorrect classes passed to get_updates");

    const { normalized, inv_std, is_2d } = propogation_output;

    let error_channels: Matrix[];
    if (is_2d) {
      if (error instanceof Tensor2D == false) throw new Error("Expected a Tensor2D error for a Tensor2D input");
      error_channels = [error.matrix];
    } else {
      if (error instanceof Tensor3D == false) throw new Error("Expected a Tensor3D error for a Tensor3D input");
      error_channels = error.matrix;
    }
    if (error_channels.length !== normalized.length)
      throw new Error(`LayerNormLayer expected ${normalized.length} error channels, got ${error_channels.length}`);

    // the mask marks valid time steps (channels) and only applies to sequence
    // inputs
    if (mask != null && is_2d) throw new Error("LayerNormLayer does not accept a mask with a Tensor2D error");
    const mask_row = is_2d ? null : validate_step_mask(mask, error_channels.length, "LayerNormLayer");

    const cols = this.columns;
    const gamma_updates = Matrix.init(1, cols);
    const beta_updates = Matrix.init(1, cols);
    const g = this.gamma.row(0);
    const gu = gamma_updates.row(0);
    const bu = beta_updates.row(0);

    const new_error_channels = [] as Matrix[];

    for (let ch = 0; ch < error_channels.length; ch++) {
      const err = error_channels[ch];
      if (err.cols !== cols) throw new Error(`LayerNormLayer error has ${err.cols} columns, expected ${cols}`);
      const y = normalized[ch];
      if (err.rows !== y.rows) throw new Error(`LayerNormLayer error has ${err.rows} rows, expected ${y.rows}`);
      const rows = err.rows;

      const ne = Matrix.init(rows, cols);

      // padded time steps carry no error: no contribution to the gamma/beta
      // updates and a zero step of propagated error
      if (mask_row != null && mask_row[ch] === 0) {
        new_error_channels.push(ne);
        continue;
      }

      for (let i = 0; i < rows; i++) {
        const e = err.row(i);
        const yrow = y.row(i);
        const nrow = ne.row(i);
        const inv = inv_std[ch][i];

        // weighted error w_j = gamma_j * E_j; the row sums are shared across
        // every column of the row, so compute them once per row
        let sum_w = 0;
        let sum_wy = 0;
        for (let j = 0; j < cols; j++) {
          const w = g[j] * e[j];
          sum_w += w;
          sum_wy += w * yrow[j];
        }

        for (let j = 0; j < cols; j++) {
          const w = g[j] * e[j];
          // dL/dx = (1/(n*std)) * (n*w - sum(w) - y*sum(w*y))
          nrow[j] = (w - sum_w / cols - yrow[j] * (sum_wy / cols)) * inv;
          // dL/dgamma_j and dL/dbeta_j accumulate over every row and channel
          gu[j] += e[j] * yrow[j];
          bu[j] += e[j];
        }
      }

      new_error_channels.push(ne);
    }

    return {
      new_error: is_2d ? new Tensor2D(new_error_channels[0]) : new Tensor3D(new_error_channels),
      patch: new LayerNormLayerPatch(gamma_updates, beta_updates),
    };
  }

  get_params() {
    return { columns: this.columns, epsilon: this.epsilon };
  }

  get_number_parameters() {
    return 2 * this.columns;
  }

  // gamma and beta are normalization affine parameters; decaying them shrinks
  // the normalized activations toward zero, so they opt out of weight decay
  weight_decay_rates() {
    return [0, 0];
  }

  param_matrices(): Matrix[] {
    return [this.gamma, this.beta];
  }

  set_param_matrices(ms: Matrix[]) {
    this.gamma = ms[0];
    this.beta = ms[1];
  }

  accumulate_gradients(patch: Patch, accum: Matrix[]) {
    if (patch instanceof LayerNormLayerPatch == false) throw new Error("Not LayerNormLayerPatch");
    accum[0].add_into(patch.gamma);
    accum[1].add_into(patch.beta);
  }

  to_json(): LayerNormLayerSerialized {
    return { gamma: this.gamma.to_json(), beta: this.beta.to_json() };
  }

  describe(c: Description) {
    if (c.columns !== this.columns)
      throw new Error(`LayerNormLayer has mismatch between input ${this.columns} and ${c.columns}`);

    // the normalization happens in place, so the output has the input's shape
    const next: Description =
      c.channels != null
        ? { rows: c.rows, columns: c.columns, channels: c.channels }
        : { rows: c.rows, columns: c.columns };
    return { str: `LayerNormLayer (${this.columns})`, next };
  }
}

export class LayerNormLayerOutput extends LayerPropogationOutput {
  constructor(
    public readonly output: Matrix[],
    public readonly normalized: Matrix[],
    public readonly inv_std: number[][],
    public readonly is_2d: boolean,
  ) {
    super();
  }

  get_output(): Tensor {
    return this.is_2d ? new Tensor2D(this.output[0]) : new Tensor3D(this.output);
  }
}

export class LayerNormLayerPatch extends Patch {
  constructor(
    public readonly gamma: Matrix,
    public readonly beta: Matrix,
  ) {
    super();
  }

  add(p: Patch): Patch {
    if (p instanceof LayerNormLayerPatch == false) throw new Error("Not LayerNormLayerPatch");
    return new LayerNormLayerPatch(this.gamma.add(p.gamma), this.beta.add(p.beta));
  }

  add_into(p: Patch) {
    if (p instanceof LayerNormLayerPatch == false) throw new Error("Not LayerNormLayerPatch");
    this.gamma.add_into(p.gamma);
    this.beta.add_into(p.beta);
  }

  scale(c: number): Patch {
    return new LayerNormLayerPatch(this.gamma.multiply_scalar(c), this.beta.multiply_scalar(c));
  }
}

export interface LayerNormLayerSerialized {
  gamma: MatrixSerialized;
  beta: MatrixSerialized;
}

register_layer("LayerNormLayer", (data) => {
  const layer = new LayerNormLayer(data.params.columns, data.params.epsilon);
  layer.gamma = Matrix.from_existing(data.gamma.data);
  layer.beta = Matrix.from_existing(data.beta.data);
  return layer;
});
