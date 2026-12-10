import { Activation1D, get_activation } from "../activations";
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

export class SequentialFullyConnectedLayer extends Layer<SequentialFullyConnectedLayerSerialized> {
  readonly type = "SequentialFullyConnectedLayer";
  matrix: Matrix;
  activation: Activation1D;

  constructor(
    public readonly input: number,
    public readonly output: number,
    activation: Activation1D,
    seed: Seed,
  ) {
    super();

    const input_with_bias = input + 1;
    this.matrix = Matrix.from_uniform(input_with_bias, output, seed, 1 / Math.sqrt(input));
    this.activation = activation;
  }

  forward(input: Tensor, is_training: boolean, mask?: Tensor2D): LayerPropogationOutput {
    if (input instanceof Tensor3D == false) throw new Error("Input not suitable for SequentialFullyConnectedLayer.");
    validate_step_mask(mask, input.matrix.length, "SequentialFullyConnectedLayer");
    let rows: Float64Array[] = input.matrix.map((step) => step.row(0));

    const { raw, output, iwb } = this.compute_steps(rows);
    return new SequentialFullyConnectedLayerOutput(raw, output, iwb);
  }

  // For each input row [x, 1] compute its raw projection, its activated output,
  // and the bias-augmented input. Shared across every time step.
  private compute_steps(rows: Float64Array[]) {
    const raw = [] as Matrix[];
    const output = [] as Matrix[];
    const iwb = [] as Matrix[];

    for (const row of rows) {
      const input_with_bias = Matrix.from_existing([[...row, 1]]);
      const raw_step = input_with_bias.multiply(this.matrix);
      const output_step = Matrix.from_existing([this.activation.forward(raw_step.row(0))]);

      iwb.push(input_with_bias);
      raw.push(raw_step);
      output.push(output_step);
    }

    return { raw, output, iwb };
  }

  update(changes: Patch) {
    if (changes instanceof SequentialFullyConnectedLayerPatch) this.matrix = this.matrix.add(changes.updates);
    else throw new Error("Incorrect class");
  }

  accept(optimizer: Optimizer, changes: Patch) {
    if (changes instanceof SequentialFullyConnectedLayerPatch == false) throw new Error("Incorrect class");
    const [weights] = optimizer.step_pairs(this, [[this.matrix, changes.updates]]);
    this.matrix = weights;
  }

  accept_inplace(optimizer: Optimizer, changes: Patch) {
    if (changes instanceof SequentialFullyConnectedLayerPatch == false) throw new Error("Incorrect class");
    optimizer.step_pairs_inplace(this, [[this.matrix, changes.updates]]);
  }

  make_patch(gradients: Matrix[]) {
    return new SequentialFullyConnectedLayerPatch(gradients[0]);
  }

  get_updates(error: Tensor, propogation_output: LayerPropogationOutput, mask?: Tensor2D) {
    if (propogation_output instanceof SequentialFullyConnectedLayerOutput == false)
      throw new Error("Incorrect classes passed to get_updates");

    const { raw, iwb } = propogation_output;
    const num_steps = raw.length;

    let error_rows: Float64Array[];
    if (error instanceof Tensor3D == false) throw new Error("Expected a Tensor3D error for a sequence input");
    error_rows = error.matrix.map((step) => step.row(0));
    if (error_rows.length !== num_steps)
      throw new Error(`SequentialFullyConnectedLayer expected ${num_steps} error steps, got ${error_rows.length}`);
    const mask_row = validate_step_mask(mask, num_steps, "SequentialFullyConnectedLayer");

    const rows = this.matrix.rows;
    const cols = this.matrix.cols;
    const updates = Matrix.init(rows, cols);
    const new_error_steps = new Array(num_steps) as Matrix[];

    for (let step = 0; step < num_steps; step++) {
      // padded time steps carry no error: skip them entirely so the shared
      // weights and the propagated error ignore the padding
      if (mask_row != null && mask_row[step] === 0) {
        new_error_steps[step] = Matrix.init(1, rows - 1);
        continue;
      }

      const raw_row = raw[step].row(0);
      const iwb_row = iwb[step].row(0);
      const error_row = error_rows[step];
      const new_error = new Array(rows - 1);

      // common[j] depends only on the output unit j, so compute it once per
      // column instead of once per (input unit, output unit) pair
      const common = new Array(cols);
      for (let j = 0; j < cols; j++) common[j] = this.activation.backward(raw_row[j]) * error_row[j];

      for (let i = 0; i < rows; i++) {
        const urow = updates.row(i);
        const iwi = iwb_row[i];
        /**
         * dC/dW = dZ / dW * dA / dZ * dC / dA
         * upd = activation from previous layer * derivative(raw_activation) * error
         * Accumulated across time steps because the weights are shared.
         */
        for (let j = 0; j < cols; j++) urow[j] += iwi * common[j];

        /**
         * No need to compute for the final row because they correspond to biases
         */
        if (i < rows - 1) {
          const wrow = this.matrix.row(i);
          let s = 0;
          for (let j = 0; j < cols; j++) s += wrow[j] * common[j];
          new_error[i] = s;
        }
      }

      new_error_steps[step] = Matrix.from_existing([new_error]);
    }

    const new_error = new Tensor3D(new_error_steps);
    return { new_error, patch: new SequentialFullyConnectedLayerPatch(updates) };
  }

  get_params() {
    return { input: this.input, output: this.output };
  }

  get_number_parameters() {
    return this.matrix.rows * this.matrix.cols;
  }

  param_matrices(): Matrix[] {
    return [this.matrix];
  }

  set_param_matrices(ms: Matrix[]) {
    this.matrix = ms[0];
  }

  accumulate_gradients(patch: Patch, accum: Matrix[]) {
    if (patch instanceof SequentialFullyConnectedLayerPatch == false)
      throw new Error("Not SequentialFullyConnectedLayerPatch");
    accum[0].add_into(patch.updates);
  }

  to_json(): SequentialFullyConnectedLayerSerialized {
    return { weights: this.matrix.to_json(), activation: this.activation.id };
  }

  describe(c: Description) {
    const channels = c.channels ?? 1;
    if (c.columns != this.input)
      throw new Error(`SequentialFullyConnectedLayer has mismatch between input ${this.input} and ${c.columns}`);

    const next: Description =
      channels > 1 ? { rows: 1, columns: this.output, channels } : { rows: 1, columns: this.output };
    const str = `SequentialFullyConnectedLayer (${this.input} x ${this.output} x ${channels})`;
    return { str, next };
  }
}

export class SequentialFullyConnectedLayerOutput extends LayerPropogationOutput {
  constructor(
    public readonly raw: Matrix[], // 1 x output per time step
    public readonly output: Matrix[], // 1 x output per time step
    public readonly iwb: Matrix[], // 1 x (input + 1) per time step
  ) {
    super();
  }

  get_output(): Tensor {
    return new Tensor3D(this.output);
  }
}

export class SequentialFullyConnectedLayerPatch extends Patch {
  constructor(public readonly updates: Matrix) {
    super();
  }

  add(p: Patch): Patch {
    if (p instanceof SequentialFullyConnectedLayerPatch == false)
      throw new Error("Not SequentialFullyConnectedLayerPatch");
    return new SequentialFullyConnectedLayerPatch(this.updates.add(p.updates));
  }

  add_into(p: Patch) {
    if (p instanceof SequentialFullyConnectedLayerPatch == false)
      throw new Error("Not SequentialFullyConnectedLayerPatch");
    this.updates.add_into(p.updates);
  }

  scale(c: number) {
    return new SequentialFullyConnectedLayerPatch(this.updates.multiply_scalar(c));
  }
}

export interface SequentialFullyConnectedLayerSerialized {
  weights: MatrixSerialized;
  activation: string;
}

register_layer("SequentialFullyConnectedLayer", (data) => {
  const layer = new SequentialFullyConnectedLayer(
    data.params.input,
    data.params.output,
    get_activation(data.activation),
    create_seed(0),
  );
  layer.matrix = Matrix.from_existing(data.weights.data);
  return layer;
});
