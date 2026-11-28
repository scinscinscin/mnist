import { Activation1D, get_activation } from "../activations";
import { Matrix, MatrixSerialized } from "../matrix";
import { Description, Layer, LayerPropogationOutput, Patch, Tensor, Tensor2D, register_layer } from "../network";
import type { Optimizer } from "../loss/adamw";
import { Seed, create_seed } from "../utils/rng";

export class FullyConnectedLayer extends Layer<FullyConnectedLayerSerialized> {
  readonly type = "FullyConnectedLayer";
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

  forward(input: Tensor): LayerPropogationOutput {
    if (input instanceof Tensor2D == false) {
      throw new Error("Input not suitable for FullyConnectedLayer.");
    }

    const input_with_bias = input.matrix.append_column(1);
    const raw = input_with_bias.multiply(this.matrix);
    const output = Matrix.from_existing([this.activation.forward(raw.row(0))]);
    return new FullyConnectedLayerOutput(raw, output, input_with_bias);
  }

  update(changes: Patch) {
    if (changes instanceof FullyConnectedLayerPatch) this.matrix = this.matrix.add(changes.updates);
    else throw new Error("Incorrect class");
  }

  accept(optimizer: Optimizer, changes: Patch) {
    if (changes instanceof FullyConnectedLayerPatch == false) throw new Error("Incorrect class");
    const [weights] = optimizer.step_pairs(this, [[this.matrix, changes.updates]]);
    this.matrix = weights;
  }

  accept_inplace(optimizer: Optimizer, changes: Patch) {
    if (changes instanceof FullyConnectedLayerPatch == false) throw new Error("Incorrect class");
    optimizer.step_pairs_inplace(this, [[this.matrix, changes.updates]]);
  }

  make_patch(gradients: Matrix[]) {
    return new FullyConnectedLayerPatch(gradients[0]);
  }

  get_updates(error: Tensor, propogation_output: LayerPropogationOutput) {
    if (error instanceof Tensor2D == false || propogation_output instanceof FullyConnectedLayerOutput == false)
      throw new Error("Incorrect classes passed to get_updates");

    const { iwb, raw } = propogation_output;

    const rows = this.matrix.rows;
    const cols = this.matrix.cols;
    const raw_row = raw.row(0);
    const err_row = error.matrix.row(0);
    const iwb_row = iwb.row(0);
    const W = this.matrix;

    // common[j] = dA/dZ * dC/dA depends only on the output unit j (not the input
    // unit i), so compute it once per column and reuse it across every row. This
    // also avoids re-evaluating the activation derivative inside the inner loop.
    const common = new Array(cols);
    for (let j = 0; j < cols; j++) common[j] = this.activation.backward(raw_row[j]) * err_row[j];

    const updates = Matrix.init(rows, cols);
    const new_error = Matrix.init(1, rows - 1);

    for (let i = 0; i < rows; i++) {
      const urow = updates.row(i);
      const iwi = iwb_row[i];
      // dC/dW = dZ / dW * dA/dZ * dC / dA
      // upd = activation from previous layer * derivative(raw_activation) * error
      for (let j = 0; j < cols; j++) urow[j] = iwi * common[j];

      // No need to compute for the final row because they correspond to biases
      // dC/dA(L-1) = dZ / dA(L-1) * dA/dZ * dC / dA
      if (i < rows - 1) {
        const wrow = W.row(i);
        let s = 0;
        for (let j = 0; j < cols; j++) s += wrow[j] * common[j];
        new_error.set(0, i, s);
      }
    }

    return { new_error: new Tensor2D(new_error), patch: new FullyConnectedLayerPatch(updates) };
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
    if (patch instanceof FullyConnectedLayerPatch == false) throw new Error("Not FullyConnectedLayerPatch");
    accum[0].add_into(patch.updates);
  }

  to_json(): FullyConnectedLayerSerialized {
    return { weights: this.matrix.to_json(), activation: this.activation.id };
  }

  describe(c: Description) {
    const channels = c.channels ?? 1;
    if (channels != 1) throw new Error("FullyConnectedLayer has input with more than 1 channel");
    if (c.columns != this.input)
      throw new Error(`FullyConnectedLayer has mismatch between input ${this.input} and ${c.columns}`);

    const str = `FullyConnectedLayer (${this.input} x ${this.output} x 1)`;
    const next: Description = { rows: 1, columns: this.output };
    return { str, next };
  }
}

export class FullyConnectedLayerOutput extends LayerPropogationOutput {
  constructor(
    public readonly raw: Matrix,
    public readonly output: Matrix,
    public readonly iwb: Matrix,
  ) {
    super();
  }

  get_output(): Tensor {
    return new Tensor2D(this.output);
  }
}

export class FullyConnectedLayerPatch extends Patch {
  constructor(public readonly updates: Matrix) {
    super();
  }

  add(p: Patch): Patch {
    if (p instanceof FullyConnectedLayerPatch == false) throw new Error("Not FullyConnectedLayerPatch");
    return new FullyConnectedLayerPatch(this.updates.add(p.updates));
  }

  add_into(p: Patch) {
    if (p instanceof FullyConnectedLayerPatch == false) throw new Error("Not FullyConnectedLayerPatch");
    this.updates.add_into(p.updates);
  }

  scale(c: number) {
    return new FullyConnectedLayerPatch(this.updates.multiply_scalar(c));
  }
}

export interface FullyConnectedLayerSerialized {
  weights: MatrixSerialized;
  activation: string;
}

register_layer("FullyConnectedLayer", (data) => {
  const layer = new FullyConnectedLayer(
    data.params.input,
    data.params.output,
    get_activation(data.activation),
    create_seed(0),
  );
  layer.matrix = Matrix.from_existing(data.weights.data);
  return layer;
});
