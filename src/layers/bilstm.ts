import { Matrix } from "../matrix";
import { Description, Layer, LayerPropogationOutput, Patch, Tensor, Tensor3D, register_layer } from "../network";
import type { Optimizer } from "../loss/adamw";
import { LSTMLayer, LSTMLayerOutput, LSTMLayerPatch, LSTMLayerSerialized, lstm_layer_from_serialized } from "./lstm";
import { Seed, create_seed } from "../utils/rng";

// A bidirectional LSTM runs the sequence twice: a forward LSTMLayer over the
// steps as-is and a backward LSTMLayer over the reversed steps. The output of
// step t is the concatenation of the two directions' hidden states,
// [h_t^fwd, h_t^bwd], so each step outputs 2 * hidden_size features.
//
// The two directions own separate LSTMLayers (and therefore separate weights).
// Backpropagation through time is delegated to each direction: the combined
// per-step error is split into its two halves, the backward direction's errors
// are walked in reversed step order (it saw the reversed sequence), and the two
// directions' errors propagated back to the input are summed onto the original
// step order.
export class BiLSTMLayer extends Layer<BiLSTMLayerSerialized> {
  readonly type = "BiLSTMLayer";
  forward_lstm: LSTMLayer;
  backward_lstm: LSTMLayer;

  constructor(
    public readonly input_size: number,
    public readonly hidden_size: number,
    seed: Seed,
  ) {
    super();

    // an LSTMLayer derives the seeds of its four gate matrices from the seed
    // it is given, so the two directions get disjoint seed ranges
    this.forward_lstm = new LSTMLayer(input_size, hidden_size, seed);
    this.backward_lstm = new LSTMLayer(input_size, hidden_size, seed);
  }

  forward(input: Tensor): BiLSTMLayerOutput {
    if (input instanceof Tensor3D == false) throw new Error("Input not suitable for BiLSTMLayer.");

    const input_steps = input.matrix;
    if (input_steps.length === 0) throw new Error("BiLSTMLayer expects at least one time step");

    // make sure that all steps have the same size
    const { rows: step_rows, cols: step_cols } = input_steps[0];
    const matches = input_steps.every((step) => step.rows == step_rows && step.cols == step_cols);
    if (!matches) throw new Error("Input tensor matrices do not have consistent row and col count");
    if (step_rows !== 1) throw new Error(`BiLSTMLayer expects one row per time step, got ${step_rows}`);
    if (step_cols !== this.input_size)
      throw new Error(`BiLSTMLayer has mismatch between input ${this.input_size} and ${step_cols}`);

    // run the two directions: the forward direction over the sequence as-is,
    // the backward direction over the reversed sequence
    const forward_output = this.forward_lstm.forward(new Tensor3D(input_steps));
    const backward_output = this.backward_lstm.forward(new Tensor3D([...input_steps].reverse()));

    // realign the backward direction's hidden states with the original step
    // order, then concatenate the two directions per step: the output of step
    // t is [h_t^fwd, h_t^bwd]
    const backward_steps = [...backward_output.hidden_states].reverse();
    const output_steps = [] as Matrix[];
    for (let t = 0; t < input_steps.length; t++)
      output_steps.push(
        Matrix.from_existing([[...forward_output.hidden_states[t].row(0), ...backward_steps[t].row(0)]]),
      );

    return new BiLSTMLayerOutput(forward_output, backward_output, output_steps);
  }

  update(changes: Patch) {
    if (changes instanceof BiLSTMLayerPatch) {
      this.forward_lstm.update(changes.forward_updates);
      this.backward_lstm.update(changes.backward_updates);
    } else throw new Error("Incorrect class");
  }

  accept(optimizer: Optimizer, changes: Patch) {
    if (changes instanceof BiLSTMLayerPatch == false) throw new Error("Incorrect class");
    // each direction is its own LSTMLayer, so let it apply the update to its
    // half of the patch
    this.forward_lstm.accept(optimizer, changes.forward_updates);
    this.backward_lstm.accept(optimizer, changes.backward_updates);
  }

  accept_inplace(optimizer: Optimizer, changes: Patch) {
    if (changes instanceof BiLSTMLayerPatch == false) throw new Error("Incorrect class");
    this.forward_lstm.accept_inplace(optimizer, changes.forward_updates);
    this.backward_lstm.accept_inplace(optimizer, changes.backward_updates);
  }

  make_patch(gradients: Matrix[]) {
    const n = this.forward_lstm.param_matrices().length;
    return new BiLSTMLayerPatch(
      this.forward_lstm.make_patch(gradients.slice(0, n)) as LSTMLayerPatch,
      this.backward_lstm.make_patch(gradients.slice(n)) as LSTMLayerPatch,
    );
  }

  get_updates(error: Tensor, propogation_output: LayerPropogationOutput) {
    if (error instanceof Tensor3D == false || propogation_output instanceof BiLSTMLayerOutput == false)
      throw new Error("Incorrect classes passed to get_updates");

    const { forward_output, backward_output } = propogation_output;

    const error_steps = error.matrix;
    const num_steps = forward_output.hidden_states.length;
    if (error_steps.length !== num_steps)
      throw new Error(`BiLSTMLayer expected ${num_steps} error steps, got ${error_steps.length}`);

    const num_hidden = this.hidden_size;

    // split the combined [fwd, bwd] error row: the left half is the forward
    // direction's error, the right half the backward direction's. The backward
    // direction ran on the reversed sequence, so its errors are stored in
    // reversed step order (reversed position i is original step T - 1 - i).
    const forward_errors = new Array(num_steps) as Matrix[];
    const backward_errors = new Array(num_steps) as Matrix[];
    for (let t = 0; t < num_steps; t++) {
      const error_row = error_steps[t].row(0);
      if (error_row.length !== 2 * num_hidden)
        throw new Error(`BiLSTMLayer expected error rows of ${2 * num_hidden} columns, got ${error_row.length}`);

      forward_errors[t] = Matrix.from_existing([error_row.slice(0, num_hidden)]);
      backward_errors[num_steps - 1 - t] = Matrix.from_existing([error_row.slice(num_hidden)]);
    }

    // delegate backpropagation through time to each direction
    const forward = this.forward_lstm.get_updates(new Tensor3D(forward_errors), forward_output);
    const backward = this.backward_lstm.get_updates(new Tensor3D(backward_errors), backward_output);

    // sum the errors the two directions propagate back to the input, realigning
    // the backward direction's reversed steps to the original step order
    const new_error_steps = new Array(num_steps) as Matrix[];
    for (let t = 0; t < num_steps; t++) {
      const forward_error_row = forward.new_error.matrix[t].row(0);
      const backward_error_row = backward.new_error.matrix[num_steps - 1 - t].row(0);
      new_error_steps[t] = Matrix.from_existing([forward_error_row.map((v, i) => v + backward_error_row[i])]);
    }

    return {
      new_error: new Tensor3D(new_error_steps),
      patch: new BiLSTMLayerPatch(forward.patch, backward.patch),
    };
  }

  get_params() {
    return { input_size: this.input_size, hidden_size: this.hidden_size };
  }

  get_number_parameters() {
    // the two directions own separate LSTMLayers with separate weights
    return this.forward_lstm.get_number_parameters() + this.backward_lstm.get_number_parameters();
  }

  param_matrices(): Matrix[] {
    return [...this.forward_lstm.param_matrices(), ...this.backward_lstm.param_matrices()];
  }

  set_param_matrices(ms: Matrix[]) {
    const n = this.forward_lstm.param_matrices().length;
    this.forward_lstm.set_param_matrices(ms.slice(0, n));
    this.backward_lstm.set_param_matrices(ms.slice(n));
  }

  accumulate_gradients(patch: Patch, accum: Matrix[]) {
    if (patch instanceof BiLSTMLayerPatch == false) throw new Error("Not BiLSTMLayerPatch");
    const n = this.forward_lstm.param_matrices().length;
    this.forward_lstm.accumulate_gradients(patch.forward_updates, accum.slice(0, n));
    this.backward_lstm.accumulate_gradients(patch.backward_updates, accum.slice(n));
  }

  to_json(): BiLSTMLayerSerialized {
    return {
      forward: this.forward_lstm.to_json(),
      backward: this.backward_lstm.to_json(),
    };
  }

  describe(c: Description) {
    if (c.channels == null) throw new Error("BiLSTMLayer expects a sequence (channels = time steps)");
    if (c.rows !== 1) throw new Error(`BiLSTMLayer expects one row per time step, got ${c.rows}`);
    if (c.columns !== this.input_size)
      throw new Error(`BiLSTMLayer has mismatch between input ${this.input_size} and ${c.columns}`);

    const str = `BiLSTMLayer (${c.channels} steps, ${this.input_size} -> ${2 * this.hidden_size})`;
    const next: Description = { rows: 1, columns: 2 * this.hidden_size, channels: c.channels };
    return { str, next };
  }
}

export class BiLSTMLayerOutput extends LayerPropogationOutput {
  constructor(
    public readonly forward_output: LSTMLayerOutput, // forward direction, original step order
    public readonly backward_output: LSTMLayerOutput, // backward direction, reversed step order
    public readonly hidden_states: Matrix[], // 1 x (2 * hidden) per step: [fwd, bwd]
  ) {
    super();
  }

  get_output(): Tensor {
    return new Tensor3D(this.hidden_states);
  }
}

export class BiLSTMLayerPatch extends Patch {
  constructor(
    public readonly forward_updates: LSTMLayerPatch,
    public readonly backward_updates: LSTMLayerPatch,
  ) {
    super();
  }

  add(other: Patch): Patch {
    if (other instanceof BiLSTMLayerPatch == false) throw new Error("Not BiLSTMLayerPatch");
    return new BiLSTMLayerPatch(
      this.forward_updates.add(other.forward_updates) as LSTMLayerPatch,
      this.backward_updates.add(other.backward_updates) as LSTMLayerPatch,
    );
  }

  add_into(other: Patch) {
    if (other instanceof BiLSTMLayerPatch == false) throw new Error("Not BiLSTMLayerPatch");
    this.forward_updates.add_into(other.forward_updates);
    this.backward_updates.add_into(other.backward_updates);
  }

  scale(factor: number) {
    return new BiLSTMLayerPatch(
      this.forward_updates.scale(factor) as LSTMLayerPatch,
      this.backward_updates.scale(factor) as LSTMLayerPatch,
    );
  }
}

export interface BiLSTMLayerSerialized {
  forward: LSTMLayerSerialized;
  backward: LSTMLayerSerialized;
}

register_layer("BiLSTMLayer", (data) => {
  const layer = new BiLSTMLayer(data.params.input_size, data.params.hidden_size, create_seed(0));
  layer.forward_lstm = lstm_layer_from_serialized(data.forward);
  layer.backward_lstm = lstm_layer_from_serialized(data.backward);
  return layer;
});
