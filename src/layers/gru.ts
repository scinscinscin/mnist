import { sigmoid, tanh } from "../activations";
import { Matrix, MatrixSerialized } from "../matrix";
import { Description, Layer, LayerPropogationOutput, Patch, Tensor, Tensor3D, register_layer } from "../network";
import type { Optimizer } from "../loss/adamw";
import { Seed, create_seed } from "../utils/rng";

// A GRU processes a whole sequence in one forward pass (backpropagation
// through time in get_updates), so the network's per-sample training loop
// stays unchanged. A sequence of T steps of I features is a Tensor3D of T
// "channels", each a 1 x I row vector; the output is T channels of 1 x H.
//
// Each of the three gates (reset, update, candidate) owns its own weight
// matrix of shape (input_size + hidden_size + 1) x hidden_size. The last row
// of each matrix is that gate's bias (the fully-connected convention), so a
// gate's pre-activation is a single matmul of the shared row [x_t, h_{t-1}, 1]
// against its own matrix. The candidate gate's row is [x_t, r_t * h_{t-1}, 1]
// instead, so the previous state it sees is reset-gated.
//
//   r_t = sigmoid(W_r [x_t, h_{t-1}, 1])
//   z_t = sigmoid(W_z [x_t, h_{t-1}, 1])
//   n_t = tanh(W_n [x_t, r_t * h_{t-1}, 1])
//   h_t = z_t * h_{t-1} + (1 - z_t) * n_t
export class GRULayer extends Layer<GRULayerSerialized> {
  readonly type = "GRULayer";
  reset_gate_weights: Matrix;
  update_gate_weights: Matrix;
  candidate_gate_weights: Matrix;

  constructor(
    public readonly input_size: number,
    public readonly hidden_size: number,
    seed: Seed,
  ) {
    super();

    const num_gate_inputs = input_size + hidden_size + 1;
    const scale = 1 / Math.sqrt(input_size + hidden_size);
    this.reset_gate_weights = Matrix.from_uniform(num_gate_inputs, hidden_size, seed, scale);
    // bias the update gate towards keeping the previous state: its bias row is
    // initialized to +1 so the gate starts above 0.5 (sigmoid(1) ~= 0.73), the
    // GRU analogue of the LSTM forget gate bias
    this.update_gate_weights = Matrix.from_uniform(num_gate_inputs, hidden_size, seed, scale);
    {
      const off = (num_gate_inputs - 1) * hidden_size;
      for (let j = 0; j < hidden_size; j++) this.update_gate_weights.data[off + j] = 1;
    }
    this.candidate_gate_weights = Matrix.from_uniform(num_gate_inputs, hidden_size, seed, scale);
  }

  forward(input: Tensor): GRULayerOutput {
    if (input instanceof Tensor3D == false) throw new Error("Input not suitable for GRULayer.");

    const input_steps = input.matrix;
    if (input_steps.length === 0) throw new Error("GRULayer expects at least one time step");

    // make sure that all steps have the same size
    const { rows: step_rows, cols: step_cols } = input_steps[0];
    const matches = input_steps.every((step) => step.rows == step_rows && step.cols == step_cols);
    if (!matches) throw new Error("Input tensor matrices do not have consistent row and col count");
    if (step_rows !== 1) throw new Error(`GRULayer expects one row per time step, got ${step_rows}`);
    if (step_cols !== this.input_size)
      throw new Error(`GRULayer has mismatch between input ${this.input_size} and ${step_cols}`);

    const num_hidden = this.hidden_size;
    const reset_gate_preactivations = [] as Matrix[];
    const update_gate_preactivations = [] as Matrix[];
    const candidate_gate_preactivations = [] as Matrix[];
    const hidden_states = [] as Matrix[];

    let hidden_state = new Array<number>(num_hidden).fill(0);

    for (const time_step_input of input_steps) {
      const input_row = time_step_input.row(0);
      // the shared input to the reset and update gates at this step:
      // [x_t, h_{t-1}, 1]
      const combined_row = Matrix.from_existing([[...input_row, ...hidden_state, 1]]);

      const reset_gate_preactivation = combined_row.multiply(this.reset_gate_weights).row(0);
      const update_gate_preactivation = combined_row.multiply(this.update_gate_weights).row(0);

      reset_gate_preactivations.push(Matrix.from_existing([reset_gate_preactivation]));
      update_gate_preactivations.push(Matrix.from_existing([update_gate_preactivation]));

      const reset_gate = sigmoid.forward(reset_gate_preactivation);
      const update_gate = sigmoid.forward(update_gate_preactivation);

      // the candidate gate sees the previous state reset-gated by r_t, so its
      // shared row is [x_t, r_t * h_{t-1}, 1]
      const reset_hidden_row = hidden_state.map((h, unit) => h * reset_gate[unit]);
      const candidate_combined_row = Matrix.from_existing([[...input_row, ...reset_hidden_row, 1]]);
      const candidate_gate_preactivation = candidate_combined_row.multiply(this.candidate_gate_weights).row(0);
      candidate_gate_preactivations.push(Matrix.from_existing([candidate_gate_preactivation]));

      const candidate_gate = tanh.forward(candidate_gate_preactivation);

      // the next hidden state blends the reset-gated candidate with the
      // previous state: the update gate keeps the old state, (1 - z) takes in
      // the new one
      const next_hidden_state = [] as number[];
      for (let unit = 0; unit < num_hidden; unit++)
        next_hidden_state[unit] =
          update_gate[unit] * hidden_state[unit] + (1 - update_gate[unit]) * candidate_gate[unit];

      hidden_state = next_hidden_state;
      hidden_states.push(Matrix.from_existing([hidden_state]));
    }

    return new GRULayerOutput(
      reset_gate_preactivations,
      update_gate_preactivations,
      candidate_gate_preactivations,
      hidden_states,
      input_steps,
    );
  }

  update(changes: Patch) {
    if (changes instanceof GRULayerPatch) {
      this.reset_gate_weights = this.reset_gate_weights.add(changes.reset_gate_updates);
      this.update_gate_weights = this.update_gate_weights.add(changes.update_gate_updates);
      this.candidate_gate_weights = this.candidate_gate_weights.add(changes.candidate_gate_updates);
    } else throw new Error("Incorrect class");
  }

  accept(optimizer: Optimizer, changes: Patch) {
    if (changes instanceof GRULayerPatch == false) throw new Error("Incorrect class");
    const [reset_gate, update_gate, candidate_gate] = optimizer.step_pairs(this, [
      [this.reset_gate_weights, changes.reset_gate_updates],
      [this.update_gate_weights, changes.update_gate_updates],
      [this.candidate_gate_weights, changes.candidate_gate_updates],
    ]);
    this.reset_gate_weights = reset_gate;
    this.update_gate_weights = update_gate;
    this.candidate_gate_weights = candidate_gate;
  }

  accept_inplace(optimizer: Optimizer, changes: Patch) {
    if (changes instanceof GRULayerPatch == false) throw new Error("Incorrect class");
    optimizer.step_pairs_inplace(this, [
      [this.reset_gate_weights, changes.reset_gate_updates],
      [this.update_gate_weights, changes.update_gate_updates],
      [this.candidate_gate_weights, changes.candidate_gate_updates],
    ]);
  }

  make_patch(gradients: Matrix[]) {
    return new GRULayerPatch(gradients[0], gradients[1], gradients[2]);
  }

  get_updates(error: Tensor, propogation_output: LayerPropogationOutput) {
    if (error instanceof Tensor3D == false || propogation_output instanceof GRULayerOutput == false)
      throw new Error("Incorrect classes passed to get_updates");

    const {
      reset_gate_preactivations,
      update_gate_preactivations,
      candidate_gate_preactivations,
      hidden_states,
      input_steps,
    } = propogation_output;

    const num_steps = hidden_states.length;
    if (error.matrix.length !== num_steps)
      throw new Error(`GRULayer expected ${num_steps} error steps, got ${error.matrix.length}`);

    const num_hidden = this.hidden_size;
    const num_input = this.input_size;

    const reset_gate_updates = Matrix.init(num_input + num_hidden + 1, num_hidden);
    const update_gate_updates = Matrix.init(num_input + num_hidden + 1, num_hidden);
    const candidate_gate_updates = Matrix.init(num_input + num_hidden + 1, num_hidden);
    const new_error_steps = new Array(num_steps) as Matrix[];

    // gradient carried back through the recurrence: hidden_carry is dL/dh_{t-1}
    // from the step behind the current one
    let hidden_carry: ArrayLike<number> = new Array<number>(num_hidden).fill(0);

    for (let step_index = num_steps - 1; step_index >= 0; step_index--) {
      const error_step = error.matrix[step_index].row(0);
      const input_row = input_steps[step_index].row(0);
      const previous_hidden_state = step_index > 0 ? hidden_states[step_index - 1].row(0) : null;

      // recompute each gate value from its stored pre-activation
      const reset_gate = sigmoid.forward(reset_gate_preactivations[step_index].row(0));
      const update_gate = sigmoid.forward(update_gate_preactivations[step_index].row(0));
      const candidate_gate = tanh.forward(candidate_gate_preactivations[step_index].row(0));

      const reset_gate_preactivation_gradient = new Array<number>(num_hidden).fill(0);
      const update_gate_preactivation_gradient = new Array<number>(num_hidden).fill(0);
      const candidate_gate_preactivation_gradient = new Array<number>(num_hidden).fill(0);

      for (let unit = 0; unit < num_hidden; unit++) {
        const previous_state = previous_hidden_state ? previous_hidden_state[unit] : 0;
        // dL/dh_t: error from the loss at this step plus the recurrence
        // contribution propagated back from step t + 1
        const hidden_gradient = error_step[unit] + hidden_carry[unit];

        // dL/dz and dL/dn per unit, walking the chain rule back through the
        // blend h = z * h_{t-1} + (1 - z) * n: the update gate sees the
        // difference between the old and the new state, the candidate sees
        // (1 - z)
        const update_gate_gradient = hidden_gradient * (previous_state - candidate_gate[unit]);
        const candidate_gate_gradient = hidden_gradient * (1 - update_gate[unit]);

        // chain rule through each gate's own activation
        update_gate_preactivation_gradient[unit] = update_gate_gradient * update_gate[unit] * (1 - update_gate[unit]);
        candidate_gate_preactivation_gradient[unit] =
          candidate_gate_gradient * (1 - candidate_gate[unit] * candidate_gate[unit]);
      }

      // the reset gate reaches the previous state only through the candidate:
      // a_n[j] sees r_k * h_{t-1}[k] on weight row num_input + k, so
      // dL/dr_k = h_{t-1}[k] * (dL/da_n · W_n[hidden row k]), followed by the
      // sigmoid derivative
      for (let unit = 0; unit < num_hidden; unit++)
        reset_gate_preactivation_gradient[unit] =
          (previous_hidden_state ? previous_hidden_state[unit] : 0) *
          this.candidate_gate_hidden_gradient(unit, candidate_gate_preactivation_gradient) *
          reset_gate[unit] * (1 - reset_gate[unit]);

      /**
       * dL/dW per gate = combined_row (gate_preactivation_gradient)ᵀ,
       * accumulated over the sequence
       */
      this.accumulate_gate_updates(
        reset_gate_updates,
        reset_gate_preactivation_gradient,
        input_row,
        previous_hidden_state,
      );
      this.accumulate_gate_updates(
        update_gate_updates,
        update_gate_preactivation_gradient,
        input_row,
        previous_hidden_state,
      );
      // the candidate gate's hidden block saw the reset-gated previous state
      this.accumulate_gate_updates(
        candidate_gate_updates,
        candidate_gate_preactivation_gradient,
        input_row,
        previous_hidden_state == null ? null : previous_hidden_state.map((h, unit) => h * reset_gate[unit]),
      );

      const input_gradients = Matrix.init(1, num_input);
      for (let unit = 0; unit < num_input; unit++)
        input_gradients.set(
          0,
          unit,
          this.gradient_through_gates(
            unit,
            reset_gate_preactivation_gradient,
            update_gate_preactivation_gradient,
            candidate_gate_preactivation_gradient,
          ),
        );

      // dL/dh_{t-1}: the update gate blends h_{t-1} straight into h_t, so the
      // direct path carries hidden_gradient * z; every gate's hidden block
      // contributes (gate_preactivation_gradient · gate_row), and the candidate
      // gate's hidden block is extra-scaled by the reset gate because it saw
      // r_t * h_{t-1}
      const hidden_state_gradients = Matrix.init(1, num_hidden);
      const reset_w = this.reset_gate_weights.data;
      const update_w = this.update_gate_weights.data;
      for (let unit = 0; unit < num_hidden; unit++) {
        const hidden_gradient = error_step[unit] + hidden_carry[unit];
        let gradient = hidden_gradient * update_gate[unit];
        const row_off = (num_input + unit) * num_hidden;
        for (let other_unit = 0; other_unit < num_hidden; other_unit++) {
          gradient += reset_gate_preactivation_gradient[other_unit] * reset_w[row_off + other_unit];
          gradient += update_gate_preactivation_gradient[other_unit] * update_w[row_off + other_unit];
        }
        gradient += reset_gate[unit] * this.candidate_gate_hidden_gradient(unit, candidate_gate_preactivation_gradient);
        hidden_state_gradients.set(0, unit, gradient);
      }

      hidden_carry = hidden_state_gradients.row(0);
      new_error_steps[step_index] = input_gradients;
    }

    return {
      new_error: new Tensor3D(new_error_steps),
      patch: new GRULayerPatch(reset_gate_updates, update_gate_updates, candidate_gate_updates),
    };
  }

  // outer product of the gate's combined row with its pre-activation gradient
  // row, accumulated into that gate's update matrix
  private accumulate_gate_updates(
    gate_updates: Matrix,
    gate_preactivation_gradient: ArrayLike<number>,
    input_row: ArrayLike<number>,
    hidden_row: ArrayLike<number> | null,
  ) {
    const num_input = this.input_size;
    const num_hidden = this.hidden_size;
    const cols = gate_updates.cols;
    const d = gate_updates.data;

    for (let unit = 0; unit < num_hidden; unit++) {
      const gate_gradient = gate_preactivation_gradient[unit];

      for (let input_index = 0; input_index < num_input; input_index++)
        d[input_index * cols + unit] += input_row[input_index] * gate_gradient;
      for (let hidden_index = 0; hidden_index < num_hidden; hidden_index++)
        d[(num_input + hidden_index) * cols + unit] += (hidden_row ? hidden_row[hidden_index] : 0) * gate_gradient;
      d[(num_input + num_hidden) * cols + unit] += gate_gradient;
    }
  }

  // the gradient flowing to one hidden row of the candidate gate's weight
  // block: candidate_preactivation_gradient · W_n[hidden row]
  private candidate_gate_hidden_gradient(
    unit: number,
    candidate_gate_preactivation_gradient: ArrayLike<number>,
  ): number {
    const num_hidden = this.hidden_size;
    const row_off = (this.input_size + unit) * num_hidden;
    const row = this.candidate_gate_weights.data;

    let gradient = 0;
    for (let other_unit = 0; other_unit < num_hidden; other_unit++)
      gradient += candidate_gate_preactivation_gradient[other_unit] * row[row_off + other_unit];
    return gradient;
  }

  // the gradient flowing to one row of the weight block, summed over the three
  // gates: each gate contributes (gate_preactivation_gradient · gate_row)
  private gradient_through_gates(
    weight_row_index: number,
    reset_gate_preactivation_gradient: ArrayLike<number>,
    update_gate_preactivation_gradient: ArrayLike<number>,
    candidate_gate_preactivation_gradient: ArrayLike<number>,
  ) {
    const num_hidden = this.hidden_size;
    let gradient = 0;
    const rw = this.reset_gate_weights.data;
    const uw = this.update_gate_weights.data;
    const cw = this.candidate_gate_weights.data;
    const row_off = weight_row_index * num_hidden;
    for (let unit = 0; unit < num_hidden; unit++) {
      gradient += reset_gate_preactivation_gradient[unit] * rw[row_off + unit];
      gradient += update_gate_preactivation_gradient[unit] * uw[row_off + unit];
      gradient += candidate_gate_preactivation_gradient[unit] * cw[row_off + unit];
    }
    return gradient;
  }

  get_params() {
    return { input_size: this.input_size, hidden_size: this.hidden_size };
  }

  get_number_parameters() {
    // one (input_size + hidden_size + 1) x hidden_size matrix per gate
    return (
      this.reset_gate_weights.rows * this.reset_gate_weights.cols +
      this.update_gate_weights.rows * this.update_gate_weights.cols +
      this.candidate_gate_weights.rows * this.candidate_gate_weights.cols
    );
  }

  param_matrices(): Matrix[] {
    return [this.reset_gate_weights, this.update_gate_weights, this.candidate_gate_weights];
  }

  set_param_matrices(ms: Matrix[]) {
    this.reset_gate_weights = ms[0];
    this.update_gate_weights = ms[1];
    this.candidate_gate_weights = ms[2];
  }

  accumulate_gradients(patch: Patch, accum: Matrix[]) {
    if (patch instanceof GRULayerPatch == false) throw new Error("Not GRULayerPatch");
    accum[0].add_into(patch.reset_gate_updates);
    accum[1].add_into(patch.update_gate_updates);
    accum[2].add_into(patch.candidate_gate_updates);
  }

  to_json(): GRULayerSerialized {
    return {
      reset_gate_weights: this.reset_gate_weights.to_json(),
      update_gate_weights: this.update_gate_weights.to_json(),
      candidate_gate_weights: this.candidate_gate_weights.to_json(),
    };
  }

  describe(c: Description) {
    if (c.channels == null) throw new Error("GRULayer expects a sequence (channels = time steps)");
    if (c.rows !== 1) throw new Error(`GRULayer expects one row per time step, got ${c.rows}`);
    if (c.columns !== this.input_size)
      throw new Error(`GRULayer has mismatch between input ${this.input_size} and ${c.columns}`);

    const str = `GRULayer (${c.channels} steps, ${this.input_size} -> ${this.hidden_size})`;
    const next: Description = { rows: 1, columns: this.hidden_size, channels: c.channels };
    return { str, next };
  }
}

export class GRULayerOutput extends LayerPropogationOutput {
  constructor(
    public readonly reset_gate_preactivations: Matrix[], // 1 x hidden per step
    public readonly update_gate_preactivations: Matrix[], // 1 x hidden per step
    public readonly candidate_gate_preactivations: Matrix[], // 1 x hidden per step
    public readonly hidden_states: Matrix[], // 1 x hidden per step (the output)
    public readonly input_steps: Matrix[],
  ) {
    super();
  }

  get_output(): Tensor {
    return new Tensor3D(this.hidden_states);
  }
}

export class GRULayerPatch extends Patch {
  constructor(
    public readonly reset_gate_updates: Matrix,
    public readonly update_gate_updates: Matrix,
    public readonly candidate_gate_updates: Matrix,
  ) {
    super();
  }

  add(other: Patch): Patch {
    if (other instanceof GRULayerPatch == false) throw new Error("Not GRULayerPatch");
    return new GRULayerPatch(
      this.reset_gate_updates.add(other.reset_gate_updates),
      this.update_gate_updates.add(other.update_gate_updates),
      this.candidate_gate_updates.add(other.candidate_gate_updates),
    );
  }

  add_into(other: Patch) {
    if (other instanceof GRULayerPatch == false) throw new Error("Not GRULayerPatch");
    this.reset_gate_updates.add_into(other.reset_gate_updates);
    this.update_gate_updates.add_into(other.update_gate_updates);
    this.candidate_gate_updates.add_into(other.candidate_gate_updates);
  }

  scale(factor: number) {
    return new GRULayerPatch(
      this.reset_gate_updates.multiply_scalar(factor),
      this.update_gate_updates.multiply_scalar(factor),
      this.candidate_gate_updates.multiply_scalar(factor),
    );
  }
}

export interface GRULayerSerialized {
  reset_gate_weights: MatrixSerialized;
  update_gate_weights: MatrixSerialized;
  candidate_gate_weights: MatrixSerialized;
}

// Rebuild a GRULayer from its serialized gate weights; the input and hidden
// sizes are derived from the gate weight shape
// (input_size + hidden_size + 1) x hidden_size
export function gru_layer_from_serialized(weights: GRULayerSerialized): GRULayer {
  const hidden_size = weights.reset_gate_weights.cols;
  const input_size = weights.reset_gate_weights.rows - hidden_size - 1;
  const layer = new GRULayer(input_size, hidden_size, create_seed(0));
  layer.reset_gate_weights = Matrix.from_existing(weights.reset_gate_weights.data);
  layer.update_gate_weights = Matrix.from_existing(weights.update_gate_weights.data);
  layer.candidate_gate_weights = Matrix.from_existing(weights.candidate_gate_weights.data);
  return layer;
}

register_layer("GRULayer", (data) => gru_layer_from_serialized(data));
