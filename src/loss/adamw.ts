import { Matrix } from "../matrix";
import type { Layer, Patch } from "../network";

/**
 * Strategy for updating a network's parameters during training. A plain
 * number in TrainingConfig.learning_rate applies the static update
 * w += lr * gradient with the same rate for the whole training; an Optimizer
 * takes over the update entirely and may vary the learning rate and keep
 * per-parameter state across batches.
 *
 * The update is a visitor pattern: step visits each layer via accept, and the
 * layer pairs its own matrices with the matching patch and hands them to
 * step_pairs, so the optimizer never needs to know the layer's shape.
 */
export abstract class Optimizer {
  /**
   * Perform one optimizer step over all layers. Patches are aligned with the
   * layers (first layer first) and are the batch-averaged gradients in
   * ascent direction, unscaled by any learning rate.
   */
  abstract step(layers: Layer[], patches: Patch[]): void;

  /**
   * Called from a layer's accept method: advance the optimizer state and
   * return the updated weight matrix for each (weights, gradient) pair, in
   * the same order as the input pairs.
   */
  abstract step_pairs(layer: Layer, pairs: [Matrix, Matrix][]): Matrix[];
}

interface ParamState {
  m: Matrix; // first moment of the ascent-direction gradient
  v: Matrix; // second moment of the squared ascent-direction gradient
}

/**
 * AdamW optimizer (decoupled weight decay Adam). The gradients in this
 * codebase are the ascent direction (Layer.update adds them to the weights),
 * so the Adam term is added to the weights and the decoupled weight decay is
 * subtracted separately.
 */
export class AdamW extends Optimizer {
  private t = 0;
  private states = new Map<Layer, ParamState[]>();

  constructor(
    public readonly learning_rate: number = 0.001,
    public readonly beta1: number = 0.9,
    public readonly beta2: number = 0.999,
    public readonly epsilon: number = 1e-8,
    public readonly weight_decay: number = 0.01,
  ) {
    super();
  }

  step(layers: Layer[], patches: Patch[]): void {
    this.t++;
    for (let i = 0; i < layers.length; i++) layers[i].accept(this, patches[i]);
  }

  // Advance the optimizer state and return the updated weight matrix for each
  // (weights, gradient) pair, in the same order as the input pairs.
  step_pairs(layer: Layer, pairs: [Matrix, Matrix][]): Matrix[] {
    let states = this.states.get(layer);
    if (states == null) {
      states = pairs.map(([weights]) => ({
        m: Matrix.init(weights.rows, weights.cols),
        v: Matrix.init(weights.rows, weights.cols),
      }));

      this.states.set(layer, states);
    }

    const bias_correction_1 = 1 - Math.pow(this.beta1, this.t);
    const bias_correction_2 = 1 - Math.pow(this.beta2, this.t);
    const lr = this.learning_rate;

    return pairs.map(([weights, gradient], i) => {
      const state = states[i];
      const updated = Matrix.init(weights.rows, weights.cols);

      for (let r = 0; r < weights.rows; r++)
        for (let c = 0; c < weights.cols; c++) {
          const m = this.beta1 * state.m.arr[r][c] + (1 - this.beta1) * gradient.arr[r][c];
          const v = this.beta2 * state.v.arr[r][c] + (1 - this.beta2) * gradient.arr[r][c] * gradient.arr[r][c];
          state.m.arr[r][c] = m;
          state.v.arr[r][c] = v;

          const m_hat = m / bias_correction_1;
          const v_hat = v / bias_correction_2;

          updated.arr[r][c] =
            weights.arr[r][c] +
            (lr * m_hat) / (Math.sqrt(v_hat) + this.epsilon) -
            lr * this.weight_decay * weights.arr[r][c];
        }

      return updated;
    });
  }
}
