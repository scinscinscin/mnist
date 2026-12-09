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

  /**
   * In-place variant of step: apply the update directly into each layer's
   * weight matrices (via accept_inplace) instead of returning new matrices.
   * Parallel training uses this so the update lands in the shared buffer that
   * the worker threads read from.
   */
  abstract step_inplace(layers: Layer[], patches: Patch[]): void;

  /**
   * In-place variant of step_pairs: advance the optimizer state and write the
   * updated weights directly into each pair's weights matrix (its `data`
   * buffer, which may be backed by shared memory).
   */
  abstract step_pairs_inplace(layer: Layer, pairs: [Matrix, Matrix][]): void;
}

/**
 * Maps an optimizer step (1-based, the same index as AdamW's internal step
 * counter) to the learning rate to apply at that step. A scheduler owns the
 * rate curve for the whole training run, independent of which layer or batch
 * the step covers.
 */
export interface Scheduler {
  lr(step: number): number;
}

/**
 * Linear warmup followed by cosine decay: the rate rises linearly from 0 to
 * base_lr over warmup_steps, then decays cosinusoidally from base_lr to min_lr
 * over decay_steps and holds at min_lr once the decay horizon is reached.
 * Set warmup_steps to 0 to skip the warmup and start decaying from step 1.
 */
export class WarmupDecay implements Scheduler {
  public readonly base_lr: number;
  public readonly warmup_steps: number = 0;
  public readonly decay_steps: number = 1;
  public readonly min_lr: number = 0;

  constructor(config: { base_lr: number; warmup_steps?: number; decay_steps?: number; min_lr?: number }) {
    this.base_lr = config.base_lr;
    this.warmup_steps = config.warmup_steps ?? 0;
    this.decay_steps = config.decay_steps ?? 1;
    this.min_lr = config.min_lr ?? 0;
  }

  lr(step: number): number {
    if (this.warmup_steps > 0 && step <= this.warmup_steps) return this.base_lr * (step / this.warmup_steps);

    const t = Math.min(1, (step - this.warmup_steps) / this.decay_steps);
    const cosine = (1 + Math.cos(Math.PI * t)) / 2;
    return this.min_lr + (this.base_lr - this.min_lr) * cosine;
  }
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
 *
 * Without a scheduler the static learning_rate applies for the whole run.
 * Pass a Scheduler to vary the rate over time; it is consulted once per
 * optimizer step and overrides learning_rate for the entire step.
 */
export class AdamW extends Optimizer {
  private t = 0;
  private states = new Map<Layer, ParamState[]>();
  public readonly learning_rate: number = 0.001;
  public readonly beta1: number = 0.9;
  public readonly beta2: number = 0.999;
  public readonly epsilon: number = 1e-8;
  public readonly weight_decay: number = 0.01;
  public readonly scheduler?: Scheduler;

  constructor(config?: { lr?: number; beta1?: number; beta2?: number; weight_decay?: number; scheduler?: Scheduler }) {
    super();

    this.learning_rate = config?.lr ?? 0.001;
    this.beta1 = config?.beta1 ?? 0.9;
    this.beta2 = config?.beta2 ?? 0.999;
    this.weight_decay = config?.weight_decay ?? 0.01;
    this.scheduler = config?.scheduler;
  }

  step(layers: Layer[], patches: Patch[]): void {
    this.t++;
    for (let i = 0; i < layers.length; i++) layers[i].accept(this, patches[i]);
  }

  step_inplace(layers: Layer[], patches: Patch[]): void {
    this.t++;
    for (let i = 0; i < layers.length; i++) layers[i].accept_inplace(this, patches[i]);
  }

  /**
   * Weight decay for one parameter of a layer: the layer's own rate for that
   * parameter (see Layer.weight_decay_rates) when it declares one, otherwise
   * the optimizer's default weight decay.
   */
  private decay_rate(layer: Layer, pair_index: number): number {
    const rates = layer.weight_decay_rates();
    if (rates != null && pair_index < rates.length) return rates[pair_index];
    return this.weight_decay;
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
    const lr = this.scheduler?.lr(this.t) ?? this.learning_rate;
    const decay_rates = pairs.map((_, i) => this.decay_rate(layer, i));

    return pairs.map(([weights, gradient], i) => {
      const state = states[i];
      const updated = Matrix.init(weights.rows, weights.cols);

      const n = weights.data.length;
      const mdata = state.m.data;
      const vdata = state.v.data;
      const gdata = gradient.data;
      const wdata = weights.data;
      const udata = updated.data;
      const wd = decay_rates[i];
      for (let idx = 0; idx < n; idx++) {
        const m = this.beta1 * mdata[idx] + (1 - this.beta1) * gdata[idx];
        const v = this.beta2 * vdata[idx] + (1 - this.beta2) * gdata[idx] * gdata[idx];
        mdata[idx] = m;
        vdata[idx] = v;

        const m_hat = m / bias_correction_1;
        const v_hat = v / bias_correction_2;

        udata[idx] = wdata[idx] + (lr * m_hat) / (Math.sqrt(v_hat) + this.epsilon) - lr * wd * wdata[idx];
      }

      return updated;
    });
  }

  // Same math as step_pairs, but writes the update into the existing weights
  // buffer (which may be shared memory) instead of allocating a new matrix.
  step_pairs_inplace(layer: Layer, pairs: [Matrix, Matrix][]): void {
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
    const lr = this.scheduler?.lr(this.t) ?? this.learning_rate;
    const decay_rates = pairs.map((_, i) => this.decay_rate(layer, i));

    for (let i = 0; i < pairs.length; i++) {
      const [weights, gradient] = pairs[i];
      const state = states[i];
      const n = weights.data.length;
      const mdata = state.m.data;
      const vdata = state.v.data;
      const gdata = gradient.data;
      const wdata = weights.data;
      const wd = decay_rates[i];
      for (let idx = 0; idx < n; idx++) {
        const m = this.beta1 * mdata[idx] + (1 - this.beta1) * gdata[idx];
        const v = this.beta2 * vdata[idx] + (1 - this.beta2) * gdata[idx] * gdata[idx];
        mdata[idx] = m;
        vdata[idx] = v;

        const m_hat = m / bias_correction_1;
        const v_hat = v / bias_correction_2;

        wdata[idx] = wdata[idx] + (lr * m_hat) / (Math.sqrt(v_hat) + this.epsilon) - lr * wd * wdata[idx];
      }
    }
  }
}
