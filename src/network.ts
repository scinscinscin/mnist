import { Matrix } from "./matrix";
import fs from "node:fs";
import type { Optimizer } from "./loss/adamw";
import { tqdm } from "./utils/tqdm";
import { ParallelTrainer } from "./parallel";
import { fisher_yates, mulberry32, Seed } from "./utils/rng";

export type Sample = { input: Tensor; label: Tensor; mask?: Tensor2D };

export abstract class Tensor {
  t = "";
}

export class Tensor2D extends Tensor {
  constructor(public matrix: Matrix) {
    super();
  }
}

export class Tensor3D extends Tensor {
  constructor(public matrix: Matrix[]) {
    super();
  }
}

/**
 * Validate an optional per-time-step mask against a sequence of `num_steps`
 * steps and return the mask row for the caller to use in its forward/backward
 * pass. The mask is a 1 x T Tensor2D whose single row marks which time steps
 * are valid (1) and which are padding (0); T must equal the sequence length.
 * Returns null when no mask is given.
 */
export function validate_step_mask(mask: Tensor2D | undefined, num_steps: number, layer: string): Float64Array | null {
  if (mask == null) return null;
  if (mask instanceof Tensor2D == false) throw new Error(`${layer} expects a Tensor2D mask`);
  const { rows, cols } = mask.matrix;
  if (rows !== 1) throw new Error(`${layer} expects a 1 x T mask, got ${rows} x ${cols}`);
  if (cols !== num_steps) throw new Error(`${layer} mask has ${cols} time steps but the input has ${num_steps}`);
  return mask.matrix.row(0);
}

export type TrainingConfig<T extends Benchmarker<any>> = {
  max_epochs?: number;
  batch_size?: number;
  learning_rate?: number | Optimizer;
  benchmark_every?: number;
  best_weights?: string;
  /**
   * Opt-in data-parallel training: split each mini-batch across this many
   * worker threads. The workers read the shared weights and write per-worker
   * gradient regions in shared memory; the main thread combines the gradients
   * in a fixed order and applies the optimizer, so running with the same
   * worker count is deterministic. Omit or 0 for serial training.
   */
  parallel?: number;
  /**
   * Module that registers the benchmarker's factory via register_benchmarker.
   * Required for parallel training (config.parallel) with a benchmarker that
   * is not one of the library's built-ins: worker threads do not share the
   * main thread's module registry, so the worker requires this module for its
   * registration side effect. Absolute, or relative to the process working
   * directory.
   */
  benchmarker_module?: string;
  /**
   * Score computed from the benchmark stats that drives best-weights selection
   * and early stopping (e.g. `(stats) => stats.f1` to select on macro F1
   * instead of the benchmark's primary figure). Defaults to the benchmark's
   * primary return figure.
   */
  best_metric?: (stats: T extends Benchmarker<infer S> ? S : never) => number;
  /**
   * Stop training after this many consecutive benchmark evaluations without an
   * improvement in the selection score. Counted in benchmark evaluations (so
   * `benchmark_every` determines how many epochs each unit covers); unset or
   * 0 disables early stopping.
   */
  early_stop_patience?: number;
};

export type SerializedLayer = {
  type: string;
  params: { [key: string]: any };
  [key: string]: any;
};

type LayerFactory = (data: any, seed?: Seed) => Layer;
const layer_factories = new Map<string, LayerFactory>();
export function register_layer(type: string, factory: LayerFactory) {
  layer_factories.set(type, factory);
}

type BenchmarkerFactory = (config: { [key: string]: any }) => Benchmarker<any>;
const benchmarker_factories = new Map<string, BenchmarkerFactory>();
/**
 * Register a benchmarker factory so parallel training can rebuild the
 * benchmarker inside worker threads. The factory receives the plain config
 * object the benchmarker's worker_config() returned on the main thread (the
 * benchmark samples themselves stay on the main thread; workers only need
 * compute_loss/compute_error). Custom benchmarkers must call this from a
 * module and pass its path as the benchmarker_module training config; the
 * library's built-in losses register themselves on import.
 */
export function register_benchmarker(type: string, factory: BenchmarkerFactory) {
  benchmarker_factories.set(type, factory);
}

// Rebuild a benchmarker from its type name and worker config. Parallel workers
// use this on their side of the spawn boundary.
export function benchmarker_from_config(type: string, config: { [key: string]: any }): Benchmarker<any> {
  const factory = benchmarker_factories.get(type);
  if (factory == null)
    throw new Error(
      `No benchmarker factory registered for type "${type}"; custom benchmarkers must register via register_benchmarker in the module passed as the benchmarker_module training config`,
    );
  return factory(config);
}

// Rebuild a single layer from its serialized form (the same shape write/
// serialize produce). Composite layers use this to rebuild their children.
// `seed` feeds the RNG streams of layers that keep one after deserialization
// (dropout, attention dropout); the shared counter advances as layers are
// rebuilt, so every layer gets a distinct, deterministic stream. Omit it to
// fall back to a fresh seed per layer.
export function layer_from_serialized(data: SerializedLayer, seed?: Seed): Layer {
  const factory = layer_factories.get(data.type);
  if (factory == null) throw new Error(`No layer factory registered for type "${data.type}"; import its module`);
  return factory(data, seed);
}

export abstract class LayerFunction {
  abstract use(nn: NeuralNetwork): NeuralNetwork;
}

export type TrainingOutput<ReturnedStatistics> = [
  NeuralNetwork<ReturnedStatistics>,
  { loss: number; time: number }[],
  { epoch: number; stats: ReturnedStatistics }[],
];

export class NeuralNetwork<ReturnedStatistics = any> {
  constructor(
    private readonly loss_fn: Benchmarker<ReturnedStatistics>,
    private readonly seed: Seed,
  ) {}

  layers: Layer[] = [];

  add_layer(layer: Layer | LayerFunction) {
    if (layer instanceof LayerFunction) return layer.use(this);

    this.layers.push(layer);
    return this;
  }

  forward(input: Tensor, is_training: boolean, mask?: Tensor2D) {
    let i = input;
    let intermediates = [] as LayerPropogationOutput[];

    for (const layer of this.layers) {
      const x = layer.forward(i, is_training, mask);
      i = x.get_output();
      intermediates.push(x);
    }

    return { final: i, intermediates };
  }

  get_updates(label: Tensor, a: ReturnType<NeuralNetwork["forward"]>, mask?: Tensor2D) {
    let error: Tensor = this.loss_fn.compute_error(label, a.final, mask);
    const layer_updates: Patch[] = [];

    for (let layer_idx = this.layers.length - 1; layer_idx >= 0; layer_idx--) {
      const layer = this.layers[layer_idx];
      const propogation_output = a.intermediates[layer_idx];
      const { patch, new_error } = layer.get_updates(error, propogation_output, mask);

      layer_updates.push(patch);
      error = new_error;
    }

    return layer_updates;
  }

  write(file: string) {
    const layers = this.layers.map(
      (layer): SerializedLayer => ({ type: layer.type, params: layer.get_params(), ...layer.to_json() }),
    );

    const o = { version: 1, layers };
    fs.writeFileSync(file, JSON.stringify(o));
  }

  save(file: string, config: { best: boolean }) {
    if (config.best == false) return this.write(file);
    else if (this.trained_best_weights != null) {
      console.log(`Saving highest accuracy weights ${this.trained_best_weights.acc.toFixed(1)}%... `);
      return fs.copyFileSync(this.trained_best_weights.file, file);
    }

    // Network was not trained since being instantiated
    console.log("Network not benchmarked, saving present weights");
    return this.write(file);
  }

  // Rebuild a network from a weights file written by save. The loss function
  // is not part of the file (it owns the benchmark data), so it is passed in.
  static load(file: string, loss_fn: Benchmarker<any>, seed: Seed): NeuralNetwork {
    // Each layer module self-registers its factory on import. In a CommonJS
    // environment (tsx) we require them here so a weights file can be loaded
    // without the caller importing every layer; in environments where require
    // cannot resolve them (ESM bundlers, test runners) the caller is expected
    // to have imported the layers it uses directly. A missing factory still
    // fails later with an explicit "import its module" error.
    if (typeof require === "function") {
      for (const m of [
        "./layers/convolutional",
        "./layers/fully_connected",
        "./layers/dropout",
        "./layers/layernorm",
        "./layers/positional_embedding",
        "./layers/sequential",
        "./layers/lstm",
        "./layers/gru",
        "./layers/bilstm",
        "./layers/attention/self_attention",
        "./layers/residual",
        "./layers/transformer",
        "./layers/series",
      ])
        require(m);
    }

    const raw = JSON.parse(fs.readFileSync(file, "utf8"));
    const layers = raw?.layers;
    if (layers == null || Array.isArray(layers) == false) throw new Error(`${file} is not a valid weights file`);

    return NeuralNetwork.from_serialized(loss_fn, layers as SerializedLayer[], seed);
  }

  // Build a network from in-memory serialized layer data (the same shape that
  // write/serialize produce). The parallel workers use this to rebuild the
  // architecture on their side before pointing their parameters at the shared
  // buffer.
  static from_serialized(loss_fn: Benchmarker<any>, layers: SerializedLayer[], seed: Seed): NeuralNetwork {
    const nn = new NeuralNetwork(loss_fn, seed);
    for (const data of layers) {
      // pass the shared seed so each layer's surviving RNG stream (dropout,
      // attention dropout) is distinct and deterministic; the counter advances
      // per layer instead of every factory restarting at seed 0
      nn.layers.push(layer_from_serialized(data, seed));
    }
    return nn;
  }

  describe(c: Description) {
    let current = c;

    console.log("Neural Network:");
    console.log(` - Input dimensions: (${current.rows} x ${current.columns} x ${current.channels ?? 1})`);
    for (const layer of this.layers) {
      const { next, str } = layer.describe(current);
      console.log(` - ${str}`);
      current = next;
    }
    console.log(` - Output dimensions: (${current.rows} x ${current.columns} x ${current.channels ?? 1})`);
  }

  // total number of trainable parameters across all layers
  get_parameter_count() {
    return this.layers.reduce((sum, layer) => sum + layer.get_number_parameters(), 0);
  }

  private run_epoch(samples: Sample[], epoch_index: number, config?: TrainingConfig<Benchmarker<ReturnedStatistics>>) {
    const batch_size = config?.batch_size ?? 32;
    const learning_rate = config?.learning_rate ?? 1.0;

    let total_loss = 0;
    let count = 0;

    const total_batches = Math.ceil(samples.length / batch_size);
    const progress = tqdm(epoch_index);

    for (let b = 0, batch_index = 0; b < samples.length; b += batch_size, batch_index++) {
      const chunk = samples.slice(b, b + batch_size);
      let cumulative_patches: Patch[] | null = null;
      let batch_loss = 0;

      for (let sample_index = 0; sample_index < chunk.length; sample_index++) {
        const sample = chunk[sample_index];

        const pred = this.forward(sample.input, true, sample.mask);
        batch_loss += this.loss_fn.compute_loss(sample.label, pred.final, sample.mask);

        const sample_update = this.get_updates(sample.label, pred, sample.mask);
        if (cumulative_patches == null) {
          // The first sample's patch becomes the accumulator; the rest are
          // added in-place to avoid a fresh gradient matrix per sample.
          cumulative_patches = sample_update;
        } else {
          for (let k = 0; k < cumulative_patches.length; k++) cumulative_patches[k].add_into(sample_update[k]);
        }
      }

      // Render once per batch (not per sample): process.stdout.write is
      // synchronous against a TTY, so per-sample updates added up to a
      // non-trivial fraction of epoch time.
      progress.update(
        { current: batch_index + 1, total: total_batches },
        { current: b + chunk.length, total: samples.length },
        batch_loss,
      );

      // get_updates returns updates in reverse order (last layer first), so reverse
      // before zipping onto this.layers (first layer first).
      if (typeof learning_rate === "number") {
        const normalized = cumulative_patches!.map((e) => e.scale(learning_rate / chunk.length)).reverse();
        for (let i = 0; i < this.layers.length; i++) this.layers[i].update(normalized[i]);
      } else {
        // the optimizer applies its own learning rate and state, so the
        // patches are only averaged over the batch, not scaled by a rate
        const normalized = cumulative_patches!.map((e) => e.scale(1 / chunk.length)).reverse();
        learning_rate.step(this.layers, normalized);
      }

      total_loss += batch_loss;
      count += chunk.length;
    }

    const epoch_loss = total_loss / count;
    const time = progress.finish(epoch_loss);
    return [epoch_loss, time] as const;
  }

  trained_best_weights: { file: string; acc: number } | null = null;
  train(
    unshuffled: Sample[],
    config?: TrainingConfig<Benchmarker<ReturnedStatistics>>,
  ): Promise<TrainingOutput<ReturnedStatistics>> {
    const max_epochs = config?.max_epochs ?? 100;
    const benchmark_every = config?.benchmark_every ?? 10;
    const best_weights = config?.best_weights;
    const best_metric = config?.best_metric;
    const patience = config?.early_stop_patience;

    console.log(
      `Training for ${max_epochs} epoch(s), benchmarking every ${benchmark_every} epoch(s), early stopping after ${patience} stagnated evaluation(s)`,
    );

    // Data-parallel path: returns a promise; the serial path below stays
    // synchronous and returns `this` so existing call sites keep working.
    if (config?.parallel) return this.train_parallel(unshuffled, config);

    let last_overall_pct = null as number | null;
    let best_score = -Infinity;
    let stalled_evaluations = 0;

    const epoch_history = [] as { loss: number; time: number }[];
    const benchmark_history = [] as { epoch: number; stats: any }[];

    for (let i = 0; i <= max_epochs; i++) {
      // shuffle a copy: fisher_yates sorts in place, and the caller's
      // (unshuffled) array must keep its original order across epochs and
      // across repeated train() calls
      const samples = fisher_yates(unshuffled.slice(), mulberry32(this.seed));
      const [epoch_loss, epoch_time] = this.run_epoch(samples, i, config);
      epoch_history.push({ loss: epoch_loss, time: epoch_time });

      if (i % benchmark_every == 0) {
        const [figures, stats] = this.loss_fn.benchmark(this);
        benchmark_history.push({ epoch: i, stats });

        if (last_overall_pct == null || last_overall_pct <= figures) last_overall_pct = figures;

        // the selection score (the benchmark figure, or best_metric over the
        // stats) drives both best-weights saving and early stopping
        const score: number = best_metric != null ? best_metric(stats) : figures;
        if (score > best_score) {
          best_score = score;
          stalled_evaluations = 0;

          if (best_weights != null) {
            this.write(best_weights);
            this.trained_best_weights = { file: best_weights, acc: figures };
            console.log(`Best weights (score ${score.toFixed(4)} at epoch ${i}) saved to ${best_weights}`);
          }
        } else {
          stalled_evaluations++;
          if (patience != null && patience > 0 && stalled_evaluations >= patience) {
            console.log(`Early stopping at epoch ${i}: no score improvement in ${patience} benchmark evaluation(s)`);
            break;
          }
        }
      }
    }

    return Promise.resolve([this, epoch_history, benchmark_history]);
  }

  /**
   * Data-parallel counterpart of the serial epoch loop. Weights live in a
   * shared buffer the workers read; gradients are combined in a fixed order
   * and the optimizer is applied on the main thread, so a given worker count
   * is deterministic. Returns a promise (the serial path is synchronous).
   */
  private async train_parallel(
    unshuffled: Sample[],
    config: TrainingConfig<Benchmarker<ReturnedStatistics>>,
  ): Promise<TrainingOutput<ReturnedStatistics>> {
    const max_epochs = config.max_epochs ?? 100;
    const benchmark_every = config.benchmark_every ?? 10;
    const best_weights = config.best_weights;
    const best_metric = config.best_metric;
    const patience = config.early_stop_patience;
    let last_overall_pct = null as number | null;
    let best_score = -Infinity;
    let stalled_evaluations = 0;

    const epoch_history = [] as { loss: number; time: number }[];
    const benchmark_history = [] as { epoch: number; stats: any }[];

    const trainer = await ParallelTrainer.create(
      this,
      config.parallel as number,
      unshuffled,
      this.seed,
      config.benchmarker_module,
    );
    try {
      for (let i = 0; i <= max_epochs; i++) {
        const [epoch_loss, epoch_time] = await trainer.runEpoch(i, config);
        epoch_history.push({ loss: epoch_loss, time: epoch_time });

        if (i % benchmark_every == 0) {
          const [figures, stats] = this.loss_fn.benchmark(this);
          benchmark_history.push({ epoch: i, stats });

          if (last_overall_pct == null || last_overall_pct <= figures) last_overall_pct = figures;

          // same selection score and early stopping as the serial train loop
          const score = best_metric != null ? best_metric(stats) : figures;
          if (score > best_score) {
            best_score = score;
            stalled_evaluations = 0;
            if (best_weights != null) {
              this.write(best_weights);
              this.trained_best_weights = { file: best_weights, acc: figures };
              console.log(`Best weights (score ${score.toFixed(4)} at epoch ${i}) saved to ${best_weights}`);
            }
          } else {
            stalled_evaluations++;
            if (patience != null && patience > 0 && stalled_evaluations >= patience) {
              console.log(`Early stopping at epoch ${i}: no score improvement in ${patience} benchmark evaluation(s)`);
              break;
            }
          }
        }
      }
    } finally {
      trainer.dispose();
    }

    return [this, epoch_history, benchmark_history];
  }
}

export abstract class Benchmarker<ReturnedStatistics> {
  // the primary figure (e.g. accuracy in percent) plus a stats record; stats
  // implementations may carry extra fields (e.g. per-label metrics)
  abstract benchmark(nn: NeuralNetwork): [number, ReturnedStatistics];

  // the optional mask marks which time steps are valid; implementations that
  // operate over time steps (sequence losses) exclude padding from the
  // result
  abstract compute_loss(label: Tensor, pred: Tensor, mask?: Tensor2D): number;
  abstract compute_error(label: Tensor, pred: Tensor, mask?: Tensor2D): Tensor;

  /**
   * Plain, structured-cloneable data the parallel worker needs to rebuild this
   * benchmarker (workers only run compute_loss/compute_error; benchmark data
   * such as the samples stays on the main thread). The factory registered for
   * this benchmarker's type via register_benchmarker receives exactly this
   * object. Defaults to {} for benchmarkers whose compute methods depend on
   * nothing beyond the label and prediction.
   */
  worker_config(): { [key: string]: any } {
    return {};
  }
}

export type Description = { rows: number; columns: number; channels?: number };

export abstract class Layer<JSONFormat = any> {
  abstract readonly type: string;

  // constructor parameters needed to rebuild the layer from a weights file
  abstract get_params(): { [key: string]: any };

  // how many trainable parameters (weights and biases) this layer has;
  // layers without parameters (pooling, flatten) return 0
  abstract get_number_parameters(): number;

  /**
   * Per-parameter weight decay rates, in the same order as param_matrices, or
   * null to let the optimizer apply its default weight decay to every
   * parameter. Layers with parameters that should not be decayed (e.g.
   * normalization affine parameters, positional embeddings) override this and
   * return 0 for those parameters.
   */
  weight_decay_rates(): number[] | null {
    return null;
  }

  abstract forward(input: Tensor, is_training: boolean, mask?: Tensor2D): LayerPropogationOutput;
  abstract get_updates(
    tensor: Tensor,
    activations: LayerPropogationOutput,
    mask?: Tensor2D,
  ): { new_error: Tensor; patch: Patch };
  abstract update(patch: Patch): void;

  // visitor hook: apply the given optimizer's update rule to this layer's
  // parameters. Each layer knows how to pair its own matrices with the
  // matching patch, so the optimizer stays layer-agnostic.
  abstract accept(optimizer: Optimizer, patch: Patch): void;

  // In-place variant of accept: apply the optimizer's update directly into
  // this layer's weight matrices (whose data buffer may be shared memory)
  // instead of reassigning new matrices.
  accept_inplace(optimizer: Optimizer, patch: Patch): void {
    throw new Error(`${this.type} does not support parallel training (no accept_inplace)`);
  }

  // Build a Patch from gradient matrices (one per parameter, in
  // param_matrices order). The parallel main thread uses this to reconstruct
  // a batch's averaged gradients from the shared gradient buffer.
  make_patch(_gradients: Matrix[]): Patch {
    throw new Error(`${this.type} does not support parallel training (no make_patch)`);
  }

  abstract to_json(): JSONFormat;
  abstract describe(c: Description): { next: Description; str: string };

  /**
   * The layer's trainable parameter matrices in a deterministic order. Layers
   * with no parameters (pooling, flatten) return an empty list. Used by
   * parallel training to lay out every parameter in a single shared buffer.
   * A layer that has parameters but does not implement this throws, so an
   * unsupported architecture fails loudly instead of silently training with
   * unshared weights.
   */
  param_matrices(): Matrix[] {
    throw new Error(`${this.type} does not support parallel training (no param_matrices)`);
  }

  /**
   * Replace the layer's parameter matrices in place with the given ones (same
   * order and count as param_matrices). Parallel workers use this to point
   * their local copy of the layer at the shared buffer.
   */
  set_param_matrices(_ms: Matrix[]): void {
    throw new Error(`${this.type} does not support parallel training (no set_param_matrices)`);
  }

  /**
   * Accumulate this sample's gradient patch into the running accumulators
   * (one Matrix per parameter, in param_matrices order, zero-initialized by
   * the caller). Parallel workers use this to sum gradients over their shard
   * of a batch without allocating a fresh gradient matrix per sample.
   */
  accumulate_gradients(_patch: Patch, _accum: Matrix[]): void {
    throw new Error(`${this.type} does not support parallel training (no accumulate_gradients)`);
  }
}

export abstract class LayerPropogationOutput {
  abstract get_output(): Tensor;
}

export abstract class Patch {
  abstract add(p: Patch): Patch;
  // In-place variant of add: accumulate `p` into `this` without allocating.
  abstract add_into(p: Patch): void;
  abstract scale(c: number): Patch;
}

export class NoopPatch extends Patch {
  add() {
    return this;
  }

  add_into() {}

  scale() {
    return this;
  }
}
