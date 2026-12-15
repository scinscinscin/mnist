import path from "node:path";
import { Worker } from "node:worker_threads";
import { Matrix } from "./matrix";
import { NeuralNetwork, Sample, Tensor, Tensor2D, Tensor3D, TrainingConfig } from "./network";
import type { Optimizer } from "./loss/adamw";
import { tqdm } from "./utils/tqdm";
import { create_seed, fisher_yates, mulberry32, mulberry32_int, Seed } from "./utils/rng";

// Describes how to rebuild a Tensor from a flat Float32 region. For "2d" the
// region is a single rows x cols matrix; for "3d" the region holds T matrices
// each rows x cols, where T varies per sample (POS sentences have different
// lengths). For a 2d mask only rows is constant across the dataset: the
// column count is derived from the region length, so variable-length masks
// (one row per sample) are supported.
export type TensorRegion = {
  kind: "2d" | "3d";
  rows: number;
  cols: number;
};

type LayoutRegion = { offset: number; rows: number; cols: number };

type WorkerHandle = {
  worker: Worker;
  ready: Promise<void>;
  patchFloatOffset: number;
  // resolves the reply to the most recently dispatched batch
  next: ((msg: any) => void) | null;
};

function flatten_tensor(t: Tensor): Float32Array {
  if (t instanceof Tensor2D) return Float32Array.from(t.matrix.data);
  if (t instanceof Tensor3D) {
    let total = 0;
    for (const m of t.matrix) total += m.data.length;
    const out = new Float32Array(total);
    let off = 0;
    for (const m of t.matrix) {
      out.set(m.data, off);
      off += m.data.length;
    }
    return out;
  }
  throw new Error(`Unsupported tensor kind for parallel training`);
}

// The step/matrix shape is constant across a dataset (embedding size and tag
// count don't change); only the number of steps (3d) varies per sample.
function tensor_region(t: Tensor): TensorRegion {
  if (t instanceof Tensor2D) {
    const m = t.matrix;
    return { kind: "2d", rows: m.rows, cols: m.cols };
  }
  if (t instanceof Tensor3D) {
    const m0 = t.matrix[0];
    return { kind: "3d", rows: m0.rows, cols: m0.cols };
  }
  throw new Error(`Unsupported tensor kind for parallel training`);
}

function tensor_flat_size(t: Tensor): number {
  if (t instanceof Tensor2D) return t.matrix.data.length;
  if (t instanceof Tensor3D) {
    let total = 0;
    for (const m of t.matrix) total += m.data.length;
    return total;
  }
  throw new Error(`Unsupported tensor kind for parallel training`);
}

/**
 * Data-parallel trainer. Splits each mini-batch across worker threads that
 * read the shared weights and write per-worker gradient regions in shared
 * memory. The main thread combines the gradients in a fixed (worker-index)
 * order and applies the optimizer, so a given worker count always yields the
 * same weights. The serial path (run_epoch) is left untouched as a reference.
 */
export class ParallelTrainer {
  private nn: NeuralNetwork;
  private numWorkers: number;
  private samples: Sample[];
  private layout: LayoutRegion[];
  private layerParamCounts: number[];
  private totalWeights: number;
  private weightsSAB: SharedArrayBuffer;
  private weightsF64: Float64Array;
  private datasetSAB: SharedArrayBuffer;
  private inputRegion: TensorRegion;
  private labelRegion: TensorRegion;
  // The optional per-sample mask (e.g. a padding mask for POS sentences);
  // null when no sample carries one.
  private maskRegion: TensorRegion | null;
  // Cumulative flat (Float32) offsets; sample i's data is in
  // [offsets[i], offsets[i+1]). Length is samples.length + 1.
  private inputOffsets: number[];
  private labelOffsets: number[];
  // Cumulative flat (Float32) offsets for the optional per-sample masks;
  // sample i's mask is in [offsets[i], offsets[i+1]) (zero-length when the
  // sample has no mask). Null when no sample carries a mask. Length is
  // samples.length + 1.
  private maskOffsets: number[] | null;
  private workers: WorkerHandle[] = [];
  private mainParamViews: Matrix[] = [];
  private readonly seed: Seed;

  private constructor(
    nn: NeuralNetwork,
    numWorkers: number,
    samples: Sample[],
    layout: LayoutRegion[],
    layerParamCounts: number[],
    totalWeights: number,
    weightsSAB: SharedArrayBuffer,
    weightsF64: Float64Array,
    datasetSAB: SharedArrayBuffer,
    inputRegion: TensorRegion,
    labelRegion: TensorRegion,
    maskRegion: TensorRegion | null,
    inputOffsets: number[],
    labelOffsets: number[],
    maskOffsets: number[] | null,
    seed: Seed,
  ) {
    this.nn = nn;
    this.numWorkers = numWorkers;
    this.samples = samples;
    this.layout = layout;
    this.layerParamCounts = layerParamCounts;
    this.totalWeights = totalWeights;
    this.weightsSAB = weightsSAB;
    this.weightsF64 = weightsF64;
    this.datasetSAB = datasetSAB;
    this.inputRegion = inputRegion;
    this.labelRegion = labelRegion;
    this.maskRegion = maskRegion;
    this.inputOffsets = inputOffsets;
    this.labelOffsets = labelOffsets;
    this.maskOffsets = maskOffsets;
    this.seed = seed;
  }

  /**
   * Set up shared buffers, point the network's parameters at the shared weight
   * region, and spawn the workers. Must be awaited before runEpoch.
   */
  static async create(
    nn: NeuralNetwork,
    numWorkers: number,
    samples: Sample[],
    seed: Seed,
    benchmarker_module?: string,
  ): Promise<ParallelTrainer> {
    if (numWorkers < 1) throw new Error(`parallel must be >= 1, got ${numWorkers}`);

    // Lay out every parameter matrix in a deterministic (layer) order.
    const layout: LayoutRegion[] = [];
    const layerParamCounts: number[] = [];
    let offset = 0;
    for (const layer of nn.layers) {
      const mats = layer.param_matrices();
      layerParamCounts.push(mats.length);
      for (const m of mats) {
        layout.push({ offset, rows: m.rows, cols: m.cols });
        offset += m.data.length;
      }
    }
    const totalWeights = offset;
    if (totalWeights === 0) throw new Error("network has no trainable parameters to parallelize");

    // Weights region + one gradient region per worker, all in one SAB.
    const weightsSAB = new SharedArrayBuffer((1 + numWorkers) * totalWeights * 8);
    const weightsF64 = new Float64Array(weightsSAB, 0, totalWeights);
    let idx = 0;
    for (const layer of nn.layers) {
      for (const m of layer.param_matrices()) {
        weightsF64.set(m.data, layout[idx].offset);
        idx++;
      }
    }

    // Flatten the dataset once (Float32) so workers read it zero-copy.
    // Samples can be variable length (POS sentences), so record a per-sample
    // offset into the flat buffer instead of assuming a fixed size.
    const inputRegion = tensor_region(samples[0].input);
    const labelRegion = tensor_region(samples[0].label);
    // The optional per-sample mask (e.g. a padding mask for POS sentences) is
    // flattened after the labels; it is null when no sample carries a mask.
    // For 2d masks only the row count is constant across the dataset: the
    // column count may vary per sample, so workers derive it from the region
    // length.
    const masked_sample = samples.find((s) => s.mask != null);
    const maskRegion = masked_sample != null && masked_sample.mask != null ? tensor_region(masked_sample.mask) : null;
    // Both offset arrays are ABSOLUTE positions into the flat buffer (which
    // holds all inputs, then all labels, then all masks). Input sample i is in
    // [inputOffsets[i], inputOffsets[i+1]); label sample i in
    // [labelOffsets[i], labelOffsets[i+1]); mask sample i in
    // [maskOffsets[i], maskOffsets[i+1]), a zero-length region when the sample
    // has no mask. Workers index them directly.
    const inputOffsets: number[] = [0];
    for (const s of samples) inputOffsets.push(inputOffsets[inputOffsets.length - 1] + tensor_flat_size(s.input));
    const inputTotal = inputOffsets[inputOffsets.length - 1];
    const labelOffsets: number[] = [inputTotal];
    for (const s of samples) labelOffsets.push(labelOffsets[labelOffsets.length - 1] + tensor_flat_size(s.label));
    let maskOffsets: number[] | null = null;
    if (maskRegion != null) {
      maskOffsets = [labelOffsets[labelOffsets.length - 1]];
      for (const s of samples)
        maskOffsets.push(maskOffsets[maskOffsets.length - 1] + (s.mask != null ? tensor_flat_size(s.mask) : 0));
    }
    const datasetEnd =
      maskOffsets != null ? maskOffsets[maskOffsets.length - 1] : labelOffsets[labelOffsets.length - 1];
    const datasetSAB = new SharedArrayBuffer(datasetEnd * 4);
    const datasetF32 = new Float32Array(datasetSAB);
    for (let i = 0; i < samples.length; i++) {
      const s = samples[i];
      datasetF32.set(flatten_tensor(s.input), inputOffsets[i]);
      datasetF32.set(flatten_tensor(s.label), labelOffsets[i]);
      if (maskOffsets != null && s.mask != null) datasetF32.set(flatten_tensor(s.mask), maskOffsets[i]);
    }

    // Point the main thread's parameter matrices at the shared weight region
    // so the (in-place) optimizer writes straight into the buffer the workers
    // read from.
    const mainParamViews: Matrix[] = [];
    idx = 0;
    for (const layer of nn.layers) {
      const mats = layer.param_matrices();
      const views: Matrix[] = [];
      for (const m of mats) {
        const reg = layout[idx++];
        const view = Matrix.from_buffer(
          reg.rows,
          reg.cols,
          weightsF64.subarray(reg.offset, reg.offset + reg.rows * reg.cols),
        );
        views.push(view);
        mainParamViews.push(view);
      }
      layer.set_param_matrices(views);
    }

    // The Seed object is stateful: every get() advances it, and runEpoch's
    // per-epoch shuffle consumes one value per epoch. Deriving the workers'
    // initial seeds must not shift that stream, or the parallel path would
    // shuffle differently from the serial reference: take the current value
    // once, rebase the trainer's shuffle stream onto it, and derive each
    // worker's seed from an independent copy of it.
    const seed_value = seed.get();
    const shuffle_seed = create_seed(seed_value);

    const trainer = new ParallelTrainer(
      nn,
      numWorkers,
      samples,
      layout,
      layerParamCounts,
      totalWeights,
      weightsSAB,
      weightsF64,
      datasetSAB,
      inputRegion,
      labelRegion,
      maskRegion,
      inputOffsets,
      labelOffsets,
      maskOffsets,
      shuffle_seed,
    );
    trainer.mainParamViews = mainParamViews;

    // Spawn the workers.
    const serialized_layers = nn.layers.map((l) => ({ type: l.type, params: l.get_params(), ...l.to_json() }));
    const loss_fn = (nn as any).loss_fn;
    const lossType = loss_fn?.constructor?.name ?? "";
    // The benchmarker's plain worker config (see Benchmarker.worker_config):
    // everything the worker-side copy needs to reproduce the main thread's
    // loss and error. Benchmark samples stay on this thread.
    const worker_config = typeof loss_fn?.worker_config === "function" ? loss_fn.worker_config() : {};
    // A custom benchmarker's factory is registered as an import side effect of
    // the user's module, which the worker has never loaded (worker threads do
    // not inherit the main thread's module registry). Resolve the path here so
    // the worker can require it directly; built-in benchmarkers need no module.
    const benchmarkerModule =
      benchmarker_module != null
        ? path.isAbsolute(benchmarker_module)
          ? benchmarker_module
          : path.resolve(process.cwd(), benchmarker_module)
        : null;

    // Running from TS source (dev, via tsx) or from the compiled dist (the
    // published package)? Spawn the matching worker file: worker.ts needs the
    // tsx CJS hook re-registered (worker threads do not inherit the parent's
    // loader), while the compiled worker.js runs under plain Node. tsx is only
    // a devDependency, so the dist path must never reference it.
    const from_source = __filename.endsWith(".ts");
    // A TypeScript benchmarker module can only be required by the worker through
    // the tsx hook, so register it there too (worker threads don't inherit the
    // parent's loader). tsx is guaranteed present in any project running a .ts
    // benchmarker under tsx; the plain-.js dist path still never references it.
    const needs_tsx_loader = from_source || (benchmarkerModule != null && benchmarkerModule.endsWith(".ts"));

    for (let w = 0; w < numWorkers; w++) {
      const worker = new Worker(path.join(__dirname, from_source ? "worker.ts" : "worker.js"), {
        execArgv: needs_tsx_loader ? ["--require", "tsx/cjs"] : [],
        workerData: {
          type: "init",
          layers: serialized_layers,
          layerParamCounts,
          layout,
          totalWeights,
          patchBaseFloat: (1 + w) * totalWeights,
          weightsSAB,
          datasetSAB,
          inputRegion,
          labelRegion,
          maskRegion,
          inputOffsets,
          labelOffsets,
          maskOffsets,
          lossType,
          workerConfig: worker_config,
          benchmarkerModule,
          initial_seed: mulberry32_int(create_seed(seed_value + w))(),
        },
      });
      let resolveReady: () => void = () => {};
      const ready = new Promise<void>((res) => (resolveReady = res));
      const handle: WorkerHandle = { worker, ready, patchFloatOffset: (1 + w) * totalWeights, next: null };
      worker.on("message", (msg: any) => {
        if (msg.type === "ready") {
          resolveReady();
        } else if (msg.type === "batchDone") {
          handle.next?.(msg);
          handle.next = null;
        } else {
          throw new Error(`main: unexpected worker message ${msg.type}`);
        }
      });
      worker.on("error", (e) => {
        console.error(`worker ${w} error:`, e);
        resolveReady(); // unblock setup; the batch dispatch will surface the failure
      });
      trainer.workers.push(handle);
    }

    await Promise.all(trainer.workers.map((h) => h.ready));
    return trainer;
  }

  // Split [start, start + len) into numWorkers contiguous blocks; worker w gets
  // block w. Deterministic for a given (start, len, numWorkers).
  private shard_indices(start: number, len: number, shuffled_mapping: number[]): number[][] {
    const shards: number[][] = [];
    const base = Math.floor(len / this.numWorkers);
    let extra = len % this.numWorkers;
    let pos = start;

    for (let worker_idx = 0; worker_idx < this.numWorkers; worker_idx++) {
      const size = base + (extra > 0 ? 1 : 0);
      if (extra > 0) extra--;
      const shard: number[] = [];
      for (let i = 0; i < size; i++) shard.push(shuffled_mapping[pos + i]);
      shards.push(shard);
      pos += size;
    }

    return shards;
  }

  private dispatch(shards: number[][]): Promise<number[]> {
    return new Promise((resolve, reject) => {
      const losses = new Array<number>(this.numWorkers).fill(0);
      let remaining = this.numWorkers;
      let failed = false;
      for (let w = 0; w < this.numWorkers; w++) {
        const h = this.workers[w];
        h.next = (msg: any) => {
          losses[w] = msg.loss;
          if (--remaining === 0) resolve(losses);
        };
        try {
          h.worker.postMessage({ type: "batch", indices: shards[w] });
        } catch (e) {
          if (!failed) {
            failed = true;
            reject(e);
          }
        }
      }
    });
  }

  /** Run one epoch data-parallel. Returns [loss, time] like run_epoch. */
  async runEpoch(epoch_index: number, config: TrainingConfig<any>): Promise<readonly [number, number]> {
    const batch_size = config.batch_size ?? 32;
    const lr = config.learning_rate;
    if (lr == null || typeof lr === "number") {
      // Parallel training applies the optimizer on the main thread, which
      // requires an Optimizer instance (e.g. AdamW). A bare learning rate is
      // not supported here.
      if (typeof lr === "number") {
        throw new Error("parallel training requires an Optimizer (e.g. AdamW), not a plain learning rate");
      }
    }
    const optimizer = lr as Optimizer;

    const total_batches = Math.ceil(this.samples.length / batch_size);
    const progress = tqdm(epoch_index);
    let total_loss = 0;
    let count = 0;

    const mapping = [];
    for (let i = 0; i < this.samples.length; i++) mapping.push(i);
    const shuffled_mapping = fisher_yates(mapping, mulberry32(this.seed));

    for (let b = 0, batch_index = 0; b < this.samples.length; b += batch_size, batch_index++) {
      const len = Math.min(batch_size, this.samples.length - b);
      const shards = this.shard_indices(b, len, shuffled_mapping);
      const shard_losses = await this.dispatch(shards);
      const batch_loss = shard_losses.reduce((a, x) => a + x, 0);

      progress.update(
        { current: batch_index + 1, total: total_batches },
        { current: b + len, total: this.samples.length },
        batch_loss,
      );

      // Combine the per-worker gradient regions in fixed (worker-index) order,
      // then average over the whole batch.
      const combined = new Float64Array(this.totalWeights);
      for (let w = 0; w < this.numWorkers; w++) {
        const region = new Float64Array(this.weightsSAB, this.workers[w].patchFloatOffset * 8, this.totalWeights);
        for (let i = 0; i < this.totalWeights; i++) combined[i] += region[i];
      }
      const scale = 1 / len;
      for (let i = 0; i < this.totalWeights; i++) combined[i] *= scale;

      // Rebuild per-layer patches from the combined buffer and apply the
      // optimizer in place (into the shared weight region).
      const patches: any[] = [];
      let matIdx = 0;
      for (let li = 0; li < this.nn.layers.length; li++) {
        const layer = this.nn.layers[li];
        const cnt = this.layerParamCounts[li];
        const grads: Matrix[] = [];
        for (let m = 0; m < cnt; m++) {
          const reg = this.layout[matIdx + m];
          grads.push(
            Matrix.from_buffer(reg.rows, reg.cols, combined.subarray(reg.offset, reg.offset + reg.rows * reg.cols)),
          );
        }
        patches.push(layer.make_patch(grads));
        matIdx += cnt;
      }
      optimizer.step_inplace(this.nn.layers, patches);

      total_loss += batch_loss;
      count += len;
    }

    const epoch_loss = total_loss / count;
    const time = progress.finish(epoch_loss);
    return [epoch_loss, time] as const;
  }

  dispose() {
    for (const h of this.workers) h.worker.terminate();
    this.workers = [];
  }
}
