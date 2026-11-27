import { Matrix } from "./matrix";
import fs from "node:fs";
import type { Optimizer } from "./loss/adamw";
import { tqdm } from "./utils/tqdm";

export type Sample = { input: Tensor; label: Tensor };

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

export type TrainingConfig = {
  max_epochs?: number;
  batch_size?: number;
  learning_rate?: number | Optimizer;
  benchmark_every?: number;
  best_weights?: string;
};

export type SerializedLayer = {
  type: string;
  params: { [key: string]: any };
  [key: string]: any;
};

type LayerFactory = (data: any) => Layer;
const layer_factories = new Map<string, LayerFactory>();
export function register_layer(type: string, factory: LayerFactory) {
  layer_factories.set(type, factory);
}

export class NeuralNetwork {
  constructor(private readonly loss_fn: Benchmarker) {}

  layers: Layer[] = [];

  add_layer(layer: Layer) {
    this.layers.push(layer);
    return this;
  }

  forward(input: Tensor) {
    let i = input;
    let intermediates = [] as LayerPropogationOutput[];

    for (const layer of this.layers) {
      const x = layer.forward(i);
      i = x.get_output();
      intermediates.push(x);
    }

    return { final: i, intermediates };
  }

  get_updates(label: Tensor, a: ReturnType<NeuralNetwork["forward"]>) {
    let error: Tensor = this.loss_fn.compute_error(label, a.final);
    const layer_updates: Patch[] = [];

    for (let layer_idx = this.layers.length - 1; layer_idx >= 0; layer_idx--) {
      const layer = this.layers[layer_idx];
      const propogation_output = a.intermediates[layer_idx];
      const { patch, new_error } = layer.get_updates(error, propogation_output);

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
  static load(file: string, loss_fn: Benchmarker): NeuralNetwork {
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
        "./layers/sequential",
        "./layers/lstm",
        "./layers/gru",
        "./layers/bilstm",
        "./layers/attention/self_attention",
      ]) {
        require(m);
      }
    }

    const raw = JSON.parse(fs.readFileSync(file, "utf8"));
    const layers = raw?.layers;
    if (layers == null || Array.isArray(layers) == false) throw new Error(`${file} is not a valid weights file`);

    const nn = new NeuralNetwork(loss_fn);
    for (const data of layers as SerializedLayer[]) {
      const factory = layer_factories.get(data.type);
      if (factory == null) throw new Error(`No layer factory registered for type "${data.type}"; import its module`);
      nn.layers.push(factory(data));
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

  private run_epoch(samples: Sample[], epoch_index: number, config?: TrainingConfig) {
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

        progress.update(
          { current: batch_index + 1, total: total_batches },
          { current: sample_index + 1, total: chunk.length },
          batch_loss,
        );

        const pred = this.forward(sample.input);
        batch_loss += this.loss_fn.compute_loss(sample.label, pred.final);

        const sample_update = this.get_updates(sample.label, pred);
        if (cumulative_patches == null) cumulative_patches = sample_update;
        else cumulative_patches = cumulative_patches.map((patch, k) => patch.add(sample_update[k]));
      }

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

    const ret = total_loss / count;
    progress.finish(ret);
    return ret;
  }

  trained_best_weights: { file: string; acc: number } | null = null;
  train(samples: Sample[], config?: TrainingConfig) {
    const max_epochs = config?.max_epochs ?? 100;
    const benchmark_every = config?.benchmark_every ?? 10;
    const best_weights = config?.best_weights;
    let last_overall_pct = null as number | null;
    let best_pct = -1;

    for (let i = 0; i <= max_epochs; i++) {
      const t = this.run_epoch(samples, i, config);

      if (i % benchmark_every == 0) {
        const figures = this.loss_fn.benchmark(this);
        if (last_overall_pct == null || last_overall_pct <= figures) last_overall_pct = figures;
        // else break;

        if (best_weights != null && figures > best_pct) {
          best_pct = figures;
          this.write(best_weights);
          this.trained_best_weights = { file: best_weights, acc: figures };
          console.log(`Best weights (accuracy ${figures.toFixed(1)}% at epoch ${i}) saved to ${best_weights}`);
        }
      }
    }

    return this;
  }
}

export abstract class Benchmarker {
  abstract benchmark(nn: NeuralNetwork): number;
  abstract compute_loss(label: Tensor, pred: Tensor): number;
  abstract compute_error(label: Tensor, pred: Tensor): Tensor;
}

export type Description = { rows: number; columns: number; channels?: number };

export abstract class Layer<JSONFormat = any> {
  abstract readonly type: string;

  // constructor parameters needed to rebuild the layer from a weights file
  abstract get_params(): { [key: string]: any };

  abstract forward(input: Tensor): LayerPropogationOutput;
  abstract get_updates(tensor: Tensor, activations: LayerPropogationOutput): { new_error: Tensor; patch: Patch };
  abstract update(patch: Patch): void;

  // visitor hook: apply the given optimizer's update rule to this layer's
  // parameters. Each layer knows how to pair its own matrices with the
  // matching patch, so the optimizer stays layer-agnostic.
  abstract accept(optimizer: Optimizer, patch: Patch): void;

  abstract to_json(): JSONFormat;
  abstract describe(c: Description): { next: Description; str: string };
}

export abstract class LayerPropogationOutput {
  abstract get_output(): Tensor;
}

export abstract class Patch {
  abstract add(p: Patch): Patch;
  abstract scale(c: number): Patch;
}

export class NoopPatch extends Patch {
  add() {
    return this;
  }

  scale() {
    return this;
  }
}
