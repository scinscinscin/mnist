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

export class NeuralNetwork {
  constructor(private readonly loss_fn: Benchmarker) {}

  layers: Layer[] = [];
  private background_writes = new Map<string, Promise<void>>();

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

  save(file: string) {
    const c = this.layers.map((c) => c.to_json());
    const o = { weights: c };
    fs.writeFileSync(file, JSON.stringify(o));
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
          this.save(best_weights);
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
