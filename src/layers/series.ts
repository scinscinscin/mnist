import { Matrix } from "../matrix";
import {
  Description,
  Layer,
  LayerPropogationOutput,
  Patch,
  SerializedLayer,
  Tensor,
  Tensor2D,
  layer_from_serialized,
  register_layer,
} from "../network";
import type { Optimizer } from "../loss/adamw";

/**
 * Groups an ordered list of layers into a single layer, so the whole group can
 * be added to a network (or nested inside another composite layer) as one unit.
 *
 * Data flows through the internal layers in order: the group's input is exactly
 * what the first layer accepts, and its output is exactly what the last layer
 * produces. Backpropagation runs in reverse, threading the error from the last
 * layer back to the first.
 *
 * The series layer owns no parameters of its own: every parameter-related
 * method delegates to the internal layers, flattening their parameter matrices
 * into one contiguous block (internal layer 0 first). This makes it a drop-in
 * single layer for serial training, optimizer steps, and data-parallel training.
 */
export class SeriesLayer extends Layer<SeriesLayerSerialized> {
  readonly type = "SeriesLayer";

  // lazily computed number of parameter matrices each internal layer
  // contributes, in order; the count is a structural property that never
  // changes, so it is safe to cache
  private paramCounts: number[] | null = null;

  constructor(public readonly layers: Layer[]) {
    super();
    if (layers.length === 0) throw new Error("SeriesLayer requires at least one layer");
  }

  forward(input: Tensor, is_training: boolean, mask?: Tensor2D): SeriesLayerOutput {
    let current = input;
    const outputs = [] as LayerPropogationOutput[];
    for (const layer of this.layers) {
      const output = layer.forward(current, is_training, mask);
      outputs.push(output);
      current = output.get_output();
    }
    return new SeriesLayerOutput(current, outputs);
  }

  get_updates(error: Tensor, propogation_output: LayerPropogationOutput, mask?: Tensor2D) {
    if (propogation_output instanceof SeriesLayerOutput == false)
      throw new Error("Incorrect classes passed to get_updates");

    const { outputs } = propogation_output;
    // patches[i] holds the patch for internal layer i (forward order); walk the
    // layers from last to first so the error threads back through the chain
    const patches = new Array(this.layers.length) as Patch[];
    let current_error = error;
    for (let i = this.layers.length - 1; i >= 0; i--) {
      const { new_error, patch } = this.layers[i].get_updates(current_error, outputs[i], mask);
      patches[i] = patch;
      current_error = new_error;
    }

    return { new_error: current_error, patch: new SeriesLayerPatch(patches) };
  }

  // the series layer owns no parameters; everything below delegates to the
  // internal layers
  update(changes: Patch) {
    const sub = this.sub_patches(changes);
    for (let i = 0; i < this.layers.length; i++) this.layers[i].update(sub[i]);
  }

  accept(optimizer: Optimizer, changes: Patch) {
    const sub = this.sub_patches(changes);
    for (let i = 0; i < this.layers.length; i++) this.layers[i].accept(optimizer, sub[i]);
  }

  accept_inplace(optimizer: Optimizer, changes: Patch) {
    const sub = this.sub_patches(changes);
    for (let i = 0; i < this.layers.length; i++) this.layers[i].accept_inplace(optimizer, sub[i]);
  }

  // gradients arrive as one flat list in param_matrices order; rebuild each
  // internal layer's patch from its own slice
  make_patch(gradients: Matrix[]): Patch {
    const sub = this.split_matrices(gradients);
    const patches = sub.map((grads, i) => this.layers[i].make_patch(grads));
    return new SeriesLayerPatch(patches);
  }

  // one contiguous block: internal layer 0's matrices first, then layer 1, ...
  param_matrices(): Matrix[] {
    const all: Matrix[] = [];
    for (const layer of this.layers) all.push(...layer.param_matrices());
    return all;
  }

  set_param_matrices(ms: Matrix[]) {
    const sub = this.split_matrices(ms);
    for (let i = 0; i < this.layers.length; i++) this.layers[i].set_param_matrices(sub[i]);
  }

  accumulate_gradients(patch: Patch, accum: Matrix[]) {
    const sub_patches = this.sub_patches(patch);
    const sub_accum = this.split_matrices(accum);
    for (let i = 0; i < this.layers.length; i++) this.layers[i].accumulate_gradients(sub_patches[i], sub_accum[i]);
  }

  get_params() {
    return {};
  }

  get_number_parameters() {
    return this.layers.reduce((sum, layer) => sum + layer.get_number_parameters(), 0);
  }

  to_json(): SeriesLayerSerialized {
    return {
      layers: this.layers.map(
        (layer): SerializedLayer => ({ type: layer.type, params: layer.get_params(), ...layer.to_json() }),
      ),
    };
  }

  describe(c: Description) {
    // Thread the description through the internal layers in order; the group's
    // output is whatever the last layer produces and its input is `c`.
    let current = c;
    const strs: string[] = [];
    for (const layer of this.layers) {
      const { next, str } = layer.describe(current);
      strs.push(str);
      current = next;
    }
    return { next: current, str: `SeriesLayer [${strs.join(", ")}]` };
  }

  // The number of parameter matrices each internal layer contributes, in order.
  // Calling a layer's param_matrices is how a layer that lacks parallel support
  // fails loudly, so this is only invoked from the parallel methods.
  private per_layer_param_counts(): number[] {
    if (this.paramCounts == null) this.paramCounts = this.layers.map((layer) => layer.param_matrices().length);
    return this.paramCounts;
  }

  // Split a flat matrix list into one group per internal layer (forward order).
  private split_matrices(ms: Matrix[]): Matrix[][] {
    const groups: Matrix[][] = [];
    let idx = 0;
    for (const count of this.per_layer_param_counts()) {
      groups.push(ms.slice(idx, idx + count));
      idx += count;
    }
    return groups;
  }

  private sub_patches(changes: Patch): Patch[] {
    if (changes instanceof SeriesLayerPatch == false) throw new Error("Incorrect class passed to SeriesLayer");
    return changes.patches;
  }
}

export class SeriesLayerOutput extends LayerPropogationOutput {
  constructor(
    public readonly output: Tensor, // the last internal layer's output
    public readonly outputs: LayerPropogationOutput[], // one per internal layer, in order
  ) {
    super();
  }

  get_output(): Tensor {
    return this.output;
  }
}

export class SeriesLayerPatch extends Patch {
  constructor(public readonly patches: Patch[]) {
    super();
  }

  add(p: Patch): Patch {
    if (p instanceof SeriesLayerPatch == false) throw new Error("Not SeriesLayerPatch");
    if (p.patches.length !== this.patches.length) throw new Error("SeriesLayerPatch length mismatch");
    return new SeriesLayerPatch(this.patches.map((e, i) => e.add(p.patches[i])));
  }

  add_into(p: Patch) {
    if (p instanceof SeriesLayerPatch == false) throw new Error("Not SeriesLayerPatch");
    if (p.patches.length !== this.patches.length) throw new Error("SeriesLayerPatch length mismatch");
    for (let i = 0; i < this.patches.length; i++) this.patches[i].add_into(p.patches[i]);
  }

  scale(c: number) {
    return new SeriesLayerPatch(this.patches.map((e) => e.scale(c)));
  }
}

export interface SeriesLayerSerialized {
  layers: SerializedLayer[];
}

register_layer("SeriesLayer", (data, seed) => {
  const layers = (data.layers as SerializedLayer[]).map((l) => layer_from_serialized(l, seed));
  return new SeriesLayer(layers);
});
