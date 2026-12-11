import { Matrix } from "../matrix";
import {
  Description,
  Layer,
  LayerPropogationOutput,
  Patch,
  SerializedLayer,
  Tensor,
  Tensor2D,
  Tensor3D,
  layer_from_serialized,
  register_layer,
} from "../network";
import type { Optimizer } from "../loss/adamw";

/**
 * How the internal layer's output is mixed with the layer's input:
 *
 * - "additive": the internal layer's output is added to the input, channel
 *   per channel and matrix per matrix. The output has the same tensor type
 *   and dimensions as the input.
 * - "dense": the internal layer's output channels are appended after the
 *   input's channels. The output is always a Tensor3D with
 *   input_channels + internal_channels channels.
 */
export type MixingMode = "additive" | "dense";

/**
 * Wraps another layer and mixes its output with the original input, so the
 * input's signal can skip around the internal layer. The residual layer
 * accepts exactly the inputs its internal layer accepts, has no parameters
 * of its own (every parameter-related method delegates to the internal
 * layer), and forwards the internal layer's patch unchanged.
 */
export class ResidualLayer extends Layer<ResidualLayerSerialized> {
  readonly type = "ResidualLayer";

  constructor(
    public readonly internal_layer: Layer,
    public readonly mixing: MixingMode,
  ) {
    super();
    if (mixing !== "additive" && mixing !== "dense")
      throw new Error(`ResidualLayer mixing must be "additive" or "dense", got "${mixing}"`);
  }

  forward(input: Tensor, is_training: boolean, mask?: Tensor2D): ResidualLayerOutput {
    if (input instanceof Tensor2D == false && input instanceof Tensor3D == false)
      throw new Error("Input not suitable for ResidualLayer.");

    const internal_output = this.internal_layer.forward(input, is_training, mask);
    const internal_tensor = internal_output.get_output();

    const output =
      this.mixing === "additive"
        ? this.additive_output(input, internal_tensor)
        : this.dense_output(input, internal_tensor);
    return new ResidualLayerOutput(output, input, internal_tensor, internal_output);
  }

  // output = input + internal, channel per channel and matrix per matrix;
  // the input and the internal output must be the same tensor type
  private additive_output(input: Tensor, internal: Tensor): Tensor {
    if (input instanceof Tensor2D) {
      if (internal instanceof Tensor2D) return new Tensor2D(input.matrix.add(internal.matrix));
      throw new Error(
        "ResidualLayer (additive) input and internal output must be the same tensor type; input is a Tensor2D but the internal output is not",
      );
    }

    if (input instanceof Tensor3D) {
      if (internal instanceof Tensor3D) {
        if (input.matrix.length === internal.matrix.length)
          return new Tensor3D(input.matrix.map((m, i) => m.add(internal.matrix[i])));

        throw new Error(
          `ResidualLayer (additive) input has ${input.matrix.length} channels but the internal output has ${internal.matrix.length} channels`,
        );
      }

      throw new Error(
        "ResidualLayer (additive) input and internal output must be the same tensor type; input is a Tensor3D but the internal output is not",
      );
    }

    throw new Error("ResidualLayer input is not a Tensor2D or Tensor3D");
  }

  // output channels = input channels followed by the internal output channels
  private dense_output(input: Tensor, internal: Tensor): Tensor {
    const input_channels = channels_of(input);
    const internal_channels = channels_of(internal);
    const all = [...input_channels, ...internal_channels];

    const { rows, cols } = all[0];
    if (all.some((m) => m.rows !== rows || m.cols !== cols))
      throw new Error(
        `ResidualLayer (dense) requires the internal output matrices to have the same dimensions as the input matrices (${rows} x ${cols})`,
      );

    return new Tensor3D(all);
  }

  get_updates(error: Tensor, propogation_output: LayerPropogationOutput, mask?: Tensor2D) {
    if (propogation_output instanceof ResidualLayerOutput == false)
      throw new Error("Incorrect classes passed to get_updates");

    const { input, internal_tensor, internal_output } = propogation_output;

    if (this.mixing === "additive") {
      if (error instanceof Tensor2D == false && error instanceof Tensor3D == false)
        throw new Error("ResidualLayer (additive) expects a Tensor2D or Tensor3D error");

      // output = input + f(input), so the error reaches the input directly
      // (the identity path) and through the internal layer; the internal
      // layer receives the same error tensor it produced output for
      const { new_error: internal_error, patch } = this.internal_layer.get_updates(error, internal_output, mask);
      return { new_error: add_tensors(error, internal_error), patch };
    }

    // dense: the error's first input_channels channels are the identity path
    // to the input, the remaining channels backpropagate through the internal
    // layer
    if (error instanceof Tensor3D == false) throw new Error("ResidualLayer (dense) expects a Tensor3D error");

    const input_channel_count = channels_of(input).length;
    const internal_channel_count = channels_of(internal_tensor).length;
    if (error.matrix.length !== input_channel_count + internal_channel_count)
      throw new Error(
        `ResidualLayer (dense) expected ${input_channel_count + internal_channel_count} error channels, got ${error.matrix.length}`,
      );

    const input_error = error.matrix.slice(0, input_channel_count);
    const internal_error = error.matrix.slice(input_channel_count);

    const internal_error_tensor =
      internal_tensor instanceof Tensor2D ? new Tensor2D(internal_error[0]) : new Tensor3D(internal_error);
    const { patch } = this.internal_layer.get_updates(internal_error_tensor, internal_output, mask);

    const new_error = input instanceof Tensor2D ? new Tensor2D(input_error[0]) : new Tensor3D(input_error);
    return { new_error, patch };
  }

  // the residual layer owns no parameters; everything below delegates to the
  // internal layer
  update(changes: Patch) {
    this.internal_layer.update(changes);
  }

  accept(optimizer: Optimizer, changes: Patch) {
    this.internal_layer.accept(optimizer, changes);
  }

  accept_inplace(optimizer: Optimizer, changes: Patch) {
    this.internal_layer.accept_inplace(optimizer, changes);
  }

  make_patch(gradients: Matrix[]) {
    return this.internal_layer.make_patch(gradients);
  }

  param_matrices(): Matrix[] {
    return this.internal_layer.param_matrices();
  }

  set_param_matrices(ms: Matrix[]) {
    this.internal_layer.set_param_matrices(ms);
  }

  accumulate_gradients(patch: Patch, accum: Matrix[]) {
    this.internal_layer.accumulate_gradients(patch, accum);
  }

  get_params() {
    return { mixing: this.mixing };
  }

  get_number_parameters() {
    return this.internal_layer.get_number_parameters();
  }

  to_json(): ResidualLayerSerialized {
    return {
      internal_layer: {
        type: this.internal_layer.type,
        params: this.internal_layer.get_params(),
        ...this.internal_layer.to_json(),
      },
    };
  }

  describe(c: Description) {
    const { next: internal_next, str: internal_str } = this.internal_layer.describe(c);
    const input_channels = c.channels ?? 1;

    if (this.mixing === "additive") {
      const internal_channels = internal_next.channels ?? 1;
      if (internal_next.rows !== c.rows || internal_next.columns !== c.columns || internal_channels !== input_channels)
        throw new Error(
          `ResidualLayer (additive) internal output ${internal_next.rows} x ${internal_next.columns} x ${internal_channels} does not match input ${c.rows} x ${c.columns} x ${input_channels}`,
        );

      const next: Description = { rows: c.rows, columns: c.columns };
      if (c.channels != null) next.channels = c.channels;
      return { str: `ResidualLayer (additive: ${internal_str})`, next };
    }

    const internal_channels = internal_next.channels ?? 1;
    if (internal_next.rows !== c.rows || internal_next.columns !== c.columns)
      throw new Error(
        `ResidualLayer (dense) internal output matrices ${internal_next.rows} x ${internal_next.columns} do not match input matrices ${c.rows} x ${c.columns}`,
      );

    const next: Description = { rows: c.rows, columns: c.columns, channels: input_channels + internal_channels };
    return {
      str: `ResidualLayer (dense: ${input_channels} + ${internal_channels} -> ${input_channels + internal_channels} channels, ${internal_str})`,
      next,
    };
  }
}

export class ResidualLayerOutput extends LayerPropogationOutput {
  constructor(
    public readonly output: Tensor, // the mixed input + internal output
    public readonly input: Tensor, // the original input
    public readonly internal_tensor: Tensor, // the internal layer's output
    public readonly internal_output: LayerPropogationOutput,
  ) {
    super();
  }

  get_output(): Tensor {
    return this.output;
  }
}

export interface ResidualLayerSerialized {
  internal_layer: SerializedLayer;
}

// the channel matrices of a tensor: a Tensor2D is a single channel
function channels_of(t: Tensor): Matrix[] {
  if (t instanceof Tensor2D) return [t.matrix];
  if (t instanceof Tensor3D) return t.matrix;
  throw new Error("Expected a Tensor2D or Tensor3D");
}

// element-wise sum of two tensors of the same type (matrix per matrix,
// channel per channel)
function add_tensors(a: Tensor, b: Tensor): Tensor {
  if (a instanceof Tensor2D && b instanceof Tensor2D) return new Tensor2D(a.matrix.add(b.matrix));
  if (a instanceof Tensor3D && b instanceof Tensor3D) {
    if (a.matrix.length !== b.matrix.length)
      throw new Error(`Cannot add tensors with ${a.matrix.length} and ${b.matrix.length} channels`);
    return new Tensor3D(a.matrix.map((m, i) => m.add(b.matrix[i])));
  }
  throw new Error("Cannot add tensors of different types");
}

register_layer("ResidualLayer", (data, seed) => {
  const mixing = data.params.mixing as MixingMode;
  const internal_layer = layer_from_serialized(data.internal_layer as SerializedLayer, seed);
  return new ResidualLayer(internal_layer, mixing);
});
