import { Matrix } from "../matrix";
import {
  Description,
  Layer,
  LayerPropogationOutput,
  NoopPatch,
  Patch,
  Tensor,
  Tensor2D,
  Tensor3D,
  register_layer,
} from "../network";
import type { Optimizer } from "../loss/adamw";
import { Seed, create_seed, mulberry32 } from "../utils/rng";

/**
 * Inverted dropout over a Tensor3D sequence (or a Tensor2D matrix): each
 * element is kept with probability keep_prob = 1 - rate and the kept elements
 * are rescaled by 1 / keep_prob, so the expectation of the dropped output
 * equals the input. The per-element mask is stored with the forward
 * activations and reused in get_updates, so the error flows through exactly
 * the same mask.
 *
 * The layer owns no parameters: the patch is always a NoopPatch and
 * param_matrices is empty. Backpropagation follows the codebase convention:
 * the incoming error is -dL/doutput and new_error = error * mask / keep_prob
 * is -dL/dinput.
 *
 * Padded time steps are dropped like any other element; their gradients are
 * zeroed upstream (the loss and the sequence layers mask them), so this has
 * no effect on training.
 */
export class DropoutLayer extends Layer<DropoutLayerSerialized> {
  readonly type = "DropoutLayer";
  // dedicated RNG stream derived from the (advanced) seed; null when rate is 0
  private dropout_rng: (() => number) | null = null;

  constructor(
    public readonly rate: number,
    seed: Seed,
  ) {
    super();
    if (rate < 0 || rate > 1) throw new Error(`DropoutLayer rate must be between 0 and 1, got ${rate}`);
    if (rate > 0) this.dropout_rng = mulberry32(seed);
  }

  forward(input: Tensor, is_training: boolean, mask?: Tensor2D): DropoutLayerOutput {
    let is_2d = false;
    let input_channels: Matrix[];
    if (input instanceof Tensor2D) {
      is_2d = true;
      input_channels = [input.matrix];
    } else if (input instanceof Tensor3D) input_channels = input.matrix;
    else throw new Error("Input not suitable for DropoutLayer");

    if (this.rate === 0 || is_training == false) {
      // identity: no mask needed, the error propagates unchanged
      return new DropoutLayerOutput(is_2d ? new Tensor2D(input_channels[0]) : new Tensor3D(input_channels), [], is_2d);
    }

    const keep_prob = 1 - this.rate;
    const rng = this.dropout_rng!;
    const output_channels = [] as Matrix[];
    const mask_channels = [] as Matrix[];

    for (const channel of input_channels) {
      const output = Matrix.init(channel.rows, channel.cols);
      const mask = Matrix.init(channel.rows, channel.cols);
      const o = output.data;
      const m = mask.data;
      const x = channel.data;
      for (let i = 0; i < x.length; i++) {
        if (rng() < keep_prob) {
          m[i] = 1;
          o[i] = x[i] / keep_prob;
        }
      }
      output_channels.push(output);
      mask_channels.push(mask);
    }

    return new DropoutLayerOutput(
      is_2d ? new Tensor2D(output_channels[0]) : new Tensor3D(output_channels),
      mask_channels,
      is_2d,
    );
  }

  get_updates(error: Tensor, propogation_output: LayerPropogationOutput, mask?: Tensor2D) {
    if (propogation_output instanceof DropoutLayerOutput == false)
      throw new Error("Incorrect classes passed to get_updates");

    const { masks, is_2d } = propogation_output;

    // rate 0 forwarded the input unchanged and stored no masks
    if (masks.length === 0) {
      if (error instanceof Tensor2D != is_2d) throw new Error("Expected a matching error tensor type");
      return { new_error: error, patch: new NoopPatch() };
    }

    let error_channels: Matrix[];
    if (is_2d) {
      if (error instanceof Tensor2D == false) throw new Error("Expected a Tensor2D error for a Tensor2D input");
      error_channels = [error.matrix];
    } else {
      if (error instanceof Tensor3D == false) throw new Error("Expected a Tensor3D error for a Tensor3D input");
      error_channels = error.matrix;
    }
    if (error_channels.length !== masks.length)
      throw new Error(`DropoutLayer expected ${masks.length} error channels, got ${error_channels.length}`);

    const keep_prob = 1 - this.rate;
    const new_error_channels = [] as Matrix[];
    for (let ch = 0; ch < error_channels.length; ch++) {
      const err = error_channels[ch];
      const m = masks[ch];
      if (err.rows !== m.rows || err.cols !== m.cols)
        throw new Error(`DropoutLayer error has ${err.rows} x ${err.cols}, expected ${m.rows} x ${m.cols}`);

      // chain rule through inverted dropout: dL/dx = dL/dy * mask / keep_prob
      const ne = Matrix.init(err.rows, err.cols);
      const e = err.data;
      const d = m.data;
      const n = ne.data;
      for (let i = 0; i < n.length; i++) n[i] = (e[i] * d[i]) / keep_prob;
      new_error_channels.push(ne);
    }

    return {
      new_error: is_2d ? new Tensor2D(new_error_channels[0]) : new Tensor3D(new_error_channels),
      patch: new NoopPatch(),
    };
  }

  // the layer owns no parameters; every method below is a no-op or a constant
  update(changes: Patch) {
    if (changes instanceof NoopPatch == false) throw new Error("DropoutLayer only accepts NoopPatch");
  }

  accept(optimizer: Optimizer, changes: Patch) {
    if (changes instanceof NoopPatch == false) throw new Error("DropoutLayer only accepts NoopPatch");
  }

  accept_inplace(optimizer: Optimizer, changes: Patch) {
    if (changes instanceof NoopPatch == false) throw new Error("DropoutLayer only accepts NoopPatch");
  }

  make_patch(gradients: Matrix[]) {
    if (gradients.length !== 0) throw new Error("DropoutLayer has no parameters");
    return new NoopPatch();
  }

  get_params() {
    return { rate: this.rate };
  }

  get_number_parameters() {
    return 0;
  }

  param_matrices(): Matrix[] {
    return [];
  }

  set_param_matrices(ms: Matrix[]) {
    if (ms.length !== 0) throw new Error("DropoutLayer has no parameters");
  }

  accumulate_gradients(patch: Patch, accum: Matrix[]) {
    if (patch instanceof NoopPatch == false) throw new Error("Not a NoopPatch");
    if (accum.length !== 0) throw new Error("DropoutLayer has no parameters");
  }

  to_json(): DropoutLayerSerialized {
    return {};
  }

  describe(c: Description) {
    // dropout preserves the input shape
    return { str: `DropoutLayer (p=${this.rate})`, next: c };
  }
}

export class DropoutLayerOutput extends LayerPropogationOutput {
  constructor(
    public readonly output: Tensor,
    public readonly masks: Matrix[], // one 0/1 matrix per input channel; empty when rate is 0
    public readonly is_2d: boolean,
  ) {
    super();
  }

  get_output(): Tensor {
    return this.output;
  }
}

export interface DropoutLayerSerialized {}

// the factory receives the deserialization seed so the dropout stream is
// distinct per layer and per process (workers each get their own initial_seed)
register_layer("DropoutLayer", (data, seed) => new DropoutLayer(data.params.rate, seed ?? create_seed(0)));
