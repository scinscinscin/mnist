import { LayerFunction, NeuralNetwork } from "@/network";
import { ResidualLayer } from "./residual";
import { SelfAttentionLayer } from "./attention/self_attention";
import { Seed } from "@/utils/rng";
import { LayerNormLayer } from "./layernorm";
import { gelu, identity } from "@/activations";
import { SequentialFullyConnectedLayer } from "./sequential";
import { SeriesLayer } from "./series";
import { IdentityLayer } from "./identity";

export interface TransformerConfig {
  input_size: number;
  head_dim: number;
  head_count: number;
  parallel_network_width: number;
  normalization_order?: "pre" | "post";
}

export class TransformerLayer extends LayerFunction {
  constructor(
    public readonly config: TransformerConfig,
    public readonly count: number,
    public readonly seed: Seed,
  ) {
    super();

    const size = config.head_dim * config.head_count;
    if (count < 1) throw new Error("Transformer count must be greater than or equal to 1");
    if (size != config.input_size)
      throw new Error("Transformer input size should be the same as head_dim * head_count");
  }

  add_transformer(nn: NeuralNetwork) {
    const config = this.config;
    const is_post_normalization = (config.normalization_order ?? "post") == "post";

    return nn
      .add_layer(is_post_normalization ? new IdentityLayer() : new LayerNormLayer(config.input_size))
      .add_layer(
        new ResidualLayer(
          new SelfAttentionLayer(config.input_size, config.head_dim, config.head_count, this.seed),
          "additive",
        ),
      )
      .add_layer(new LayerNormLayer(config.input_size))
      .add_layer(
        new ResidualLayer(
          new SeriesLayer([
            new SequentialFullyConnectedLayer(config.input_size, config.parallel_network_width, gelu, this.seed),
            new SequentialFullyConnectedLayer(config.parallel_network_width, config.input_size, identity, this.seed),
          ]),
          "additive",
        ),
      )
      .add_layer(is_post_normalization ? new LayerNormLayer(config.input_size) : new IdentityLayer());
  }

  use(nn: NeuralNetwork) {
    let ret = this.add_transformer(nn);
    for (let i = 0; i < this.count - 1; i++) ret = this.add_transformer(ret);
    return ret;
  }
}
