import { LayerFunction, NeuralNetwork } from "../network";
import { ResidualLayer } from "./residual";
import { SelfAttentionLayer } from "./attention/self_attention";
import { Seed } from "../utils/rng";
import { LayerNormLayer } from "./layernorm";
import { gelu, identity } from "../activations";
import { SequentialFullyConnectedLayer } from "./sequential";
import { SeriesLayer } from "./series";
import { DropoutLayer } from "./dropout";

export interface TransformerConfig {
  input_size: number;
  head_dim: number;
  head_count: number;
  parallel_network_width: number;
  normalization_order?: "pre" | "post" | "pre-outside-res";

  /**
   * Inverted dropout rate applied inside each block: to the attention weights
   * (via SelfAttentionLayer) and between the two FFN projections. 0 (the
   * default) disables dropout.
   */
  dropout_rate?: number;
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

    const dropout = config.dropout_rate ?? 0;
    if (dropout < 0 || dropout > 1) throw new Error(`Transformer dropout_rate must be between 0 and 1, got ${dropout}`);
  }

  add_transformer(nn: NeuralNetwork) {
    const config = this.config;
    const normalization_order = config.normalization_order ?? "post";
    const dropout_rate = config.dropout_rate ?? 0;

    // the FFN is FC -> gelu -> (dropout) -> FC; the dropout only exists when
    // it is actually used, so rate 0 leaves the layer structure unchanged
    const ffn_layers = [
      new SequentialFullyConnectedLayer(config.input_size, config.parallel_network_width, gelu, this.seed),
      ...(dropout_rate > 0 ? [new DropoutLayer(dropout_rate, this.seed)] : []),
      new SequentialFullyConnectedLayer(config.parallel_network_width, config.input_size, identity, this.seed),
    ];

    if (normalization_order === "post")
      return nn
        .add_layer(
          new ResidualLayer(
            new SelfAttentionLayer(config.input_size, config.head_dim, config.head_count, this.seed, dropout_rate),
            "additive",
          ),
        )
        .add_layer(new LayerNormLayer(config.input_size))
        .add_layer(new ResidualLayer(new SeriesLayer(ffn_layers), "additive"))
        .add_layer(new LayerNormLayer(config.input_size));

    if (normalization_order === "pre-outside-res")
      return nn
        .add_layer(new LayerNormLayer(config.input_size))
        .add_layer(
          new ResidualLayer(
            new SelfAttentionLayer(config.input_size, config.head_dim, config.head_count, this.seed, dropout_rate),
            "additive",
          ),
        )
        .add_layer(new LayerNormLayer(config.input_size))
        .add_layer(new ResidualLayer(new SeriesLayer(ffn_layers), "additive"));

    return nn
      .add_layer(
        new ResidualLayer(
          new SeriesLayer([
            new LayerNormLayer(config.input_size),
            new SelfAttentionLayer(config.input_size, config.head_dim, config.head_count, this.seed, dropout_rate),
          ]),
          "additive",
        ),
      )
      .add_layer(
        new ResidualLayer(new SeriesLayer([new LayerNormLayer(config.input_size), ...ffn_layers]), "additive"),
      );
  }

  use(nn: NeuralNetwork) {
    let ret = this.add_transformer(nn);
    for (let i = 0; i < this.count - 1; i++) ret = this.add_transformer(ret);
    return ret;
  }
}
