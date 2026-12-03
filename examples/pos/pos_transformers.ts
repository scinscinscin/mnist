import { identity, relu, softmax } from "../../src/activations";
import { create_seed } from "../../src/utils/rng";
import { TransformerConfig, TransformerLayer } from "../../src/layers/transformer";
import { NeuralNetwork, Sample, TrainingConfig } from "../../src/network";
import { SequentialFullyConnectedLayer } from "../../src/layers/sequential";
import { ClassificationCrossEntropy2D } from "../../src/loss/classification_2d";
import { AdamW, WarmupDecay } from "../../src/loss/adamw";
import { load_pos_dataset, parse_options, to_base_config } from "../common";
import { writeFileSync } from "fs";
import { LayerNormLayer } from "../../src/layers/layernorm";
import { PositionalEmbeddingLayer } from "../../src/layers/positional_embedding";

const seed = create_seed(33);
const { opts } = parse_options.extend({
  options: {
    transformer_count: {
      aliases: ["transformers-n"],
      description: "The number of transformers to use (default: 2)",
      type: "number",
      default: 2,
    },
  },
})(process.argv.slice(2));

async function main() {
  // Load the training and testing dataset, and make testing dataset us the same tag indices
  const MIN_SEQUENCE_LENGTH = 120;
  const { training, testing, embedding_size, tags } = await load_pos_dataset({
    full_training_data: opts.full_training_data,
    seed,
    // Setting sequence_length adds masks to samples marking which tokens are padding.
    sequence_length: MIN_SEQUENCE_LENGTH,
  });

  const HIDDEN_SIZE = 128;
  const ATTENTION_HEADS = 4;
  const transformer_config: TransformerConfig = {
    input_size: HIDDEN_SIZE,
    head_count: ATTENTION_HEADS,
    head_dim: HIDDEN_SIZE / ATTENTION_HEADS,
    parallel_network_width: HIDDEN_SIZE * 4, // 4 is a typical expansion value for transformers
    normalization_order: "pre",
  };
  const benchmark = new ClassificationCrossEntropy2D(testing, tags.length, 5);
  const model = new NeuralNetwork(benchmark)
    .add_layer(new SequentialFullyConnectedLayer(embedding_size, HIDDEN_SIZE, identity, seed))
    .add_layer(new PositionalEmbeddingLayer(HIDDEN_SIZE, MIN_SEQUENCE_LENGTH, seed))
    .add_layer(new TransformerLayer(transformer_config, opts.transformer_count, seed))
    .add_layer(new LayerNormLayer(transformer_config.input_size))
    .add_layer(new SequentialFullyConnectedLayer(HIDDEN_SIZE, tags.length, softmax, seed));

  const EXAMPLE_WORD_COUNT = 15;
  model.describe({ rows: 1, columns: embedding_size, channels: EXAMPLE_WORD_COUNT });
  console.log(`Parameter count: ${model.get_parameter_count()}`);

  const scheduler = new WarmupDecay({
    base_lr: 0.001,
    warmup_steps: Math.ceil(training.length / opts.batch_size),
    decay_steps: Math.ceil(training.length / opts.batch_size) * (opts.max_epochs - 1),
    min_lr: 1e-5,
  });

  const learning_rate = new AdamW({ scheduler });
  const best_weights = "weights_pos_transformer_best.json";
  const config: TrainingConfig = { ...to_base_config(opts), learning_rate, best_weights };

  const [_, epoch, benchmarks] = await model.train(training, config);
  model.save("weights_pos_transformer.json", { best: true });
  writeFileSync("transformer_training_history.json", JSON.stringify({ epoch, benchmarks }));

  console.log("\nFinal network accuracy");
  benchmark.benchmark(model);
}

main();
