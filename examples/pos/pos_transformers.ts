import { identity, softmax } from "../../src/activations";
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
      min: 1,
      default: 2,
    },
    dropout_rate: {
      aliases: ["dropout"],
      description:
        "Inverted dropout rate applied to the attention weights and inside the FFN of every transformer block (default: 0.1)",
      type: "number",
      min: 0,
      max: 1,
      default: 0.1,
    },
    label_smoothing: {
      aliases: ["smoothing"],
      description: "Label smoothing alpha for the cross-entropy loss; 0 disables it (default: 0.05)",
      type: "number",
      min: 0,
      max: 0.9,
      default: 0.05,
    },
    select_metric: {
      aliases: ["metric"],
      description:
        "Benchmark stat used to select the best weights and drive early stopping: accuracy, f1, precision, or recall (default: f1)",
      type: "string",
      default: "f1",
    },
    early_stop_patience: {
      aliases: ["patience"],
      description:
        "Stop training after this many benchmark evaluations without improvement in the selection metric; 0 disables early stopping (default: 5)",
      type: "number",
      min: 0,
      default: 5,
    },
  },
})(process.argv.slice(2));

const SELECTION_METRICS = ["accuracy", "f1", "precision", "recall"] as const;
async function main() {
  if (!SELECTION_METRICS.includes(opts.select_metric as (typeof SELECTION_METRICS)[number]))
    throw new Error(`--select-metric must be one of ${SELECTION_METRICS.join(", ")}, got "${opts.select_metric}"`);

  // Load the training and testing dataset, and make testing dataset us the same tag indices
  // Setting sequence_length adds masks to samples marking which tokens are padding.
  const SEQUENCE_LENGTH = 48;
  const {
    training: _training,
    testing,
    embedding_size,
    tags,
  } = await load_pos_dataset({
    full_training_data: opts.full_training_data,
    seed,
    sequence_length: SEQUENCE_LENGTH,
  });

  const validation_split_point = Math.floor(_training.length * 0.9);
  const [training, validation] = _training.reduce(
    (acc, curr, i) => {
      if (i < validation_split_point) acc[0].push(curr);
      else acc[1].push(curr);
      return acc;
    },
    [[], []] as [Sample[], Sample[]],
  );

  const HIDDEN_SIZE = 128;
  const ATTENTION_HEADS = 4;
  const transformer_config: TransformerConfig = {
    input_size: HIDDEN_SIZE,
    head_count: ATTENTION_HEADS,
    head_dim: HIDDEN_SIZE / ATTENTION_HEADS,
    parallel_network_width: HIDDEN_SIZE * 4, // 4 is a typical expansion value for transformers
    normalization_order: "pre-outside-res",
    dropout_rate: opts.dropout_rate,
  };

  const benchmark = new ClassificationCrossEntropy2D(validation, tags.length, 5, opts.label_smoothing);
  const model = new NeuralNetwork(benchmark)
    .add_layer(new SequentialFullyConnectedLayer(embedding_size, HIDDEN_SIZE, identity, seed))
    .add_layer(new PositionalEmbeddingLayer(HIDDEN_SIZE, SEQUENCE_LENGTH, seed))
    .add_layer(new TransformerLayer(transformer_config, opts.transformer_count, seed))
    .add_layer(new LayerNormLayer(transformer_config.input_size))
    .add_layer(new SequentialFullyConnectedLayer(HIDDEN_SIZE, tags.length, softmax, seed));

  const EXAMPLE_WORD_COUNT = 15;
  model.describe({ rows: 1, columns: embedding_size, channels: EXAMPLE_WORD_COUNT });
  console.log(`Parameter count: ${model.get_parameter_count()}`);

  const config: TrainingConfig<typeof benchmark> = {
    ...to_base_config(opts),
    learning_rate: new AdamW({}),
    best_weights: "weights_pos_transformer_best.json",

    best_metric: (stats) => stats[opts.select_metric as (typeof SELECTION_METRICS)[number]],
    early_stop_patience: opts.early_stop_patience > 0 ? opts.early_stop_patience : undefined,
  };

  console.log(
    `Selecting best weights and early stopping on "${opts.select_metric}" (patience ${config.early_stop_patience ?? "off"} evaluation(s))`,
  );

  const [_, epoch, benchmarks] = await model.train(training, config);
  model.save("weights_pos_transformer.json", { best: true });
  writeFileSync("training_history_transformer.json", JSON.stringify({ epoch, benchmarks }));

  console.log("\nFinal network accuracy");
  benchmark.benchmark(model);
}

main();
