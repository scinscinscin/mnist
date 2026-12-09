import { softmax } from "../../src/activations";
import { create_seed } from "../../src/utils/rng";
import { BiLSTMLayer } from "../../src/layers/bilstm";
import { NeuralNetwork, TrainingConfig } from "../../src/network";
import { SequentialFullyConnectedLayer } from "../../src/layers/sequential";
import { ClassificationCrossEntropy2D } from "../../src/loss/classification_2d";
import { AdamW } from "../../src/loss/adamw";
import { load_pos_dataset, parse_options, to_base_config } from "../common";
import { SelfAttentionLayer } from "../../src/layers/attention/self_attention";
import { writeFileSync } from "fs";
import { IdentityLayer } from "../../src/layers/identity";

const seed = create_seed(33);
const { opts } = parse_options.extend({
  options: {
    with_attention: {
      aliases: ["with-attention"],
      description: "Whether to add a self-attention layer after the recurrent layer (default: false)",
      type: "boolean",
      default: false,
    },
  },
})(process.argv.slice(2));

async function main() {
  // Load the training and testing dataset, and make testing dataset us the same tag indices
  const { training, testing, embedding_size, tags } = await load_pos_dataset({
    full_training_data: opts.full_training_data,
    seed,
  });

  const HIDDEN_SIZE = 128;
  const ATTENTION_HEADS = 4;

  // Create the attention layer dynamically from the settings
  const attention_layer =
    opts.with_attention == true
      ? new SelfAttentionLayer(HIDDEN_SIZE * 2, (HIDDEN_SIZE * 2) / ATTENTION_HEADS, ATTENTION_HEADS, seed)
      : new IdentityLayer();

  const benchmark = new ClassificationCrossEntropy2D(testing, tags.length, 5);
  const model = new NeuralNetwork(benchmark)
    .add_layer(new BiLSTMLayer(embedding_size, HIDDEN_SIZE, seed))
    .add_layer(attention_layer)
    .add_layer(new SequentialFullyConnectedLayer(HIDDEN_SIZE * 2, tags.length, softmax, seed));

  const EXAMPLE_WORD_COUNT = 15;
  model.describe({ rows: 1, columns: embedding_size, channels: EXAMPLE_WORD_COUNT });

  const append = opts.with_attention ? "_attention" : "";
  const learning_rate = new AdamW();
  const best_weights = `weights_pos_bilstm${append}_best.json`;
  const config: TrainingConfig<typeof benchmark> = { ...to_base_config(opts), learning_rate, best_weights };

  const [_, epoch, benchmarks] = await model.train(training, config);
  model.save(`weights_pos_bilstm${append}.json`, { best: true });
  writeFileSync(`training_history_pos_bilstm${append}.json`, JSON.stringify({ epoch, benchmarks }));

  console.log("\nFinal network accuracy");
  benchmark.benchmark(model);
}

main();
