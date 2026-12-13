import { sigmoid, softmax } from "../../src/activations";
import { FullyConnectedLayer } from "../../src/layers/fully_connected";
import { ResidualLayer } from "../../src/layers/residual";
import { create_seed } from "../../src/utils/rng";
import { NeuralNetwork, TrainingConfig } from "../../src/network";
import { ClassificationCrossEntropy1D } from "../../src/loss/classification_1d";
import { load_mnist_dataset, parse_options, to_base_config } from "../common";
import { AdamW } from "../../src/loss/adamw";
import { writeFileSync } from "fs";

const seed = create_seed(32);
const { opts } = parse_options(process.argv.slice(2));

const { training, validation, testing } = load_mnist_dataset({
  full_training_data: opts.full_training_data,
  validation_split: 0.1,
  shape: "linear",
});

const benchmark = new ClassificationCrossEntropy1D(validation, 10);
const nn = new NeuralNetwork(benchmark, seed);
nn.add_layer(new FullyConnectedLayer(784, 64, sigmoid, seed))
  .add_layer(new FullyConnectedLayer(64, 32, sigmoid, seed))
  .add_layer(new ResidualLayer(new FullyConnectedLayer(32, 32, sigmoid, seed), "additive"))
  .add_layer(new FullyConnectedLayer(32, 10, softmax, seed));
nn.describe({ rows: 1, columns: 784 });

const learning_rate = new AdamW();
const config: TrainingConfig<typeof benchmark> = {
  ...to_base_config(opts),
  learning_rate,
  best_weights: "weights_mnist_fcn_resnet_best.json",
};

async function main() {
  const [_, epoch, benchmarks] = await nn.train(training, config);
  nn.save("weights_mnist_fcn_resnet.json", { best: true });

  console.log("\nBenchmarking on unseen test data...");
  const [, test_stats] = new ClassificationCrossEntropy1D(testing, 10).benchmark(nn);
  writeFileSync("training_history_mnist_fcn_resnet.json", JSON.stringify({ epoch, benchmarks, test_stats }));
}

main();
