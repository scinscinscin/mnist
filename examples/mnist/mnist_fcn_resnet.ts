import { sigmoid, softmax } from "../../src/activations";
import { FullyConnectedLayer } from "../../src/layers/fully_connected";
import { ResidualLayer } from "../../src/layers/residual";
import { fisher_yates, load_mnist } from "../utils/load_mnist";
import { create_seed, mulberry32 } from "../../src/utils/rng";
import { NeuralNetwork, TrainingConfig } from "../../src/network";
import { ClassificationCrossEntropy1D } from "../../src/loss/classification_1d";
import { parse_options, to_base_config } from "../common";
import { AdamW } from "../../src/loss/adamw";
import { writeFileSync } from "fs";

const seed = create_seed(32);
const { opts } = parse_options(process.argv.slice(2));

const all_training = load_mnist("./datasets/mnist/mnist_train.csv");
const testing = load_mnist("./datasets/mnist/mnist_test.csv");
const training = opts.full_training_data ? all_training : all_training.filter((x, i) => i < 4096);
const shuffled_training = fisher_yates(training, mulberry32(seed));

const benchmark = new ClassificationCrossEntropy1D(testing, 10);
const nn = new NeuralNetwork(benchmark);

nn.add_layer(new FullyConnectedLayer(784, 64, sigmoid, seed))
  .add_layer(new FullyConnectedLayer(64, 32, sigmoid, seed))
  .add_layer(new ResidualLayer(new FullyConnectedLayer(32, 32, sigmoid, seed), "additive"))
  .add_layer(new FullyConnectedLayer(32, 10, softmax, seed));
nn.describe({ rows: 1, columns: 784 });

const learning_rate = new AdamW();
const config: TrainingConfig<typeof benchmark> = {
  ...to_base_config(opts),
  learning_rate,
  best_weights: "weights_fcn_resnet_best.json",
};

nn.train(shuffled_training, config).then(([_, epoch, benchmarks]) => {
  writeFileSync("training_history_fcn_resnet.json", JSON.stringify({ epoch, benchmarks }));
  nn.save("weights_fcn_resnet.json", { best: true });
});
