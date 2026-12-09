import { relu, softmax, tanh } from "../../src/activations";
import { AveragePoolingLayer, ConvolutionalLayer, FlattenLayer } from "../../src/layers/convolutional";
import { FullyConnectedLayer } from "../../src/layers/fully_connected";
import { ResidualLayer } from "../../src/layers/residual";
import { fisher_yates, load_mnist_square } from "../utils/load_mnist";
import { create_seed, mulberry32 } from "../../src/utils/rng";
import { NeuralNetwork, TrainingConfig } from "../../src/network";
import { ClassificationCrossEntropy1D } from "../../src/loss/classification_1d";
import { parse_options, to_base_config } from "../common";
import { AdamW } from "../../src/loss/adamw";
import { writeFileSync } from "fs";

const seed = create_seed(32);
const { opts } = parse_options(process.argv.slice(2));

const all_training = load_mnist_square("./datasets/mnist/mnist_train.csv");
const testing = load_mnist_square("./datasets/mnist/mnist_test.csv");
const training = opts.full_training_data ? all_training : all_training.filter((x, i) => i < 4096);
const shuffled_training = fisher_yates(training, mulberry32(seed));

const benchmark = new ClassificationCrossEntropy1D(testing, 10);
const nn = new NeuralNetwork(benchmark);
nn.add_layer(
  new ConvolutionalLayer({ rows: 5, cols: 5, input_channels: 1, output_channels: 6 }, relu, seed, { padding: 2 }),
)
  .add_layer(
    new ResidualLayer(
      new ConvolutionalLayer({ rows: 5, cols: 5, input_channels: 6, output_channels: 6 }, relu, seed, { padding: 2 }),
      "dense",
    ),
  )
  .add_layer(new AveragePoolingLayer({ rows: 2, cols: 2 }))
  .add_layer(new ConvolutionalLayer({ rows: 5, cols: 5, input_channels: 12, output_channels: 16 }, relu, seed))
  .add_layer(new AveragePoolingLayer({ rows: 2, cols: 2 }))
  .add_layer(
    new ResidualLayer(
      new ConvolutionalLayer({ rows: 5, cols: 5, input_channels: 16, output_channels: 16 }, relu, seed, { padding: 2 }),
      "dense",
    ),
  )
  .add_layer(new FlattenLayer(5, 5, 32))
  .add_layer(new FullyConnectedLayer(800, 120, tanh, seed))
  .add_layer(new ResidualLayer(new FullyConnectedLayer(120, 120, tanh, seed), "additive"))
  .add_layer(new FullyConnectedLayer(120, 84, tanh, seed))
  .add_layer(new ResidualLayer(new FullyConnectedLayer(84, 84, tanh, seed), "additive"))
  .add_layer(new FullyConnectedLayer(84, 10, softmax, seed));
nn.describe({ rows: 28, columns: 28, channels: 1 });

const learning_rate = new AdamW();
const config: TrainingConfig<typeof benchmark> = {
  ...to_base_config(opts),
  learning_rate,
  best_weights: "weights_cnn_wide_densenet_best.json",
};

nn.train(shuffled_training, config).then(([_, epoch, benchmarks]) => {
  writeFileSync("training_history_cnn_wide_densenet.json", JSON.stringify({ epoch, benchmarks }));
  nn.save("weights_cnn_wide_densenet.json", { best: true });
});
