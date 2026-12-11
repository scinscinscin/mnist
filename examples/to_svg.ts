import { sigmoid, softmax } from "../src/activations";
import { FullyConnectedLayer } from "../src/layers/fully_connected";
import { create_seed } from "../src/utils/rng";
import { NeuralNetwork } from "../src/network";
import { ClassificationCrossEntropy1D } from "../src/loss/classification_1d";
import { to_svg } from "../src/svg";
import { writeFileSync } from "fs";

const seed = create_seed(32);

// to_svg only needs the architecture, so no data is loaded; the benchmark is
// a placeholder that is never used
const benchmark = new ClassificationCrossEntropy1D([], 10);
const nn = new NeuralNetwork(benchmark, seed);

nn.add_layer(new FullyConnectedLayer(784, 64, sigmoid, seed))
  .add_layer(new FullyConnectedLayer(64, 32, sigmoid, seed))
  .add_layer(new FullyConnectedLayer(32, 10, softmax, seed));

writeFileSync("mnist_fcn.svg", to_svg(nn, { rows: 1, columns: 784 }));
console.log("Wrote mnist_fcn.svg");
