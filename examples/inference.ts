import { load_mnist } from "./utils/load_mnist";
import { NeuralNetwork, Tensor, Tensor2D } from "../src/network";
import { ClassificationCrossEntropy1D } from "../src/loss/classification_1d";

const testing = load_mnist("./datasets/mnist/mnist_test.csv");
const sample = testing[0];

const benchmark = new ClassificationCrossEntropy1D(testing, 10);
const nn = NeuralNetwork.load("weights_fcn_best.json", benchmark);
nn.describe({ rows: 1, columns: 784 });

const { final } = nn.forward(sample.input);
const index_argmax = (x: Tensor) => {
  const arr = Array.from((x as Tensor2D).matrix.row(0));
  return arr.indexOf(Math.max(...arr));
};

console.log({ label: index_argmax(sample.label), pred: index_argmax(final) });
