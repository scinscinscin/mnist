## @scinorandex/nets

A TypeScript library for creating and training simple neural networks. 

### Rationale

The primary purpose of the project is to serve as a learning tool on how neural networks learn with easy to understand implementation details on common architectures like multilayer perceptrons (MLPs) and convolutional neural networks (CNNs).

It is not meant to be used in production, it has a limited set of features and primarily does not support hardware acceleration.

### Examples:

Here is an implementation of a regular multilayer perceptron, tasked to solve digit classification over the MNIST dataset:

```ts
const benchmark = new ClassificationCrossEntropy1D(testing_samples, 10);
const nn = new NeuralNetwork(benchmark);
nn.add_layer(new FullyConnectedLayer(784, 64, sigmoid, seed++))
  .add_layer(new FullyConnectedLayer(64, 32, sigmoid, seed++))
  .add_layer(new FullyConnectedLayer(32, 10, softmax, seed++));
nn.describe({ rows: 1, columns: 784 });
```

Here is an implementation of LeNet, a convolutional neural network architecture, for solving the same problem:

```ts
const benchmark = new ClassificationCrossEntropy2D(testing_samples, 10);
const nn = new NeuralNetwork();
nn.add_layer(new ConvolutionalLayer({ rows: 5, cols: 5, input_channels: 1, output_channels: 6 }, relu, seed++, { padding: 2 }))
  .add_layer(new AveragePoolingLayer({ rows: 2, cols: 2 }))
  .add_layer(new ConvolutionalLayer({ rows: 5, cols: 5, input_channels: 6, output_channels: 16 }, relu, seed++))
  .add_layer(new AveragePoolingLayer({ rows: 2, cols: 2 }))
  .add_layer(new FlattenLayer(5, 5, 16))
  .add_layer(new FullyConnectedLayer(400, 120, tanh, seed++))
  .add_layer(new FullyConnectedLayer(120, 84, tanh, seed++))
  .add_layer(new FullyConnectedLayer(84, 10, softmax, seed++));
nn.describe({ rows: 28, columns: 28, channels: 1 });
```

### Training

Once you have constructed your neural network it is now time to begin training.

```ts
// Load, split, and shuffle the samples
const samples = load_mnist_square();
const training = samples.filter((e, i) => i <= 4096);
const testing = samples.filter((e, i) => i > 4096 && i < 8192);
const shuffled_training = fisher_yates(training, mulberry32(seed++));

// Train the neural network using the following parameters
const learning_rate = 0.05; // Can also replace with `new AdamW()`
const batch_size = 32;
const max_epochs = 100;
nn.train(shuffled_training, { max_epochs, batch_size, learning_rate, best_weights: "weights_cnn_best.json" })
  .save("weights_cnn.json");
```

### Parallel training

Set `parallel` to the number of worker threads to train data-parallel: each mini-batch is split across the workers, which read the shared weights and write per-worker gradient regions in shared memory; the main thread combines the gradients in a fixed order and applies the optimizer, so a given worker count is deterministic. Parallel training requires an `Optimizer` (e.g. `new AdamW()`) as the `learning_rate`, not a plain number.

```ts
nn.train(shuffled_training, { max_epochs, batch_size, parallel: 4, learning_rate: new AdamW() });
```

### Custom benchmarkers

The library ships with `ClassificationCrossEntropy1D`, `ClassificationCrossEntropy2D` and `RegressionMSE1D`, but any `Benchmarker` subclass works. Implement `benchmark`, `compute_loss` and `compute_error`, and — if your benchmarker's compute methods depend on construction parameters beyond the label and prediction — override `worker_config()` to return the plain data the parallel worker needs to rebuild it:

```ts
import { Benchmarker, NeuralNetwork, Sample, Tensor, Tensor2D, register_benchmarker } from "@scinorandex/nets";

class MyBenchmark extends Benchmarker<{ mse: number }> {
  constructor(public readonly samples: Sample[], public readonly weight: number) {
    super();
  }

  compute_error(label: Tensor, pred: Tensor): Tensor2D {
    /* ... */
  }
  compute_loss(label: Tensor, pred: Tensor): number {
    /* ... */
  }
  benchmark(nn: NeuralNetwork): [number, { mse: number }] {
    /* ... */
  }

  worker_config() {
    return { weight: this.weight };
  }
}

// The factory the parallel worker uses to rebuild the benchmarker; the
// benchmark samples stay on the main thread, so it is constructed without any.
register_benchmarker("MyBenchmark", (c) => new MyBenchmark([], c.weight));
```

Worker threads do not share the main thread's module registry, so a custom benchmarker's registration must run inside the worker: put the `register_benchmarker` call in its own module and pass its path as `benchmarker_module` (absolute, or relative to the working directory). The worker requires it for the registration side effect, then rebuilds the benchmarker from `worker_config()`. The library's built-in benchmarkers register themselves and need no module.

```ts
import path from "node:path";

nn.train(shuffled_training, { max_epochs, batch_size, parallel: 4, benchmarker_module: path.resolve(__dirname, "my_benchmark") });
```

### Visualization

`to_svg` renders a network as a standalone SVG architectural diagram: an Input node, one node per layer, and an Output node, each drawn to reflect the shape of the data - grids for spatial tensors, columns of neurons for fully connected layers, cells with a recurrence arrow for RNNs, a skip arch for residual layers, and a bell-curve cell for layer normalization. Each node is labeled with the size of the data flowing into it, so layer nodes show their input size and the Output node shows the network's final output size.

```ts
import { to_svg } from "./src/svg";

const svg = to_svg(nn, { rows: 1, columns: 784 }); // the input dimensions, same as describe
writeFileSync("network.svg", svg);
```

### Implemented layers

 - `FullyConnectedLayer` - accepts and returns a 1D matrix as an input
 - `ConvolutionaLayer` - accepts and returns a 3D matrix as an input with `rows x columns x channels` for dimensions. It can learn multiple kernel over the input data and output multiple activation maps
 - `MaxPoolingLayer` and `AveragePoolingLayer` - accepts and returns a 3D matrix, downscaling each channel
 - `FlattenLayer` - accepts a 3D matrix and returns a 1D matrix of the concatenated rows and channels
 - `LSTMLayer` - accepts and returns a 3D matrix where each channel is one time step (a `1 x input_size` row). It runs the recurrence over the whole sequence and backpropagates through time
 - `SelfAttentionLayer` - accepts and returns a 3D matrix where each channel is one time step of a sequence similar to `LSTMLayer`. Implements multi-head scaled dot-product self-attention. Accepts parameters `head_dim` (size of QKV weights), `head_count` (number of attention heads) and an optional `dropout_rate` (0-1, default 0) that applies inverted dropout to each head's attention weight matrix; the mask is reused in the backward pass, and 0 disables dropout entirely
 - `ResidualLayer` - accepts any input shape. The internal layer must accept the same input shape, and the residual can be mixed either `additive` where it is added channel-by-channel or `dense` where the layers of the `Tensor3D` residual is concatenated with the input.
  - `LayerNormLayer` - accepts and returns a 2D or 3D matrix, retaining the input shape. It normalizes each row over its columns to mean 0 and variance 1, then applies a learnable per-column scale (`gamma`) and shift (`beta`). Constructed with the number of columns (feature size) and an optional `epsilon` value (default 1e-5)
  - `SeriesLayer` - accepts an array of layers and applies then in order, allowing multiple layers to be treated as one for other functions
  - `DropoutLayer` - accepts and returns a 2D or 3D matrix, retaining the input shape, and applies inverted dropout to every element: each element is kept with probability `1 - rate` and the kept ones are rescaled by `1 / (1 - rate)`, so the expectation of the output equals the input. The mask is reused in the backward pass; the layer owns no parameters and `rate` of 0 makes it an identity
  - `TransformerLayer` - implements an encoder transformer block with residual `SelfAttentionLayer` and a two-layer feed-forward network, repeated `count` times. `normalization_order` selects pre- or post-LayerNorm (default post), and an optional `dropout_rate` (0-1, default 0) is applied both to the attention weights and between the two feed-forward projections via a `DropoutLayer`

Each layer is implemneted as a class that implements methods specific to the layer, like their forward and backward pass calculations. 

Forward pass calculations are stored for use in the backwards pass. Calculated weight updates are accumulated for an entire batch, and applied at the end of each, **implementing stochastic gradient descent (SGD)**.

A benchmark is applied every `benchmark_every` epochs (default 10) against the test set to see if the model is regressing.

If `best_weights` is set to a filename, the weights of the best-scoring benchmark are written to that file as soon as a new best is found, so a crashed or early-stopped run still leaves the best model on disk.

---

### Interactive Demo

![Demo image](.github/images/image.png)

`predict.html` is a standalone HTML file which takes the weights of `weights_cnn_best.json` and infers the class of digits drawn. 

It also shows all the intermediate activation maps per layer.

---

### References

 - [AI: A Modern Approach](https://aima.cs.berkeley.edu/) - the original CS textbook I used in college to learn Artificial Intelligence, Machine Learning, and Deep Learning.
 - [Understanding Deep Learning](https://udlbook.github.io/udlbook/) - this book inspired me to try implementing MNIST one more time after many failed attempts. It also explained the logic behind CNN based architectures easier.
