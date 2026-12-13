import { gelu, identity } from "../../src/activations";
import { FullyConnectedLayer } from "../../src/layers/fully_connected";
import { create_seed, mulberry32 } from "../../src/utils/rng";
import { NeuralNetwork, Tensor2D, TrainingConfig } from "../../src/network";
import { RegressionMSE1D } from "../../src/loss/regression_1d";
import { parse_options, to_base_config } from "../common";
import { AdamW, WarmupDecay } from "../../src/loss/adamw";
import { writeFileSync } from "fs";
import { line_fit_dataset } from "../utils/create_line_fitting";
import { Matrix } from "../../src/matrix";

const seed = create_seed(32);
const { opts } = parse_options(process.argv.slice(2));

const { training, validation, testing } = line_fit_dataset({
  f: (x) => Math.pow(x + 1, 3),
  domain: [12, 24],
  rng: mulberry32(seed),
  training_n: 10000,
  validation_n: 3000,
  testing_n: 1000,
});

const benchmark = new RegressionMSE1D(validation);
const nn = new NeuralNetwork(benchmark, seed);
nn.add_layer(new FullyConnectedLayer(1, 784, gelu, seed))
  .add_layer(new FullyConnectedLayer(784, 256, gelu, seed))
  .add_layer(new FullyConnectedLayer(256, 128, gelu, seed))
  .add_layer(new FullyConnectedLayer(128, 1, identity, seed));
nn.describe({ rows: 1, columns: 1 });

const steps_per_epoch = Math.ceil(training.length / opts.batch_size);
const scheduler = new WarmupDecay({
  base_lr: 0.01,
  warmup_steps: steps_per_epoch,
  decay_steps: steps_per_epoch * 100, // decay across the whole run
  min_lr: 1e-5,
});
const learning_rate = new AdamW({ scheduler });
const config: TrainingConfig<typeof benchmark> = {
  ...to_base_config(opts),
  learning_rate,
  best_weights: "weights_line_fitting_fcn.json",
};

async function main() {
  const [_, epoch, benchmarks] = await nn.train(training, config);
  nn.save("weights_line_fitting_fcn_best.json", { best: true });

  console.log("\nBenchmarking on unseen test data...");
  const [, test_stats] = new RegressionMSE1D(testing).benchmark(nn);
  writeFileSync("training_history_line_fitting_fcn.json", JSON.stringify({ epoch, benchmarks, test_stats }));

  const x = 25;
  const pred = nn.forward(new Tensor2D(Matrix.from_existing([[x]])), false).final as Tensor2D;
  console.log(pred.matrix.data);
}

main();
