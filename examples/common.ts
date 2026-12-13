import { Sample, TrainingConfig } from "../src/network";
import { create_seed, fisher_yates, mulberry32 } from "../src/utils/rng";
import { create_command } from "./utils/command";
import { load_mnist, load_mnist_square } from "./utils/load_mnist";
import { load_pos_multiple } from "./utils/load_pos";

export const parse_options = create_command({
  options: {
    full_training_data: {
      aliases: ["full-training"],
      description: "Whether to use the entire training data or not (default: false)",
      type: "boolean",
      default: false,
    },

    max_epochs: {
      aliases: ["max-epochs"],
      description: "The maximum number of epochs to train the model for (default: 100)",
      type: "number",
      default: 100,
    },

    parallel: {
      aliases: ["parallel", "p"],
      description: "Number of worker threads for data-parallel training (default: 0 = serial)",
      type: "number",
      optional: true,
      min: 0,
    },

    batch_size: {
      aliases: ["batch-size", "b"],
      description: "Number of samples per training batch (default: 32)",
      type: "number",
      default: 32,
      min: 1,
    },

    benchmark_every: {
      aliases: ["benchmark-every"],
      description: "Number of epochs between reporting progress (default: 10)",
      type: "number",
      default: 10,
      min: 0,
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
});

export const to_base_config = (options: ReturnType<typeof parse_options>["opts"]): TrainingConfig<any> => {
  const { batch_size, benchmark_every, max_epochs, early_stop_patience } = options;
  const ret: TrainingConfig<any> = { batch_size, max_epochs, benchmark_every, early_stop_patience };
  if (options.parallel != undefined && options.parallel > 0) ret.parallel = options.parallel;
  return ret;
};

type MnistConfig = {
  /** whether to use the remaining data for training or not */
  full_training_data: boolean;

  /** the percentage of the full training dataset to use as validation */
  validation_split: number;

  /** the shape of the samples to return */
  shape: "linear" | "square";
};

export function create_training_validation_split<T>(
  all_training: T[],
  validation_split: number,
  full_training_data: boolean,
) {
  // random split: positional slicing systematically excludes tail-of-file
  // data (e.g. every -NONE- token sits in the last 20% of train.json), which
  // would leave models being benchmarked on a label they never trained on.
  // fisher_yates sorts in place, so shuffle a copy to keep the caller's array
  // untouched. A fresh seed per call keeps the split deterministic even if
  // this function is called more than once per process.
  const shuffled = fisher_yates(all_training.slice(), mulberry32(create_seed(33)));

  const validation_n = Math.floor(shuffled.length * validation_split);
  const training_remaining = shuffled.length - validation_n;
  const training_n = full_training_data ? training_remaining : Math.floor(training_remaining * 0.3);

  const validation = shuffled.slice(0, validation_n);
  const training = shuffled.slice(validation_n, validation_n + training_n);
  return { training, validation };
}

export function load_mnist_dataset(config: MnistConfig) {
  const loader = config.shape === "linear" ? load_mnist : load_mnist_square;
  const all_training = loader("./datasets/mnist/mnist_train.csv");
  const testing = loader("./datasets/mnist/mnist_test.csv");

  const { training, validation } = create_training_validation_split(
    all_training,
    config.validation_split,
    config.full_training_data,
  );

  console.log(
    `Sample breakdown: ${training.length} training, ${validation.length} validation, ${testing.length} testing`,
  );
  return { training, validation, testing };
}

type LoadPosConfig = {
  /** whether to use the remaining data for training or not */
  full_training_data: boolean;

  /** the percentage of the full training dataset to use as validation */
  validation_split: number;

  /** the maximum number of tokens per sequence */
  max_sequence_length?: number;
};

export async function load_pos_dataset(config: LoadPosConfig) {
  // Load the training and testing dataset, and make testing dataset us the same tag indices
  const { samples, embedding_size, tags } = await load_pos_multiple(
    { training: "./datasets/pos/train.json", testing: "./datasets/pos/test.json" },
    config.max_sequence_length,
  );

  const { training: all_training, testing } = samples;
  const { training, validation } = create_training_validation_split(
    all_training,
    config.validation_split,
    config.full_training_data,
  );

  console.log(
    `Sample breakdown: ${training.length} training, ${validation.length} validation, ${testing.length} testing`,
  );
  return { training, validation, testing, tags, embedding_size };
}
