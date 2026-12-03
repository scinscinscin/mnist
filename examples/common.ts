import { TrainingConfig } from "../src/network";
import { mulberry32, Seed } from "../src/utils/rng";
import { create_command } from "./utils/command";
import { fisher_yates, load_mnist } from "./utils/load_mnist";
import { load_pos } from "./utils/load_pos";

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
      min: 0,
    },

    benchmark_every: {
      aliases: ["benchmark-every"],
      description: "Number of epochs between reporting progress (default: 10)",
      type: "number",
      default: 10,
      min: 0,
    },
  },
});

export const to_base_config = (options: ReturnType<typeof parse_options>["opts"]): TrainingConfig => {
  const { batch_size, benchmark_every, max_epochs } = options;
  const ret: TrainingConfig = { batch_size, max_epochs, benchmark_every };
  if (options.parallel != undefined && options.parallel > 0) ret.parallel = options.parallel;
  return ret;
};

export async function load_pos_dataset(config: { full_training_data: boolean; seed: Seed; sequence_length?: number }) {
  // Load the training and testing dataset, and make testing dataset us the same tag indices
  const {
    samples: all_training,
    tags,
    size: embedding_size,
  } = await load_pos({ sequence_length: config.sequence_length });
  const { samples: testing } = await load_pos({
    path: "./datasets/pos/test.json",
    existing_labels: tags,
    sequence_length: config.sequence_length,
  });

  const training = config.full_training_data ? all_training : all_training.filter((x, i) => i < 6144);
  const shuffled_training = fisher_yates(training, mulberry32(config.seed));

  return { training: shuffled_training, testing, tags, embedding_size };
}
