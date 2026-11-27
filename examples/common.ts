import { TrainingConfig } from "../src/network";
import { mulberry32, Seed } from "../src/utils/rng";
import { create_command } from "./utils/command";
import { fisher_yates, load_mnist } from "./utils/load_mnist";
import { load_pos } from "./utils/load_pos";

export const parse_options = create_command({
  options: {
    full_training_data: {
      aliases: ["full-training"],
      description: "Whether to use the entire training data or not (default: true)",
      type: "boolean",
      default: true,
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
  },
});

export const to_base_config = (options: ReturnType<typeof parse_options>["opts"]): TrainingConfig => {
  const ret: TrainingConfig = { batch_size: options.batch_size, max_epochs: options.max_epochs };
  if (options.parallel != undefined && options.parallel > 0) ret.parallel = options.parallel;
  return ret;
};

export async function load_pos_dataset(config: { full_training_data: boolean; seed: Seed }) {
  // Load the training and testing dataset, and make testing dataset us the same tag indices
  const { samples: all_training, tags, size: embedding_size } = await load_pos();
  const { samples: testing } = await load_pos("./datasets/pos/test.json", tags);

  const training = config.full_training_data ? all_training : all_training.filter((x, i) => i < 6144);
  const shuffled_training = fisher_yates(training, mulberry32(config.seed));

  return { training: shuffled_training, testing, tags, embedding_size };
}
