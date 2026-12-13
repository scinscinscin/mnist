import { Matrix } from "../../src/matrix";
import { Sample, Tensor2D } from "../../src/network";

export interface LineFitConfig {
  /** The line to fit */
  f: (x: number) => number;

  /** The domain (inclusive, make sure left is lower than right) */
  domain: [number, number];
  training_n: number;
  validation_n: number;
  testing_n: number;

  rng: () => number;
}

function extended_lerp(min: number, max: number) {
  return function (value: number) {
    const slope = (max - min) / (0.8 - 0.2);

    if (value <= 0.2) return min + slope * (value - 0.2);
    else if (value >= 0.8) return max + slope * (value - 0.8);
    else return min + ((value - 0.2) / 0.6) * (max - min);
  };
}

export function line_fit_dataset(config: LineFitConfig) {
  if (config.domain[0] >= config.domain[1]) throw new Error("domain must be strictly increasing");
  if (config.training_n < 2) throw new Error("training steps must be at least 2");
  const d = (config.domain[1] - config.domain[0]) / (config.training_n - 1);
  const scaler = extended_lerp(config.domain[0], config.domain[1]);

  const training_xs = [] as number[];
  for (let i = 0; i < config.training_n; i++) training_xs.push(config.domain[0] + i * d);

  const validation_xs = [] as number[];
  for (let i = 0; i < config.validation_n; i++) validation_xs.push(scaler(config.rng()));

  const testing_xs = [] as number[];
  for (let i = 0; i < config.testing_n; i++) testing_xs.push(scaler(config.rng()));

  const c = (input: number[]): Sample[] =>
    input.map((x) => ({
      input: new Tensor2D(Matrix.from_existing([[x]])),
      label: new Tensor2D(Matrix.from_existing([[config.f(x)]])),
    }));

  return { training: c(training_xs), validation: c(validation_xs), testing: c(testing_xs) };
}
