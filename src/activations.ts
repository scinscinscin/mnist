export type Activation1D = {
  // Accepts any number array (number[] or a Float64Array view) so callers can
  // pass zero-copy row views without materializing.
  forward: (x: ArrayLike<number>) => number[];
  backward: (x: number) => number;
  id: string;
};

const _sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
export const sigmoid: Activation1D = {
  id: "sigmoid_1d",
  forward: (nums) => {
    const out = new Array<number>(nums.length);
    for (let i = 0; i < nums.length; i++) out[i] = _sigmoid(nums[i]);
    return out;
  },
  backward: (x) => {
    const d = _sigmoid(x);
    return d * (1 - d);
  },
};

export const tanh: Activation1D = {
  id: "tanh_1d",
  forward: (nums) => {
    const out = new Array<number>(nums.length);
    for (let i = 0; i < nums.length; i++) out[i] = Math.tanh(nums[i]);
    return out;
  },
  backward: (x) => {
    const d = Math.tanh(x);
    return 1 - d * d;
  },
};

export const relu: Activation1D = {
  id: "relu_1d",
  forward: (nums) => {
    const out = new Array<number>(nums.length);
    for (let i = 0; i < nums.length; i++) out[i] = nums[i] > 0 ? nums[i] : 0;
    return out;
  },
  backward: (x) => (x > 0 ? 1 : 0),
};

// Output activation: softmax, paired with cross-entropy.
// `forward` is a placeholder (softmax is applied row-wise in Layer.forward).
// For softmax + cross-entropy the gradient wrt the logits is exactly
// (activation - label), so no extra activation derivative is needed.
export const softmax: Activation1D = {
  id: "softmax_1d",
  forward: function softmax_row(row: ArrayLike<number>): number[] {
    let max = -Infinity;
    for (let i = 0; i < row.length; i++) if (row[i] > max) max = row[i];
    const exps = new Array<number>(row.length);
    let sum = 0;
    for (let i = 0; i < row.length; i++) {
      exps[i] = Math.exp(row[i] - max);
      sum += exps[i];
    }
    const out = new Array<number>(row.length);
    for (let i = 0; i < row.length; i++) out[i] = exps[i] / sum;
    return out;
  },
  backward: () => 1,
};

// Precompute constants for performance
const SQRT_2_OVER_PI = Math.sqrt(2.0 / Math.PI);
const GELU_MULTIPLIER = 0.044715;
const B = 3.0 * GELU_MULTIPLIER;

export function gelu_fn(x: number): number {
  const x2 = x * x;
  const x3 = x2 * x;
  return 0.5 * x * (1.0 + Math.tanh(SQRT_2_OVER_PI * (x + GELU_MULTIPLIER * x3)));
}

export function gelu_prime(x: number): number {
  const x2 = x * x;
  const x3 = x2 * x;
  const u = SQRT_2_OVER_PI * (x + GELU_MULTIPLIER * x3);

  const t = Math.tanh(u);
  const duDx = 1.0 + B * x2;
  // prettier-ignore
  return 0.5 * ((1.0 + t) + x * SQRT_2_OVER_PI * duDx * (1.0 - t * t));
}

export const gelu: Activation1D = {
  id: "gelu_1d",
  forward: (nums) => {
    const out = new Array<number>(nums.length);
    for (let i = 0; i < nums.length; i++) out[i] = gelu_fn(nums[i]);
    return out;
  },
  backward: (x) => gelu_prime(x),
};

export const identity: Activation1D = {
  id: "identity_1d",
  forward: (nums) => {
    const out = new Array<number>(nums.length);
    for (let i = 0; i < nums.length; i++) out[i] = nums[i];
    return out;
  },
  backward: (x) => 1,
};

// id -> activation, used to restore the activation functions of layers loaded
// from a weights file (only the id is saved, the closures are not)
export const activations: Record<string, Activation1D> = {
  [sigmoid.id]: sigmoid,
  [tanh.id]: tanh,
  [relu.id]: relu,
  [softmax.id]: softmax,
  [gelu.id]: gelu,
  [identity.id]: identity,
};

export function get_activation(id: string): Activation1D {
  const activation = activations[id];
  if (activation == null) throw new Error(`Unknown activation "${id}"`);
  return activation;
}
