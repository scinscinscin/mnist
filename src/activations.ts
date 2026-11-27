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

// id -> activation, used to restore the activation functions of layers loaded
// from a weights file (only the id is saved, the closures are not)
export const activations: Record<string, Activation1D> = {
  [sigmoid.id]: sigmoid,
  [tanh.id]: tanh,
  [relu.id]: relu,
  [softmax.id]: softmax,
};

export function get_activation(id: string): Activation1D {
  const activation = activations[id];
  if (activation == null) throw new Error(`Unknown activation "${id}"`);
  return activation;
}
