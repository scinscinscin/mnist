import { Benchmarker, NeuralNetwork, Sample, Tensor, Tensor2D, register_benchmarker } from "../network";

export type RegressionMSE1DStats = {
  mse: number;
  rmse: number;
  mae: number;
  /** coefficient of determination (fraction; 1 is perfect, negative means worse than predicting the label mean) */
  r2: number;
};

export class RegressionMSE1D extends Benchmarker<RegressionMSE1DStats> {
  constructor(
    public readonly samples: Sample[],
  ) {
    super();
  }

  compute_error(label: Tensor, pred: Tensor): Tensor2D {
    if (label instanceof Tensor2D == false || pred instanceof Tensor2D == false)
      throw new Error("RegressionMSE1D expects Tensor2D parameters");
    // The error is the negative gradient: for MSE = mean((pred - label)^2) the
    // gradient wrt the prediction is 2 * (pred - label) / n, so the negative
    // gradient is 2 * (label - pred) / n. The 1/n keeps the error consistent
    // with the mean-based loss.
    const n = label.matrix.rows * label.matrix.cols;
    const diff = label.matrix.add(pred.matrix.multiply_scalar(-1));
    return new Tensor2D(diff.multiply_scalar(2 / n));
  }

  compute_loss(label: Tensor, pred: Tensor): number {
    if (label instanceof Tensor2D == false || pred instanceof Tensor2D == false)
      throw new Error("RegressionMSE1D expects Tensor2D parameters");

    const l = label.matrix.data;
    const p = pred.matrix.data;
    let loss = 0;
    for (let i = 0; i < l.length; i++) loss += (p[i] - l[i]) * (p[i] - l[i]);
    return loss / l.length;
  }

  benchmark(nn: NeuralNetwork): [number, RegressionMSE1DStats] {
    let sum_sq_error = 0;
    let sum_abs_error = 0;
    let sum_label = 0;
    let sum_label_sq = 0;
    let count = 0;

    for (const sample of this.samples) {
      const forward = nn.forward(sample.input, false);
      const pred_matrix = (forward.final as Tensor2D).matrix;
      const label_matrix = (sample.label as Tensor2D).matrix;
      for (let r = 0; r < pred_matrix.rows; r++) {
        const pred_row = pred_matrix.row(r);
        const label_row = label_matrix.row(r);
        for (let i = 0; i < label_row.length; i++) {
          const error = pred_row[i] - label_row[i];
          sum_sq_error += error * error;
          sum_abs_error += Math.abs(error);
          sum_label += label_row[i];
          sum_label_sq += label_row[i] * label_row[i];
          count++;
        }
      }
    }

    const mse = sum_sq_error / count;
    const rmse = Math.sqrt(mse);
    const mae = sum_abs_error / count;

    // R² = 1 - SS_res / SS_tot with SS_tot = sum(label²) - (sum(label))² / n
    const ss_tot = sum_label_sq - (sum_label * sum_label) / count;
    // Constant labels make SS_tot zero and R² undefined: report a perfect 1
    // only when every prediction matches the constant, 0 otherwise.
    const r2 = ss_tot > 0 ? 1 - sum_sq_error / ss_tot : sum_sq_error === 0 ? 1 : 0;

    console.log("\nBenchmark results:");
    console.log(`MSE: ${mse.toFixed(6)}, RMSE: ${rmse.toFixed(6)}`);
    console.log(`MAE: ${mae.toFixed(6)}`);
    console.log(`R²: ${(r2 * 100).toFixed(1)}%`);
    console.log();

    // The primary figure is R² in percent form: higher is better, so the
    // training loop's best-weights saving and early stopping (which maximize
    // the figure) work unchanged.
    return [r2 * 100, { mse, rmse, mae, r2 }];
  }
}

// Register for parallel training: this benchmarker's compute methods depend on
// nothing beyond the label and prediction, so the default (empty) worker config
// is enough; the worker rebuilds it with no samples (benchmarking stays on the
// main thread).
register_benchmarker("RegressionMSE1D", () => new RegressionMSE1D([]));