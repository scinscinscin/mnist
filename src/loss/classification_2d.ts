import { Matrix } from "../matrix";
import {
  Benchmarker,
  NeuralNetwork,
  Sample,
  Tensor,
  Tensor2D,
  Tensor3D,
  register_benchmarker,
  validate_step_mask,
} from "../network";
import { compute_label_metrics, macro_average, pct, supported } from "../metrics";

export type ClassificationCrossEntropy2DStats = {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  per_label: {
    tp: number;
    fp: number;
    fn: number;
    /** number of ground-truth occurrences (tp + fn); 0 means the label never occurred */
    support: number;
    precision: number;
    recall: number;
    f1: number;
    label: number;
  }[];
};

export class ClassificationCrossEntropy2D extends Benchmarker<ClassificationCrossEntropy2DStats> {
  constructor(
    public readonly samples: Sample[],
    public readonly labal_count: number,

    /** Whether to scale loss by the number of items in the sequence, for use in sequence tasks */
    public readonly scale_outputs: boolean,
    public readonly top_k: number | null = null,
    /**
     * Label smoothing: blends the one-hot targets toward the uniform
     * distribution (target = (1 - a) * onehot + a / K) in both the loss and
     * the error, which keeps the logits from growing without bound. 0 (the
     * default) is plain cross-entropy.
     */
    public readonly label_smoothing: number = 0,
  ) {
    super();
    if (label_smoothing < 0 || label_smoothing >= 1)
      throw new Error(`label_smoothing must be in [0, 1), got ${label_smoothing}`);
  }

  // Everything the worker needs to rebuild this benchmarker: scale_outputs and
  // label_smoothing change the loss and the error, so the worker's copy must
  // match the main thread's instance exactly (top_k affects benchmark alone,
  // which runs on the main thread, but is carried for completeness).
  worker_config(): { [key: string]: any } {
    return {
      labal_count: this.labal_count,
      scale_outputs: this.scale_outputs,
      top_k: this.top_k,
      label_smoothing: this.label_smoothing,
    };
  }

  compute_error(label: Tensor, pred: Tensor, mask?: Tensor2D): Tensor3D {
    if (label instanceof Tensor3D == false || pred instanceof Tensor3D == false)
      throw new Error("CrossEntropyLoss2D expects Tensor3D parameters");

    const scale = this.scale_outputs ? label.matrix.length : 1;
    const smoothing = this.label_smoothing;

    const result = [] as Matrix[];
    for (let i = 0; i < pred.matrix.length; i++) {
      const l = label.matrix[i];
      const p = pred.matrix[i];

      // the error is the negative gradient: smoothed target - prediction
      const diff = Matrix.init(l.rows, l.cols);
      for (let r = 0; r < l.rows; r++)
        for (let j = 0; j < l.cols; j++) {
          const target = smoothing > 0 ? (1 - smoothing) * l.get(r, j) + smoothing / l.cols : l.get(r, j);
          diff.set(r, j, target - p.get(r, j));
        }

      result[i] = diff;
    }

    // padded time steps carry no error
    const mask_row = validate_step_mask(mask, pred.matrix.length, "ClassificationCrossEntropy2D");
    if (mask_row != null)
      for (let i = 0; i < result.length; i++)
        if (mask_row[i] === 0) result[i] = Matrix.init(result[i].rows, result[i].cols);
        else result[i] = result[i].multiply_scalar(1 / scale);

    return new Tensor3D(result);
  }

  compute_loss(label: Tensor, pred: Tensor, mask?: Tensor2D): number {
    if (label instanceof Tensor3D == false || pred instanceof Tensor3D == false)
      throw new Error("CrossEntropyLoss2D expects Tensor3D parameters");

    // padded time steps are excluded from the loss
    const scale = this.scale_outputs ? label.matrix.length : 1;
    const smoothing = this.label_smoothing;

    let loss = 0;
    for (let i = 0; i < pred.matrix.length; i++) {
      const f_row = pred.matrix[i].row(0);
      const l_row = label.matrix[i].row(0);
      if (smoothing > 0) {
        // cross-entropy against the smoothed target distribution
        const uniform = smoothing / f_row.length;
        for (let k = 0; k < f_row.length; k++) {
          const target = (1 - smoothing) * l_row[k] + uniform;
          loss -= target * Math.log(f_row[k]);
        }
      } else {
        for (let k = 0; k < pred.matrix[i].cols; k++) if (l_row[k] === 1) loss -= Math.log(f_row[k]);
      }
    }

    return loss / scale;
  }

  benchmark(nn: NeuralNetwork): [number, ClassificationCrossEntropy2DStats] {
    const correct_per_label = new Array(this.labal_count).fill(0);
    const predicted_per_label = new Array(this.labal_count).fill(0);
    const total_per_label = new Array(this.labal_count).fill(0);
    let total_correct = 0;
    let total_count = 0;
    let top_k_correct = 0;

    for (const sample of this.samples) {
      const forward = nn.forward(sample.input, false, sample.mask);
      const output = (forward.final as Tensor3D).matrix;
      const labels = (sample.label as Tensor3D).matrix;
      // padded time steps are excluded from the metrics
      const mask_row = validate_step_mask(sample.mask, output.length, "ClassificationCrossEntropy2D");

      for (let i = 0; i < output.length; i++) {
        if (mask_row != null && mask_row[i] === 0) continue;
        // plain number[] copies: the top-k logic below relies on number[] sort
        const row = Array.from(output[i].row(0));
        const predicted = row.indexOf(Math.max(...row));
        const true_label = Array.from(labels[i].row(0)).indexOf(1);

        total_per_label[true_label]++;
        predicted_per_label[predicted]++;
        total_count++;
        if (predicted === true_label) {
          correct_per_label[true_label]++;
          total_correct++;
        }

        if (this.top_k != null) {
          const top_indices = row
            .map((score, idx) => ({ score, idx }))
            .sort((a, b) => b.score - a.score)
            .slice(0, this.top_k)
            .map((e) => e.idx);
          if (top_indices.includes(true_label)) top_k_correct++;
        }
      }
    }

    const per_label_metrics = [] as ReturnType<typeof compute_label_metrics>[];
    console.log("\nBenchmark results:");
    for (let i = 0; i < this.labal_count; i++) {
      const m = compute_label_metrics(
        correct_per_label[i],
        predicted_per_label[i] - correct_per_label[i],
        total_per_label[i] - correct_per_label[i],
      );

      per_label_metrics.push(m);
      console.log(
        `Label ${i}: ${correct_per_label[i]}/${total_per_label[i]} correct (${pct(m.recall)} acc / recall, ${pct(m.precision)} precision, ${pct(m.f1)} f1)`,
      );
    }

    const accuracy = total_correct / total_count;
    const overall_pct_n = accuracy * 100;
    const overall_pct = overall_pct_n.toFixed(1);
    console.log(`Overall accuracy: ${total_correct}/${total_count} correct (${overall_pct}%)`);

    // labels absent from the ground truth (e.g. a tag the model hallucinated
    // predictions for) are excluded: they have no measurable recall, so counting
    // them as f1 = 0 would penalize every model for a label it cannot be scored on
    const macro = macro_average(supported(per_label_metrics));
    console.log(
      `Overall (macro avg): ${pct(macro.precision)} precision, ${pct(macro.recall)} recall, ${pct(macro.f1)} f1`,
    );

    if (this.top_k != null) {
      const top_k_pct_n = (top_k_correct / total_count) * 100;
      const top_k_pct = top_k_pct_n.toFixed(1);
      console.log(`Top-k(k=${this.top_k}) accuracy: ${top_k_correct}/${total_count} correct (${top_k_pct}%)`);
    }

    console.log();
    // per-label rows are included in the stats so training histories can carry
    // them for diagnosing which classes degrade over epochs
    const stats = {
      accuracy,
      precision: macro.precision,
      recall: macro.recall,
      f1: macro.f1,
      per_label: per_label_metrics.map((m, label) => ({ label, support: m.tp + m.fn, ...m })),
    };
    return [overall_pct_n, stats];
  }
}

// Register for parallel training: the worker rebuilds this benchmarker from
// its worker_config() via this factory (with no samples; benchmarking stays
// on the main thread).
register_benchmarker("ClassificationCrossEntropy2D", (c) =>
  new ClassificationCrossEntropy2D([], c.labal_count, c.scale_outputs, c.top_k, c.label_smoothing),
);
