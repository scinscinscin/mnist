import { Benchmarker, NeuralNetwork, Sample, Tensor, Tensor2D, register_benchmarker } from "../network";
import { compute_label_metrics, macro_average, pct, supported } from "../metrics";

export type ClassificationCrossEntropy1DStats = {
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

export class ClassificationCrossEntropy1D extends Benchmarker<ClassificationCrossEntropy1DStats> {
  constructor(
    public readonly samples: Sample[],
    public readonly labal_count: number,
    public readonly top_k: number | null = null,
  ) {
    super();
  }

  // Everything the worker needs to rebuild this benchmarker: its compute
  // methods depend only on these two scalars (top_k affects benchmark alone,
  // which runs on the main thread, but is carried for completeness).
  worker_config(): { [key: string]: any } {
    return { labal_count: this.labal_count, top_k: this.top_k };
  }

  compute_error(label: Tensor, pred: Tensor): Tensor2D {
    if (label instanceof Tensor2D == false || pred instanceof Tensor2D == false)
      throw new Error("CrossEntropyLoss1D expects Tensor2D parameters");
    return new Tensor2D(label.matrix.add(pred.matrix.multiply_scalar(-1)));
  }

  compute_loss(label: Tensor, pred: Tensor): number {
    if (label instanceof Tensor2D == false || pred instanceof Tensor2D == false)
      throw new Error("CrossEntropyLoss1D expects Tensor2D parameters");

    const f_row = pred.matrix.row(0);
    const l_row = label.matrix.row(0);
    let loss = 0;
    for (let k = 0; k < pred.matrix.cols; k++) if (l_row[k] === 1) loss = -Math.log(f_row[k]);
    return loss;
  }

  benchmark(nn: NeuralNetwork): [number, ClassificationCrossEntropy1DStats] {
    const correct_per_label = new Array(this.labal_count).fill(0);
    const predicted_per_label = new Array(this.labal_count).fill(0);
    const total_per_label = new Array(this.labal_count).fill(0);
    let total_correct = 0;
    let top_k_correct = 0;

    for (const sample of this.samples) {
      const forward = nn.forward(sample.input, false);
      // plain number[] copies: the top-k logic below relies on number[] sort
      const output = Array.from((forward.final as Tensor2D).matrix.row(0));
      const predicted = output.indexOf(Math.max(...output));
      const true_label = Array.from((sample.label as Tensor2D).matrix.row(0)).indexOf(1);

      total_per_label[true_label]++;
      predicted_per_label[predicted]++;
      if (predicted === true_label) {
        correct_per_label[true_label]++;
        total_correct++;
      }

      if (this.top_k != null) {
        const top_indices = output
          .map((score, idx) => ({ score, idx }))
          .sort((a, b) => b.score - a.score)
          .slice(0, this.top_k)
          .map((e) => e.idx);
        if (top_indices.includes(true_label)) top_k_correct++;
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

    const accuracy = total_correct / this.samples.length;
    const overall_pct_n = accuracy * 100;
    const overall_pct = overall_pct_n.toFixed(1);
    console.log(`Overall accuracy: ${total_correct}/${this.samples.length} correct (${overall_pct}%)`);

    // labels absent from the ground truth (e.g. a label the model hallucinated
    // predictions for) are excluded: they have no measurable recall, so counting
    // them as f1 = 0 would penalize every model for a label it cannot be scored on
    const macro = macro_average(supported(per_label_metrics));
    console.log(
      `Overall (macro avg): ${pct(macro.precision)} precision, ${pct(macro.recall)} recall, ${pct(macro.f1)} f1`,
    );

    if (this.top_k != null) {
      const top_k_pct_n = (top_k_correct / this.samples.length) * 100;
      const top_k_pct = top_k_pct_n.toFixed(1);
      console.log(`Top-k(k=${this.top_k}) accuracy: ${top_k_correct}/${this.samples.length} correct (${top_k_pct}%)`);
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
register_benchmarker("ClassificationCrossEntropy1D", (c) => new ClassificationCrossEntropy1D([], c.labal_count, c.top_k));
