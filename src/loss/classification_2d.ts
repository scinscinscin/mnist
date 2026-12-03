import { Matrix } from "../matrix";
import { Benchmarker, NeuralNetwork, Sample, Tensor, Tensor3D } from "../network";
import { compute_label_metrics, macro_average, pct } from "../metrics";

export class ClassificationCrossEntropy2D extends Benchmarker {
  constructor(
    public readonly samples: Sample[],
    public readonly labal_count: number,
    public readonly top_k: number | null = null,
  ) {
    super();
  }

  compute_error(label: Tensor, pred: Tensor): Tensor3D {
    if (label instanceof Tensor3D == false || pred instanceof Tensor3D == false)
      throw new Error("CrossEntropyLoss2D expects Tensor3D parameters");

    const result = [] as Matrix[];
    for (let i = 0; i < pred.matrix.length; i++) result[i] = label.matrix[i].add(pred.matrix[i].multiply_scalar(-1));
    return new Tensor3D(result);
  }

  compute_loss(label: Tensor, pred: Tensor): number {
    if (label instanceof Tensor3D == false || pred instanceof Tensor3D == false)
      throw new Error("CrossEntropyLoss2D expects Tensor3D parameters");

    let loss = 0;
    for (let i = 0; i < pred.matrix.length; i++) {
      const f_row = pred.matrix[i].row(0);
      const l_row = label.matrix[i].row(0);
      for (let k = 0; k < pred.matrix[i].cols; k++) if (l_row[k] === 1) loss -= Math.log(f_row[k]);
    }
    return loss;
  }

  benchmark(nn: NeuralNetwork): [number, { [key: string]: number }] {
    const correct_per_label = new Array(this.labal_count).fill(0);
    const predicted_per_label = new Array(this.labal_count).fill(0);
    const total_per_label = new Array(this.labal_count).fill(0);
    let total_correct = 0;
    let total_count = 0;
    let top_k_correct = 0;

    for (const sample of this.samples) {
      const forward = nn.forward(sample.input, sample.mask);
      const output = (forward.final as Tensor3D).matrix;
      const labels = (sample.label as Tensor3D).matrix;

      for (let i = 0; i < output.length; i++) {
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

    const macro = macro_average(per_label_metrics);
    console.log(
      `Overall (macro avg): ${pct(macro.precision)} precision, ${pct(macro.recall)} recall, ${pct(macro.f1)} f1`,
    );

    if (this.top_k != null) {
      const top_k_pct_n = (top_k_correct / total_count) * 100;
      const top_k_pct = top_k_pct_n.toFixed(1);
      console.log(`Top-k(k=${this.top_k}) accuracy: ${top_k_correct}/${total_count} correct (${top_k_pct}%)`);
    }

    console.log();
    const stats = { accuracy, precision: macro.precision, recall: macro.recall, f1: macro.f1 };
    return [overall_pct_n, stats];
  }
}
