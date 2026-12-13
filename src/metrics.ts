export type LabelMetrics = { tp: number; fp: number; fn: number; precision: number; recall: number; f1: number };

export function compute_label_metrics(tp: number, fp: number, fn: number): LabelMetrics {
  const predicted = tp + fp;
  const actual = tp + fn;

  const precision = predicted > 0 ? tp / predicted : 0;
  const recall = actual > 0 ? tp / actual : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  return { tp, fp, fn, precision, recall, f1 };
}

/**
 * Labels that actually occur in the ground truth (support = tp + fn > 0).
 * Labels that were never true but were predicted anyway (tp = 0, fp > 0) have
 * no measurable recall, so including them in a macro average would drag the
 * score toward zero; filter with this before calling macro_average.
 */
export function supported(metrics: LabelMetrics[]): LabelMetrics[] {
  return metrics.filter((m) => m.tp + m.fn > 0);
}

export function macro_average(metrics: LabelMetrics[]): { precision: number; recall: number; f1: number } {
  if (metrics.length === 0) return { precision: 0, recall: 0, f1: 0 };

  const sum = metrics.reduce(
    (acc, m) => ({ precision: acc.precision + m.precision, recall: acc.recall + m.recall, f1: acc.f1 + m.f1 }),
    { precision: 0, recall: 0, f1: 0 },
  );

  return {
    precision: sum.precision / metrics.length,
    recall: sum.recall / metrics.length,
    f1: sum.f1 / metrics.length,
  };
}

export function pct(fraction: number): string {
  return (fraction * 100).toFixed(1) + "%";
}
