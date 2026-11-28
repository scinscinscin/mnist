export function tqdm(epoch_index: number) {
  const start = Date.now();
  let total_batches: number | null = null;
  let last_line_length = 0;

  const render = (progress: number, info: string) => {
    const time_formatted = `(${time_delta_format(Date.now() - start)})`;
    const width = 20;
    const filled = Math.floor(Math.min(1, Math.max(0, progress)) * width);
    const bar = "#".repeat(filled).padEnd(width, " ");
    const line = `Epoch ${epoch_index} ${time_formatted} [${bar}]. ${info}`;

    // Overwrite the current line, padding with spaces to erase any leftover
    // characters from a longer previous render
    process.stdout.write(`\r${line}${" ".repeat(Math.max(0, last_line_length - line.length))}`);
    last_line_length = line.length;
  };

  return {
    update(batch: { current: number; total: number }, samples: { current: number; total: number }, batch_loss: number) {
      total_batches = batch.total;
      const batch_progress = samples.current / samples.total;
      render(batch_progress, `Batch ${batch.current} / ${batch.total}, loss: ${batch_loss}`);
    },

    finish(epoch_loss: number) {
      const batch_number = total_batches ?? 0;
      render(1, `Batch ${batch_number} / ${batch_number}, Epoch loss: ${epoch_loss}`);
      process.stdout.write("\n");
      return Date.now() - start;
    },
  };
}

function time_delta_format(ms: number) {
  const total_seconds = Math.floor(ms / 1000);
  const hours = Math.floor(total_seconds / 3600);
  const minutes = Math.floor((total_seconds % 3600) / 60);
  const seconds = total_seconds % 60;

  return [hours, minutes, seconds].map((unit) => String(unit).padStart(2, "0")).join(":");
}
