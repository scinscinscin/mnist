import { mulberry32, Seed } from "./utils/rng";

/**
 * A dense matrix backed by a single contiguous row-major `Float64Array`.
 *
 * `data` is the primary storage (cache-friendly, and it can live inside a
 * `SharedArrayBuffer` so worker threads can read/write it without copying).
 * The `arr` getter materializes a `number[][]` view for non-hot paths such as
 * serialization and printing; performance-sensitive code should index `data`
 * directly or use the zero-copy `row` view.
 */
export class Matrix {
  data: Float64Array;
  readonly rows: number;
  readonly cols: number;

  private constructor(rows: number, cols: number, data: Float64Array) {
    this.rows = rows;
    this.cols = cols;
    this.data = data;
  }

  static init(rows: number, cols: number) {
    return new Matrix(rows, cols, new Float64Array(rows * cols));
  }

  // Accepts rows as `number[]` or zero-copy `Float64Array` views; the values are
  // copied into a fresh contiguous buffer.
  static from_existing(arr: ArrayLike<number>[]) {
    const rows = arr.length;
    const cols = arr[0]?.length ?? 0;
    const data = new Float64Array(rows * cols);
    for (let i = 0; i < rows; i++) {
      const row = arr[i];
      const off = i * cols;
      for (let j = 0; j < cols; j++) data[off + j] = row[j];
    }
    return new Matrix(rows, cols, data);
  }

  // Wrap an existing (possibly shared) buffer without copying it.
  static from_buffer(rows: number, cols: number, data: Float64Array) {
    return new Matrix(rows, cols, data);
  }

  static from_random(rows: number, cols: number, seed: Seed) {
    const rng = mulberry32(seed);
    const data = new Float64Array(rows * cols);
    for (let i = 0; i < rows * cols; i++) data[i] = rng();
    return new Matrix(rows, cols, data);
  }

  // uniform in [-scale, scale]; scale is typically 1 / sqrt(input) for weight init
  static from_uniform(rows: number, cols: number, seed: Seed, scale: number) {
    const rng = mulberry32(seed);
    const data = new Float64Array(rows * cols);
    for (let i = 0; i < rows * cols; i++) data[i] = (rng() * 2 - 1) * scale;
    return new Matrix(rows, cols, data);
  }

  // Compatibility view: materialize a `number[][]` copy of the data. Intended
  // for non-hot paths (serialization, printing); hot loops should use `data`
  // or the zero-copy `row` view instead.
  get arr(): number[][] {
    const out: number[][] = new Array(this.rows);
    for (let i = 0; i < this.rows; i++) {
      const row = new Array(this.cols);
      const off = i * this.cols;
      for (let j = 0; j < this.cols; j++) row[j] = this.data[off + j];
      out[i] = row;
    }
    return out;
  }

  // Zero-copy view of row `i`.
  row(i: number): Float64Array {
    const off = i * this.cols;
    return this.data.subarray(off, off + this.cols);
  }

  get(i: number, j: number): number {
    return this.data[i * this.cols + j];
  }

  set(i: number, j: number, v: number): void {
    this.data[i * this.cols + j] = v;
  }

  add(other: Matrix) {
    if (this.cols !== other.cols || this.rows !== other.rows) {
      throw new Error(
        `Cannot add matrices of different dimensions: ${this.rows}x${this.cols} + ${other.rows}x${other.cols}`,
      );
    }

    const result = Matrix.init(this.rows, this.cols);
    const a = this.data, b = other.data, r = result.data;
    for (let i = 0; i < a.length; i++) r[i] = a[i] + b[i];
    return result;
  }

  // In-place variant of add: accumulate `other` into `this` without allocating
  // a new matrix. Used for batch gradient accumulation to avoid a fresh
  // allocation per sample.
  add_into(other: Matrix) {
    if (this.cols !== other.cols || this.rows !== other.rows) {
      throw new Error(
        `Cannot add matrices of different dimensions: ${this.rows}x${this.cols} + ${other.rows}x${other.cols}`,
      );
    }
    const a = this.data, b = other.data;
    for (let i = 0; i < a.length; i++) a[i] += b[i];
  }

  multiply(b: Matrix) {
    if (this.cols !== b.rows) {
      throw new Error(
        `Cannot multiply matrices with incompatible dimensions: ${this.rows}x${this.cols} * ${b.rows}x${b.cols}`,
      );
    }

    const M = this.rows, K = this.cols, N = b.cols;
    const A = this.data, B = b.data;
    const C = new Float64Array(M * N);

    for (let i = 0; i < M; i++) {
      const aoff = i * K;
      const coff = i * N;
      for (let j = 0; j < N; j++) {
        let sum = 0;
        for (let k = 0; k < K; k++) sum += A[aoff + k] * B[k * N + j];
        C[coff + j] = sum;
      }
    }

    return new Matrix(M, N, C);
  }

  multiply_scalar(scalar: number) {
    const result = Matrix.init(this.rows, this.cols);
    const a = this.data, r = result.data;
    for (let i = 0; i < a.length; i++) r[i] = a[i] * scalar;
    return result;
  }

  append_column(x: number) {
    const result = Matrix.init(this.rows, this.cols + 1);
    const a = this.data, r = result.data;
    for (let i = 0; i < this.rows; i++) {
      const aoff = i * this.cols;
      const roff = i * (this.cols + 1);
      for (let j = 0; j < this.cols; j++) r[roff + j] = a[aoff + j];
      r[roff + this.cols] = x;
    }
    return result;
  }

  transpose() {
    const result = Matrix.init(this.cols, this.rows);
    const a = this.data, r = result.data;
    for (let i = 0; i < this.rows; i++)
      for (let j = 0; j < this.cols; j++) r[j * this.rows + i] = a[i * this.cols + j];
    return result;
  }

  map(fn: (x: number) => number) {
    const result = Matrix.init(this.rows, this.cols);
    const a = this.data, r = result.data;
    for (let i = 0; i < a.length; i++) r[i] = fn(a[i]);
    return result;
  }

  print() {
    return this.arr.map((row) => row.map((x) => x.toFixed(3)).join(" ")).join("\n");
  }

  to_json(): MatrixSerialized {
    return { rows: this.rows, cols: this.cols, data: this.arr };
  }
}

export interface MatrixSerialized {
  rows: number;
  cols: number;
  data: number[][];
}
