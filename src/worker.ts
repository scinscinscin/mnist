import { parentPort, workerData } from "node:worker_threads";
import { Matrix } from "./matrix";
import { NeuralNetwork, Tensor, Tensor2D, Tensor3D, benchmarker_from_config } from "./network";

// Import the loss modules for their side effect of registering benchmarker
// factories, so the benchmarker can be rebuilt on the worker side. Custom
// benchmarkers register from the module passed as benchmarkerModule at spawn.
import "./loss/classification_1d";
import "./loss/classification_2d";
import "./loss/regression_1d";

// Import the layer modules for their side effect of registering factories, so
// the architecture can be rebuilt on the worker side.
import "./layers/convolutional";
import "./layers/fully_connected";
import "./layers/dropout";
import "./layers/sequential";
import "./layers/lstm";
import "./layers/gru";
import "./layers/bilstm";
import "./layers/attention/self_attention";
import "./layers/residual";
import "./layers/series";
import "./layers/positional_embedding";
import "./layers/layernorm";
import "./layers/transformer";
import { create_seed } from "./utils/rng";

type TensorRegion = {
  kind: "2d" | "3d";
  rows: number;
  cols: number;
};

type InitMessage = {
  layers: any[];
  layerParamCounts: number[];
  layout: { offset: number; rows: number; cols: number }[];
  totalWeights: number;
  patchBaseFloat: number; // float offset of this worker's gradient region
  weightsSAB: SharedArrayBuffer;
  datasetSAB: SharedArrayBuffer;
  inputRegion: TensorRegion;
  labelRegion: TensorRegion;
  // The optional per-sample mask; null when no sample carries a mask. For 2d
  // masks only maskRegion.rows is constant across the dataset.
  maskRegion: TensorRegion | null;
  // Cumulative flat (Float32) offsets; sample i's data is in
  // [offsets[i], offsets[i+1]). Length is numSamples + 1.
  inputOffsets: number[];
  labelOffsets: number[];
  // Cumulative flat (Float32) offsets for the optional per-sample masks;
  // sample i's mask is in [offsets[i], offsets[i+1]) (zero-length when the
  // sample has no mask). Null when no sample carries a mask.
  maskOffsets: number[] | null;
  lossType: string;
  // Plain config from the benchmarker's worker_config() on the main thread;
  // fed to the factory registered for lossType.
  workerConfig: { [key: string]: any };
  // Absolute path to the module that registers a custom benchmarker factory
  // (required via register_benchmarker), null for the library's built-ins.
  benchmarkerModule: string | null;
  initial_seed: number;
};

// Rebuild a Tensor from a flat Float32 region of the dataset buffer. For "3d"
// the number of steps (T) is derived from the region length, so variable-length
// sequences (POS) are handled. The Float32->Float64 conversion is a small copy
// and keeps the hot layer code on the Float64 path.
function tensor_from_region(flat32: Float32Array, start: number, len: number, region: TensorRegion): Tensor {
  const f64 = Float64Array.from(flat32.subarray(start, start + len));
  if (region.kind === "2d") {
    return new Tensor2D(Matrix.from_buffer(region.rows, region.cols, f64));
  }
  const stepSize = region.rows * region.cols;
  const steps = len / stepSize;
  const mats: Matrix[] = [];
  for (let t = 0; t < steps; t++) {
    mats.push(Matrix.from_buffer(region.rows, region.cols, f64.subarray(t * stepSize, (t + 1) * stepSize)));
  }
  return new Tensor3D(mats);
}

// Rebuild sample i's optional mask from its flat region. Returns undefined
// when no sample carries a mask or the sample has no mask of its own (a
// zero-length region). A 2d mask is one matrix whose row count is fixed
// (region.rows) but whose column count varies with the region length; a 3d
// mask is T matrices of region.rows x region.cols, T derived from the region
// length.
function mask_from_region(idx: number): Tensor2D | undefined {
  const region = maskRegion;
  const offsets = maskOffsets;
  if (region == null || offsets == null) return undefined;

  const start = offsets[idx];
  const len = offsets[idx + 1] - start;
  if (len === 0) return undefined;

  const f64 = Float64Array.from(datasetF32.subarray(start, start + len));
  return new Tensor2D(Matrix.from_buffer(region.rows, len / region.rows, f64));
}

function make_loss(msg: InitMessage): any {
  // A custom benchmarker's factory is registered as an import side effect of
  // the user's module; requiring it here makes the factory available for the
  // lookup below. Built-in benchmarkers register when their modules load.
  if (msg.benchmarkerModule != null) require(msg.benchmarkerModule);
  return benchmarker_from_config(msg.lossType, msg.workerConfig);
}

const port = parentPort;
if (port == null) throw new Error("worker.ts must run inside a worker thread");
// Narrowed handle used inside the message handlers (TS does not carry the
// top-level narrowing into the closures).
const send: (msg: any) => void = (m) => port.postMessage(m);

// Everything is set up once at spawn; afterwards the worker only processes
// "batch" messages.
let nn: NeuralNetwork;
let loss_fn: any;
let layout: { offset: number; rows: number; cols: number }[];
let layerParamCounts: number[];
let totalWeights: number;
let weightsF64: Float64Array;
let patchRegion: Float64Array;
let datasetF32: Float32Array;
let inputRegion: TensorRegion;
let labelRegion: TensorRegion;
let maskRegion: TensorRegion | null;
let inputOffsets: number[];
let labelOffsets: number[];
let maskOffsets: number[] | null;
// running gradient accumulators, one Matrix per parameter (param order), local
// to this worker and zeroed at the start of every batch.
let accum: Matrix[];
let accumLayerOffset: number[]; // per layer: start index into accum

function setup(msg: InitMessage) {
  loss_fn = make_loss(msg);
  nn = NeuralNetwork.from_serialized(loss_fn, msg.layers, create_seed(msg.initial_seed));
  layout = msg.layout;
  layerParamCounts = msg.layerParamCounts;
  totalWeights = msg.totalWeights;

  weightsF64 = new Float64Array(msg.weightsSAB, 0, totalWeights);
  patchRegion = new Float64Array(msg.weightsSAB, msg.patchBaseFloat * 8, totalWeights);

  datasetF32 = new Float32Array(msg.datasetSAB);
  inputRegion = msg.inputRegion;
  labelRegion = msg.labelRegion;
  maskRegion = msg.maskRegion;
  inputOffsets = msg.inputOffsets;
  labelOffsets = msg.labelOffsets;
  maskOffsets = msg.maskOffsets;

  // Point the worker's parameter matrices at the shared weight region.
  let matIdx = 0;
  const params: Matrix[] = [];
  accumLayerOffset = [];
  let running = 0;
  for (let li = 0; li < nn.layers.length; li++) {
    const count = layerParamCounts[li];
    accumLayerOffset.push(running);
    const views: Matrix[] = [];
    for (let m = 0; m < count; m++) {
      const reg = layout[matIdx + m];
      const view = Matrix.from_buffer(
        reg.rows,
        reg.cols,
        weightsF64.subarray(reg.offset, reg.offset + reg.rows * reg.cols),
      );
      views.push(view);
      params.push(view);
    }
    nn.layers[li].set_param_matrices(views);
    matIdx += count;
    running += count;
  }

  // Zero-initialized gradient accumulators, same shapes as the parameters.
  accum = params.map((p) => Matrix.init(p.rows, p.cols));

  send({ type: "ready" });
}

function process_batch(indices: number[]) {
  // Reset the accumulators for this batch.
  for (const m of accum) m.data.fill(0);

  let loss = 0;
  const numLayers = nn.layers.length;
  for (const idx of indices) {
    const input = tensor_from_region(
      datasetF32,
      inputOffsets[idx],
      inputOffsets[idx + 1] - inputOffsets[idx],
      inputRegion,
    );
    const label = tensor_from_region(
      datasetF32,
      labelOffsets[idx],
      labelOffsets[idx + 1] - labelOffsets[idx],
      labelRegion,
    );

    // The optional per-sample mask is passed as the 2nd parameter to the
    // network's (and hence each layer's) forward, mirroring the serial
    // training path.
    const mask = mask_from_region(idx);
    const pred = nn.forward(input, true, mask);
    loss += loss_fn.compute_loss(label, pred.final, mask);

    // get_updates returns one patch per layer, last layer first.
    const patches = nn.get_updates(label, pred, mask);
    for (let li = 0; li < numLayers; li++) {
      const layer = nn.layers[li];
      const start = accumLayerOffset[li];
      const count = layerParamCounts[li];
      if (count === 0) continue; // no parameters (pool/flatten)
      layer.accumulate_gradients(patches[numLayers - 1 - li], accum.slice(start, start + count));
    }
  }

  // Write the accumulated gradients into this worker's shared region.
  for (let i = 0; i < accum.length; i++) {
    const reg = layout[i];
    patchRegion.set(accum[i].data, reg.offset);
  }

  send({ type: "batchDone", loss });
}

// The architecture and shared buffers arrive via workerData at spawn; the
// per-batch sample indices arrive as messages.
setup(workerData as InitMessage);
port.on("message", (msg: any) => {
  if (msg.type === "batch") process_batch(msg.indices);
  else throw new Error(`worker: unknown message type ${msg.type}`);
});
