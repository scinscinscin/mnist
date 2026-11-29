import { parentPort, workerData } from "node:worker_threads";
import { Matrix } from "./matrix";
import { NeuralNetwork, Tensor, Tensor2D, Tensor3D } from "./network";
import { ClassificationCrossEntropy1D } from "./loss/classification_1d";
import { ClassificationCrossEntropy2D } from "./loss/classification_2d";

// Import the layer modules for their side effect of registering factories, so
// the architecture can be rebuilt on the worker side.
import "./layers/convolutional";
import "./layers/fully_connected";
import "./layers/sequential";
import "./layers/lstm";
import "./layers/gru";
import "./layers/bilstm";
import "./layers/attention/self_attention";
import "./layers/residual";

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
  // Cumulative flat (Float32) offsets; sample i's data is in
  // [offsets[i], offsets[i+1]). Length is numSamples + 1.
  inputOffsets: number[];
  labelOffsets: number[];
  lossType: string;
  labal_count: number;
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

function make_loss(lossType: string, labal_count: number): any {
  if (lossType === "ClassificationCrossEntropy1D") return new ClassificationCrossEntropy1D([], labal_count);
  if (lossType === "ClassificationCrossEntropy2D") return new ClassificationCrossEntropy2D([], labal_count);
  throw new Error(`Worker does not know loss type "${lossType}"`);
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
let inputOffsets: number[];
let labelOffsets: number[];
// running gradient accumulators, one Matrix per parameter (param order), local
// to this worker and zeroed at the start of every batch.
let accum: Matrix[];
let accumLayerOffset: number[]; // per layer: start index into accum

function setup(msg: InitMessage) {
  loss_fn = make_loss(msg.lossType, msg.labal_count);
  nn = NeuralNetwork.from_serialized(loss_fn, msg.layers);
  layout = msg.layout;
  layerParamCounts = msg.layerParamCounts;
  totalWeights = msg.totalWeights;

  weightsF64 = new Float64Array(msg.weightsSAB, 0, totalWeights);
  patchRegion = new Float64Array(msg.weightsSAB, msg.patchBaseFloat * 8, totalWeights);

  datasetF32 = new Float32Array(msg.datasetSAB);
  inputRegion = msg.inputRegion;
  labelRegion = msg.labelRegion;
  inputOffsets = msg.inputOffsets;
  labelOffsets = msg.labelOffsets;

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
      const view = Matrix.from_buffer(reg.rows, reg.cols, weightsF64.subarray(reg.offset, reg.offset + reg.rows * reg.cols));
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

    const pred = nn.forward(input);
    loss += loss_fn.compute_loss(label, pred.final);

    // get_updates returns one patch per layer, last layer first.
    const patches = nn.get_updates(label, pred);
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
