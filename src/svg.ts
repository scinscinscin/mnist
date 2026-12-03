import type { Description, Layer, NeuralNetwork } from "./network";
import { AveragePoolingLayer, ConvolutionalLayer, FlattenLayer, MaxPoolingLayer } from "./layers/convolutional";
import { FullyConnectedLayer } from "./layers/fully_connected";
import { SequentialFullyConnectedLayer } from "./layers/sequential";
import { LSTMLayer } from "./layers/lstm";
import { GRULayer } from "./layers/gru";
import { BiLSTMLayer } from "./layers/bilstm";
import { SelfAttentionLayer } from "./layers/attention/self_attention";
import { ResidualLayer } from "./layers/residual";
import { SeriesLayer } from "./layers/series";
import { LayerNormLayer } from "./layers/layernorm";

// geometry
const PAD = 24; // margin around the whole diagram
const TOP_MARGIN = 20; // headroom above the shape area, skip connections arch into it
const AREA_H = 140; // height of the shape area
const GAP = 56; // horizontal space between nodes, drawn as an arrow
const VEC_W = 44; // slot width of a vector / fully connected column
const BOX_W = 120; // slot width of an RNN / attention cell
const NORM_W = 72; // slot width of a layer-norm cell
const MAX_GRID = 130; // max side of a grid
const CELL_MAX = 18; // max cell size, so small grids don't balloon
const MAX_CELLS = 1000; // grids denser than this are drawn with a fine grid pattern
const MAX_STACK_CELLS = 2000; // stacked grids denser than this use the pattern too
const STACK_STEP = 7; // offset between stacked feature maps
const MAX_STACKS = 3; // only draw the front few channels of a stack
const MAX_NEURONS = 32; // longer vectors are drawn as a bar instead of circles

const LABEL_GAP = 18; // gap between the shape area and the title
const TITLE_Y_OFF = LABEL_GAP + 12; // title baseline below the shape area
const SIZE_Y_OFF = TITLE_Y_OFF + 17; // size baseline below the title
const TITLE_PAD = 16; // extra slot width so a label clears its shape and neighbours

// rough advance width of a title at the .title font (bold 13px sans-serif), so
// a slot can be sized to hold its label; uppercase and digits run wider
function title_width(s: string): number {
  let w = 0;
  for (const ch of s) {
    if (ch >= "A" && ch <= "Z") w += 9.6;
    else if (ch >= "0" && ch <= "9") w += 7.8;
    else w += 7.3;
  }
  return w;
}

type Shape =
  | { kind: "vector"; n: number }
  | { kind: "grid"; rows: number; cols: number; stacks: number }
  | { kind: "box"; loop: boolean }
  | { kind: "series"; n: number }
  | { kind: "residual"; inner: Shape }
  | { kind: "norm" };

type Node = {
  kind: "input" | "layer" | "output";
  title: string;
  size: string;
  layer: Layer | null;
  desc: Description; // shape of the data this node produces
};

const f = (n: number) => Number(n.toFixed(2));

// format a description the same way NeuralNetwork.describe prints dimensions
function format_size(d: Description) {
  return `${d.rows} x ${d.columns} x ${d.channels ?? 1}`;
}

function escape_xml(s: string) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

// Pick the drawing for a node: endpoints are drawn from the shape of the data
// they carry, layers from what they produce
function shape_of(node: Node): Shape {
  if (node.kind === "input" || node.kind === "output" || node.layer == null) return endpoint_shape(node.desc);
  const layer = node.layer;
  if (layer instanceof FullyConnectedLayer || layer instanceof SequentialFullyConnectedLayer)
    return { kind: "vector", n: layer.output };
  if (layer instanceof ConvolutionalLayer)
    return { kind: "grid", rows: node.desc.rows, cols: node.desc.columns, stacks: Math.min(MAX_STACKS, node.desc.channels ?? 1) };
  if (layer instanceof MaxPoolingLayer || layer instanceof AveragePoolingLayer)
    return { kind: "grid", rows: node.desc.rows, cols: node.desc.columns, stacks: 1 };
  if (layer instanceof FlattenLayer) return { kind: "vector", n: node.desc.columns };
  if (layer instanceof LSTMLayer || layer instanceof GRULayer || layer instanceof BiLSTMLayer) return { kind: "box", loop: true };
  if (layer instanceof SelfAttentionLayer) return { kind: "box", loop: false };
  if (layer instanceof LayerNormLayer) return { kind: "norm" };
  if (layer instanceof ResidualLayer)
    return { kind: "residual", inner: shape_of({ kind: "layer", title: "", size: "", layer: layer.internal_layer, desc: node.desc }) };
  if (layer instanceof SeriesLayer) return { kind: "series", n: layer.layers.length };
  return { kind: "box", loop: false };
}

// the shape of an endpoint's data: a stack for multi-channel, a column for a
// plain vector, a grid otherwise
function endpoint_shape(d: Description): Shape {
  const channels = d.channels ?? 1;
  if (channels > 1) return { kind: "grid", rows: d.rows, cols: d.columns, stacks: Math.min(MAX_STACKS, channels) };
  if (d.rows === 1) return { kind: "vector", n: d.columns };
  return { kind: "grid", rows: d.rows, cols: d.columns, stacks: 1 };
}

function shape_width(s: Shape): number {
  switch (s.kind) {
    case "vector":
      return VEC_W;
    case "grid": {
      const side = Math.min(MAX_GRID, Math.max(s.rows, s.cols) * CELL_MAX);
      return side + (s.stacks - 1) * STACK_STEP + 16;
    }
    case "box":
      return BOX_W;
    case "norm":
      return NORM_W;
    case "series":
      // a little wider per internal layer so the dividers don't crowd
      return BOX_W + Math.max(0, s.n - 1) * 10;
    case "residual":
      return shape_width(s.inner) + 28;
  }
}

function draw_vector(els: string[], x: number, y0: number, w: number, n: number, endpoint: boolean) {
  const cx = x + w / 2;
  const cls = endpoint ? "neuron-end" : "neuron";
  if (n <= MAX_NEURONS) {
    const top = y0 + 14;
    const span = AREA_H - 28;
    const spacing = n > 1 ? span / (n - 1) : 0;
    const r = n > 1 ? Math.min(5, spacing / 2 - 0.75) : 5;
    for (let i = 0; i < n; i++) els.push(`<circle class="${cls}" cx="${f(cx)}" cy="${f(top + i * spacing)}" r="${f(r)}"/>`);
  } else {
    // too many units to draw individually: a bar reads as "a long vector"
    els.push(`<rect class="${endpoint ? "bar-end" : "bar"}" x="${f(cx - 10)}" y="${y0 + 12}" width="20" height="${AREA_H - 24}" rx="8"/>`);
  }
}

function draw_grid(els: string[], x: number, y0: number, w: number, rows: number, cols: number, stacks: number, endpoint: boolean) {
  const side = Math.min(MAX_GRID, Math.max(rows, cols) * CELL_MAX);
  const cell = side / Math.max(rows, cols);
  const gw = cols * cell;
  const gh = rows * cell;
  // shift the front grid right/down so the stack stays centered in the slot
  const cx = x + w / 2 + ((stacks - 1) * STACK_STEP) / 2;
  const cy = y0 + AREA_H / 2 + ((stacks - 1) * STACK_STEP) / 2;
  const cell_class = endpoint ? "cell-end" : "cell";
  const pattern = endpoint ? "url(#finegrid-end)" : "url(#finegrid)";
  const fine = rows * cols > MAX_CELLS || stacks * rows * cols > MAX_STACK_CELLS;
  const inset = cell * 0.08;

  for (let d = stacks - 1; d >= 0; d--) {
    const gx = cx - gw / 2 - d * STACK_STEP;
    const gy = cy - gh / 2 - d * STACK_STEP;
    const depth_els: string[] = [];
    if (fine) {
      depth_els.push(`<rect x="${f(gx)}" y="${f(gy)}" width="${f(gw)}" height="${f(gh)}" rx="3" fill="${pattern}"/>`);
    } else {
      for (let r = 0; r < rows; r++)
        for (let c = 0; c < cols; c++)
          depth_els.push(
            `<rect class="${cell_class}" x="${f(gx + c * cell + inset)}" y="${f(gy + r * cell + inset)}" width="${f(cell - 2 * inset)}" height="${f(cell - 2 * inset)}"/>`,
          );
    }
    // back feature maps fade out so the stack reads as depth
    const opacity = d === 0 ? 1 : 0.55 - 0.25 * (d - 1);
    els.push(d === 0 ? depth_els.join("") : `<g opacity="${opacity}">${depth_els.join("")}</g>`);
  }
}

function draw_box(els: string[], x: number, y0: number, w: number, loop: boolean) {
  const bx = x + 8;
  const bw = w - 16;
  const by = y0 + 20;
  const bh = AREA_H - 40;
  els.push(`<rect class="box" x="${f(bx)}" y="${f(by)}" width="${f(bw)}" height="${f(bh)}" rx="10"/>`);
  if (loop) {
    // recurrence: an arrow arching from the left side of the cell over the top
    // back to the right side
    const lx1 = bx + 18;
    const lx2 = bx + bw - 18;
    els.push(
      `<path class="loop" d="M ${f(lx1)} ${f(by)} C ${f(lx1)} ${f(by - 16)}, ${f(lx2)} ${f(by - 16)}, ${f(lx2)} ${f(by)}" marker-end="url(#arrow)"/>`,
    );
  }
}

// A series of layers packed into one box, with a divider between each internal
// layer so the chain reads as a sequence.
function draw_series(els: string[], x: number, y0: number, w: number, n: number) {
  const bx = x + 8;
  const bw = w - 16;
  const by = y0 + 20;
  const bh = AREA_H - 40;
  els.push(`<rect class="box" x="${f(bx)}" y="${f(by)}" width="${f(bw)}" height="${f(bh)}" rx="10"/>`);
  if (n > 1) {
    const step = bw / n;
    for (let i = 1; i < n; i++) {
      const dx = bx + i * step;
      els.push(`<line class="divider" x1="${f(dx)}" y1="${f(by)}" x2="${f(dx)}" y2="${f(by + bh)}"/>`);
    }
  }
}

// A layer-norm cell: a box with a small bell-curve (normal distribution)
// glyph, so it reads as "centered and scaled" rather than a compute cell
function draw_norm(els: string[], x: number, y0: number, w: number) {
  const bx = x + 8;
  const bw = w - 16;
  const by = y0 + 20;
  const bh = AREA_H - 40;
  els.push(`<rect class="box" x="${f(bx)}" y="${f(by)}" width="${f(bw)}" height="${f(bh)}" rx="10"/>`);
  const cx = x + w / 2;
  const baseY = by + bh * 0.74;
  const peakY = by + bh * 0.3;
  const halfW = bw * 0.36;
  // bell curve: rise from the left base over the peak and back down, closed
  // along the base so it fills as a normal-distribution glyph
  els.push(
    `<path class="norm-curve" d="M ${f(cx - halfW)} ${f(baseY)} C ${f(cx - halfW)} ${f(peakY)}, ${f(cx + halfW)} ${f(peakY)}, ${f(cx + halfW)} ${f(baseY)} Z"/>`,
  );
  els.push(`<line class="norm-base" x1="${f(cx - halfW - 5)}" y1="${f(baseY)}" x2="${f(cx + halfW + 5)}" y2="${f(baseY)}"/>`);
}

function draw_shape(els: string[], s: Shape, x: number, y0: number, w: number, endpoint: boolean) {
  switch (s.kind) {
    case "vector":
      draw_vector(els, x, y0, w, s.n, endpoint);
      break;
    case "grid":
      draw_grid(els, x, y0, w, s.rows, s.cols, s.stacks, endpoint);
      break;
    case "box":
      draw_box(els, x, y0, w, s.loop);
      break;
    case "norm":
      draw_norm(els, x, y0, w);
      break;
    case "series":
      draw_series(els, x, y0, w, s.n);
      break;
    case "residual": {
      // the skip connection: from the input edge, over the top, to the output
      // edge, bypassing the internal layer
      const cy = y0 + AREA_H / 2;
      els.push(
        `<path class="skip" d="M ${f(x)} ${f(cy)} C ${f(x)} ${f(y0 - 6)}, ${f(x + w)} ${f(y0 - 6)}, ${f(x + w)} ${f(cy)}" marker-end="url(#arrow)"/>`,
      );
      draw_shape(els, s.inner, x + 14, y0, w - 28, false);
      break;
    }
  }
}

/**
 * Render a network as a standalone SVG architectural diagram: an Input node,
 * one node per layer, and an Output node, each drawn to reflect the shape of
 * the data (grids for spatial tensors, columns of neurons for fully connected
 * layers, cells with a recurrence arrow for RNNs, a skip arch for residual
 * layers, and a bell-curve cell for layer normalization). Each node is labeled
 * with the size of the data flowing into it, so
 * layer nodes show their input size and the Output node shows the network's
 * final output size. Sizes are computed by threading a Description through the
 * layers exactly like describe does, so every layer type is supported.
 */
export function to_svg(nn: NeuralNetwork, input: Description): string {
  const nodes: Node[] = [{ kind: "input", title: "Input", size: format_size(input), layer: null, desc: input }];
  let current = input;
  for (const layer of nn.layers) {
    const { next } = layer.describe(current);
    nodes.push({ kind: "layer", title: layer.type, size: format_size(current), layer, desc: next });
    current = next;
  }
  nodes.push({ kind: "output", title: "Output", size: format_size(current), layer: null, desc: current });

  const shapes = nodes.map(shape_of);
  const shape_widths = shapes.map(shape_width);
  // a slot must hold the wider of its shape and its label, so long layer names
  // never crowd their neighbours
  const widths = nodes.map((node, i) => Math.max(shape_widths[i], title_width(node.title) + TITLE_PAD));
  const total_width = PAD * 2 + widths.reduce((a, b) => a + b, 0) + GAP * (nodes.length - 1);
  const total_height = PAD + TOP_MARGIN + AREA_H + SIZE_Y_OFF + 10;

  const els: string[] = [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${total_width}" height="${total_height}" viewBox="0 0 ${total_width} ${total_height}">`,
    `<defs>
<marker id="arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L8 4 L0 8 Z" fill="#6b7280"/></marker>
<pattern id="finegrid" width="6" height="6" patternUnits="userSpaceOnUse"><rect width="6" height="6" fill="#c7d2fe"/><path d="M6 0H0V6" fill="none" stroke="#818cf8"/></pattern>
<pattern id="finegrid-end" width="6" height="6" patternUnits="userSpaceOnUse"><rect width="6" height="6" fill="#a7f3d0"/><path d="M6 0H0V6" fill="none" stroke="#34d399"/></pattern>
<style>
.title { font: bold 13px sans-serif; fill: #1f2937; text-anchor: middle; }
.size { font: 11px sans-serif; fill: #6b7280; text-anchor: middle; }
.arrow, .loop, .skip { stroke: #6b7280; stroke-width: 1.5; fill: none; }
.skip { stroke-dasharray: 5 4; }
.neuron { fill: #6366f1; }
.neuron-end { fill: #10b981; }
.cell { fill: #818cf8; }
.cell-end { fill: #34d399; }
.bar { fill: #c7d2fe; stroke: #6366f1; stroke-width: 1; }
.bar-end { fill: #a7f3d0; stroke: #10b981; stroke-width: 1; }
.box { fill: #eef2ff; stroke: #6366f1; stroke-width: 1.5; }
.divider { stroke: #a5b4fc; stroke-width: 1; }
.norm-curve { fill: #c7d2fe; stroke: #6366f1; stroke-width: 1.5; }
.norm-base { stroke: #6366f1; stroke-width: 1.5; }
</style>
</defs>`,
  ];

  const y0 = PAD + TOP_MARGIN;
  const cy = y0 + AREA_H / 2;
  let x = PAD;
  let prev_right: number | null = null;
  for (let i = 0; i < nodes.length; i++) {
    const node = nodes[i];
    const w = widths[i];
    // the shape keeps its natural width and is centred in the slot, so a wide
    // label doesn't stretch the drawing
    const sw = shape_widths[i];
    const shape_x = x + (w - sw) / 2;

    if (prev_right != null)
      els.push(`<line class="arrow" x1="${f(prev_right + 2)}" y1="${f(cy)}" x2="${f(x - 2)}" y2="${f(cy)}" marker-end="url(#arrow)"/>`);

    draw_shape(els, shapes[i], shape_x, y0, sw, node.kind !== "layer");

    const cx = x + w / 2;
    els.push(`<text class="title" x="${f(cx)}" y="${f(y0 + AREA_H + TITLE_Y_OFF)}">${escape_xml(node.title)}</text>`);
    els.push(`<text class="size" x="${f(cx)}" y="${f(y0 + AREA_H + SIZE_Y_OFF)}">${escape_xml(node.size)}</text>`);

    prev_right = x + w;
    x += w + GAP;
  }

  els.push("</svg>");
  return els.join("\n");
}
