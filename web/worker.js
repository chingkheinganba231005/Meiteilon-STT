// Runs the recognizer off the page's main thread: downloads the model once (kept in the browser's
// Cache Storage), starts ONNX Runtime Web on the CPU (WebAssembly), turns 16 kHz audio into
// log-probabilities with the int8 model, then decodes them (beam search with the language model).
//
// messages in:  {type: "load", threads}, {type: "cached"}, {type: "transcribe", id, samples}, {type: "cancel", id}
// messages out: {type: "progress", phase, ...}, {type: "ready"}, {type: "result", id, text, ...},
//               {type: "error", id?, message}, {type: "cached", cached}

import { CharLM } from "./lm.js";
import { BeamDecoder, greedy, TOKENS } from "./ctc.js";
import { normalize, chunkBounds } from "./signal.js";

const CACHE = "meiteilon-stt-model-v1";
const RATE = 16000, V = TOKENS.length;

let site, meta, session, ort, decoder, loading, tail = Promise.resolve(), threads = 1;
const cancelled = new Set();
const post = (msg, transfer) => self.postMessage(msg, transfer || []);

async function siteConfig() {
  if (!site) {
    site = await (await fetch("./site.json", { cache: "no-cache" })).json();
    if (!site.model.endsWith("/")) site.model += "/";
  }
  return site;
}

async function metaJson() {
  if (!meta) meta = await (await fetch((await siteConfig()).model + "meta.json")).json();
  return meta;
}

async function hex(bytes) {
  const d = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(d, b => b.toString(16).padStart(2, "0")).join("");
}

// The bytes of one file: from the cache, else downloaded (with progress) and checked against meta.json.
async function fileBytes(name, onBytes) {
  const s = await siteConfig(), m = await metaJson();
  const url = s.model + name, info = m.files[name];
  const cache = self.caches ? await caches.open(CACHE).catch(() => null) : null;
  const hit = cache && await cache.match(url);
  if (hit) {
    const bytes = new Uint8Array(await hit.arrayBuffer());
    if (bytes.length === info.bytes) { onBytes(bytes.length); return bytes; }
    await cache.delete(url);
  }
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Couldn’t download the recognizer (${r.status}). Check your connection and try again.`);
  const bytes = new Uint8Array(info.bytes);
  const reader = r.body.getReader();
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (got + value.length > bytes.length) throw new Error("The download was larger than expected.");
    bytes.set(value, got);
    got += value.length;
    onBytes(got);
  }
  // Hashing a file of a gigabyte would double its memory, so only the small files are hashed; every
  // file's length is checked.
  if (got !== info.bytes || (info.bytes < 64e6 && (await hex(bytes)) !== info.sha256)) {
    throw new Error("The download was incomplete. Please try again.");
  }
  if (cache) await cache.put(url, new Response(bytes)).catch(() => {});   // full storage: download again next time
  return bytes;
}

async function gunzip(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

async function allCached() {
  try {
    const s = await siteConfig(), m = await metaJson();
    const cache = await caches.open(CACHE);
    for (const name of Object.keys(m.files)) if (!(await cache.match(s.model + name))) return false;
    return true;
  } catch { return false; }
}

async function load() {
  const s = await siteConfig(), m = await metaJson();
  const total = Object.values(m.files).reduce((a, f) => a + f.bytes, 0);
  const done = {};
  const progress = () => post({ type: "progress", phase: "download", loaded: Object.values(done).reduce((a, b) => a + b, 0), total });
  const names = Object.keys(m.files);
  const files = {};
  for (const name of names) files[name] = await fileBytes(name, n => { done[name] = n; progress(); });
  post({ type: "progress", phase: "init" });
  ort = await import(s.ort);
  // The page chooses: several threads need cross-origin isolation, and iPhones and iPads fail with them.
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, threads) : 1;
  let model = files["model.int8.onnx"];
  session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  model = null; files["model.int8.onnx"] = null;
  const d = m.decoder;
  decoder = d && d.lm ? new BeamDecoder(new CharLM(await gunzip(files[d.lm])), { alpha: d.alpha, beta: d.beta, beam: d.beam }) : null;
  return { threads: ort.env.wasm.numThreads, lm: !!decoder };
}

async function transcribe({ id, samples }) {
  if (!loading) loading = load();
  await loading;
  post({ type: "ready", threads: ort.env.wasm.numThreads, lm: !!decoder });
  const t0 = performance.now();
  const bounds = chunkBounds(samples);
  const parts = [];
  let frames = 0;
  for (let k = 0; k < bounds.length; k++) {
    if (cancelled.has(id)) throw new DOMException("cancelled", "AbortError");
    post({ type: "progress", phase: "listen", id, fraction: k / bounds.length, piece: k + 1, pieces: bounds.length });
    await new Promise(r => setTimeout(r, 0));          // let the progress message out before the heavy call
    const piece = normalize(samples.subarray(bounds[k][0], bounds[k][1]));
    const out = await session.run({ audio: new ort.Tensor("float32", piece, [1, piece.length]) });
    const lp = out.logp;
    parts.push(new Float32Array(lp.data));
    frames += lp.dims[1];
    lp.dispose?.();
  }
  const all = new Float32Array(frames * V);
  let o = 0;
  for (const p of parts) { all.set(p, o); o += p.length; }
  const t1 = performance.now();
  post({ type: "progress", phase: "decode", id, fraction: 0 });
  await new Promise(r => setTimeout(r, 0));
  const text = decoder
    ? decoder.decode(all, frames, V, f => { if (cancelled.has(id)) throw new DOMException("cancelled", "AbortError"); })
    : greedy(all, frames, V);
  post({ type: "result", id, text, seconds: samples.length / RATE, listenMs: t1 - t0, decodeMs: performance.now() - t1,
         greedy: decoder ? greedy(all, frames, V) : text });
}

self.onmessage = ({ data }) => {
  if (data.threads && !loading) threads = data.threads;
  if (data.type === "cancel") { cancelled.add(data.id); return; }
  if (data.type === "cached") { allCached().then(cached => post({ type: "cached", cached })); return; }
  if (data.type === "load") {
    if (!loading) loading = load();
    loading.then(info => post({ type: "ready", ...info }), e => { loading = null; post({ type: "error", message: e.message || String(e) }); });
    return;
  }
  if (data.type === "transcribe") {
    tail = tail.then(() => transcribe(data)).catch(e => {
      if (e?.name === "AbortError") post({ type: "error", id: data.id, cancelled: true, message: "Cancelled." });
      else { loading = loading && session ? loading : null; post({ type: "error", id: data.id, message: e.message || String(e) }); }
    });
  }
};
