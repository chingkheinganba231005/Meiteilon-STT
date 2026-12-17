// Reads the character language model written by meiteilon_stt/web_lm.py and scores it exactly as
// meiteilon_stt/lm.py does (the back-off form of the interpolated Kneser-Ney model).

const MAGIC = "MLM1";

function readTable(bytes, pos) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const n = view.getUint32(pos, true);
  pos += 4;
  const keys = new Float64Array(n);          // keys are below 2**48: exact in a double
  let prev = 0;
  for (let i = 0; i < n; i++) {
    let d = 0, mul = 1, b;
    do { b = bytes[pos++]; d += (b & 0x7f) * mul; mul *= 128; } while (b & 0x80);
    prev += d;
    keys[i] = prev;
  }
  const q = new Uint16Array(n);
  for (let i = 0; i < n; i++) q[i] = view.getUint16(pos + 2 * i, true);
  return { table: { keys, q }, pos: pos + 2 * n };
}

function find(t, key) {
  let lo = 0, hi = t.keys.length - 1;
  const k = t.keys;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1, v = k[mid];
    if (v === key) return mid;
    if (v < key) lo = mid + 1; else hi = mid - 1;
  }
  return -1;
}

export class CharLM {
  // bytes: the file after gunzip
  constructor(bytes) {
    if (new TextDecoder().decode(bytes.subarray(0, 4)) !== MAGIC) throw new Error("not a language model file");
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const hl = view.getUint32(4, true);
    const head = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + hl)));
    this.order = head.order;
    this.symbols = head.symbols;                // [<s>, </s>, ...characters]
    this.quant = head.quant;
    this.unk = -Math.log(head.vocab_size + 1);  // k = 0: 1 / (vocab + 1)
    this.id = new Map(this.symbols.map((c, i) => [c, i]));
    this.stored = [null];
    this.gamma = [null];
    let pos = 8 + hl;
    for (let k = 1; k <= this.order; k++) {
      let r = readTable(bytes, pos); this.stored.push(r.table); pos = r.pos;
      r = readTable(bytes, pos); this.gamma.push(r.table); pos = r.pos;
    }
    this.cache = new Map();
  }

  // Natural log of P(next | the last order-1 symbols of `history`), `history` a string; `next` a
  // character or "</s>". Unknown characters count as the unseen word.
  logp(history, next) {
    const n = this.order - 1;
    const h = new Array(n);
    const hist = Array.from(history.slice(-n));
    const pad = n - hist.length;
    for (let i = 0; i < pad; i++) h[i] = 0;                       // <s>
    for (let i = 0; i < hist.length; i++) h[pad + i] = this.id.get(hist[i]) ?? -1;
    const w = this.id.get(next) ?? -1;
    const ck = h.join(",") + "|" + w;
    let v = this.cache.get(ck);
    if (v !== undefined) return v;
    v = this.compute(h, w);
    if (this.cache.size > 400000) this.cache.clear();
    this.cache.set(ck, v);
    return v;
  }

  compute(h, w) {
    let acc = 0;
    for (let k = this.order; k >= 1; k--) {
      let ctx = 0, ok = true;
      for (let i = h.length - (k - 1); i < h.length; i++) {
        if (h[i] < 0) { ok = false; break; }
        ctx = ctx * 64 + h[i];
      }
      if (!ok) continue;                                          // unknown symbol in the context: not seen at this order
      // A symbol the model never saw has nothing stored, but still pays the back-off weight of every
      // context that was seen (as NGram does).
      const i = w >= 0 ? find(this.stored[k], ctx * 64 + w) : -1;
      if (i >= 0) return acc - this.stored[k].q[i] / this.quant;
      const g = find(this.gamma[k], ctx);
      if (g >= 0) acc -= this.gamma[k].q[g] / this.quant;
    }
    return acc + this.unk;
  }
}

export async function loadLM(url, onBytes = () => {}) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`language model: HTTP ${r.status}`);
  const total = +r.headers.get("content-length") || 0;
  const chunks = [];
  let got = 0;
  const reader = r.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length; onBytes(got, total);
  }
  const raw = new Blob(chunks);
  const bytes = new Uint8Array(await new Response(raw.stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
  return new CharLM(bytes);
}
