// CTC decoding, a line-for-line port of meiteilon_stt/decode.py for the character language model:
// greedy, or prefix beam search with  log P_ctc + alpha * log P_lm + beta * (number of characters).

const LETTERS = [];
for (let c = 0xabc0; c < 0xabeb; c++) LETTERS.push(String.fromCharCode(c));
LETTERS.push("\uabec", "\uabed");
const DIGITS = [];
for (let c = 0xabf0; c < 0xabfa; c++) DIGITS.push(String.fromCharCode(c));
export const TOKENS = ["<blank>", " ", ...LETTERS, ...DIGITS];      // 57 output symbols
const SPACE = 1, NEG = -1e30;

const lse = (a, b) => {
  if (a < b) { const t = a; a = b; b = t; }
  return b <= NEG ? a : a + Math.log1p(Math.exp(b - a));
};

const tidy = s => s.split(/\s+/).filter(Boolean).join(" ");

export function greedy(lp, frames, V = TOKENS.length) {
  let out = "", prev = -1;
  for (let t = 0; t < frames; t++) {
    let best = 0, bv = -Infinity;
    for (let c = 0; c < V; c++) { const v = lp[t * V + c]; if (v > bv) { bv = v; best = c; } }
    if (best !== prev && best !== 0) out += TOKENS[best];
    prev = best;
  }
  return tidy(out);
}

export class BeamDecoder {
  constructor(lm, { alpha = 0.35, beta = 0, beam = 32, prune = 10, maxTokens = 8 } = {}) {
    Object.assign(this, { lm, alpha, beta, beam, prune, maxTokens });
  }

  score(e) { return lse(e.pb, e.pnb) + this.alpha * e.lm + this.beta * e.n; }

  // lp: Float32Array (frames * V), log-softmax output of the recognizer
  decode(lp, frames, V = TOKENS.length, onProgress = null) {
    const lm = this.lm, ctx = lm.order - 1;
    let beams = new Map([["", { pb: 0, pnb: NEG, lm: 0, n: 0, partial: false, last: -1 }]]);
    for (let t = 0; t < frames; t++) {
      const row = lp.subarray(t * V, (t + 1) * V);
      const order = Array.from({ length: V }, (_, i) => i).sort((a, b) => row[b] - row[a] || a - b);
      const top = order.slice(0, this.maxTokens);
      const cands = top.filter(i => row[i] >= row[top[0]] - this.prune);
      if (!cands.includes(0)) cands.push(0);
      const nxt = new Map();
      const add = (key, pb, pnb, lmv, n, partial, last) => {
        const e = nxt.get(key);
        if (!e) nxt.set(key, { pb, pnb, lm: lmv, n, partial, last });
        else { e.pb = lse(e.pb, pb); e.pnb = lse(e.pnb, pnb); }
      };
      for (const [text, e] of beams) {
        const tot = lse(e.pb, e.pnb);
        for (const c of cands) {
          const p = row[c];
          if (c === 0) { add(text, tot + p, NEG, e.lm, e.n, e.partial, e.last); continue; }
          let base;
          if (c === e.last) {
            add(text, NEG, e.pnb + p, e.lm, e.n, e.partial, e.last);
            if (e.pb <= NEG) continue;
            base = e.pb;
          } else base = tot;
          const ch = TOKENS[c];
          if (c === SPACE) {
            if (!e.partial) { add(text, NEG, base + p, e.lm, e.n, e.partial, c); continue; }
            add(text + ch, NEG, base + p, e.lm + lm.logp(text.slice(-ctx), ch), e.n + 1, false, c);
          } else {
            add(text + ch, NEG, base + p, e.lm + lm.logp(text.slice(-ctx), ch), e.n + 1, true, c);
          }
        }
      }
      beams = new Map([...nxt].sort((a, b) => this.score(b[1]) - this.score(a[1])).slice(0, this.beam));
      if (onProgress && t % 25 === 0) onProgress(t / frames);
    }
    let best = "", bs = NEG;
    for (const [text, e] of beams) {
      const l = e.lm + lm.logp(text.trimEnd().slice(-ctx), "</s>");
      const s = lse(e.pb, e.pnb) + this.alpha * l + this.beta * e.n;
      if (s > bs) { best = text; bs = s; }
    }
    return tidy(best);
  }
}
