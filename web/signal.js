// Signal handling for the recognizer, free of browser APIs (so the tests can run it in Node).

const RATE = 16000;
const CHUNK = 20 * RATE;                  // audio longer than 28 s goes through the model in pieces of up to 20 s
const MAX_ONE = 28 * RATE;

// What the model was trained on: each clip scaled to zero mean and unit variance
// (meiteilon_stt.data.dataset.normalize_wave).
export function normalize(x) {
  let m = 0;
  for (let i = 0; i < x.length; i++) m += x[i];
  m /= x.length;
  let v = 0;
  for (let i = 0; i < x.length; i++) v += (x[i] - m) ** 2;
  const sd = Math.sqrt(v / x.length + 1e-7);
  const out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) out[i] = (x[i] - m) / sd;
  return out;
}

// Pieces of up to 20 s, cut where the audio is quietest within the last 8 s of each piece.
export function chunkBounds(x) {
  if (x.length <= MAX_ONE) return [[0, x.length]];
  const win = RATE / 20, bounds = [];
  let start = 0;
  while (x.length - start > MAX_ONE) {
    const lo = start + CHUNK - 8 * RATE, hi = start + CHUNK;
    let best = hi, bestE = Infinity;
    for (let p = lo; p + win <= hi; p += win) {
      let e = 0;
      for (let i = p; i < p + win; i++) e += x[i] * x[i];
      if (e < bestE) { bestE = e; best = p + (win >> 1); }
    }
    bounds.push([start, best]);
    start = best;
  }
  bounds.push([start, x.length]);
  return bounds;
}
