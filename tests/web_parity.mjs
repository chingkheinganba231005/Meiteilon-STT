// Run by tests/test_web.py: the browser code against what Python computed.
//   node tests/web_parity.mjs lm.bin.gz fixture.json
import fs from "node:fs";
import zlib from "node:zlib";
import { CharLM } from "../web/lm.js";
import { BeamDecoder, greedy } from "../web/ctc.js";
import { normalize, chunkBounds } from "../web/signal.js";

const [lmPath, fixturePath] = process.argv.slice(2);
const fx = JSON.parse(fs.readFileSync(fixturePath, "utf8"));
const lm = new CharLM(new Uint8Array(zlib.gunzipSync(fs.readFileSync(lmPath))));
const fail = [];

for (const [history, next, expected] of fx.logp) {
  const got = lm.logp(history, next);
  if (Math.abs(got - expected) > 2e-3) fail.push(`logp(${JSON.stringify(history)}, ${JSON.stringify(next)}) = ${got}, Python ${expected}`);
}
const dec = new BeamDecoder(lm, fx.decoder);
fx.clips.forEach((c, i) => {
  const lp = Float32Array.from(c.lp);
  if (greedy(lp, c.frames) !== c.greedy) fail.push(`clip ${i}: greedy ${greedy(lp, c.frames)} != ${c.greedy}`);
  const beam = dec.decode(lp, c.frames);
  if (beam !== c.beam) fail.push(`clip ${i}: beam ${beam} != ${c.beam}`);
});

// signal handling
const x = Float32Array.from({ length: 16000 * 3 }, (_, i) => Math.sin(i / 50) * 0.3 + 0.1);
const z = normalize(x);
const mean = z.reduce((a, v) => a + v, 0) / z.length, vari = z.reduce((a, v) => a + (v - mean) ** 2, 0) / z.length;
if (Math.abs(mean) > 1e-4 || Math.abs(vari - 1) > 1e-3) fail.push(`normalize: mean ${mean}, variance ${vari}`);
if (JSON.stringify(chunkBounds(x)) !== JSON.stringify([[0, x.length]])) fail.push("a 3 s clip must stay in one piece");
const long = Float32Array.from({ length: 16000 * 75 }, (_, i) => (i % 16000 < 800 ? 0.001 : 0.3) * Math.sin(i / 7));
const b = chunkBounds(long);
let ok = b[0][0] === 0 && b[b.length - 1][1] === long.length;
for (let i = 0; i < b.length; i++) {
  if (i && b[i][0] !== b[i - 1][1]) ok = false;
  if (b[i][1] - b[i][0] > 28 * 16000 || b[i][1] <= b[i][0]) ok = false;
}
if (!ok || b.length < 3) fail.push("chunkBounds of 75 s: " + JSON.stringify(b));
// a cut falls in a quiet stretch (the first 50 ms of every second is nearly silent)
for (const [, e] of b.slice(0, -1)) if (e % 16000 > 1200) fail.push(`cut at ${e / 16000} s is not in a pause`);

if (fail.length) { console.error(fail.join("\n")); process.exit(1); }
console.log(`ok: ${fx.logp.length} LM scores, ${fx.clips.length} clips, ${b.length} pieces`);
