import { toSamples, Recorder, MAX_SECONDS } from "./audio.js";

const el = id => document.getElementById(id);
const worker = new Worker("worker.js", { type: "module" });
const MB = n => Math.round(n / 1e6);
const GB = n => (n / 1e9).toFixed(1);
let rec = null, busy = false, jobId = 0, toastTimer, examples = [], loaded = false, cachedKnown = null;
const waiting = new Map();

function status(text = "", error = false) {
  el("status").textContent = text;
  el("status").classList.toggle("error", error);
}
function bar(fraction) {
  el("bar").hidden = fraction == null;
  if (fraction != null) el("bar").value = fraction;
}
function toast(s) {
  clearTimeout(toastTimer);
  el("toast").hidden = false;
  el("toast").textContent = s;
  toastTimer = setTimeout(() => el("toast").hidden = true, 2400);
}
const stamp = x => Math.floor(x / 60) + ":" + String(Math.floor(x % 60)).padStart(2, "0");

function lock(on) {
  busy = on;
  el("rec").disabled = on && !rec;
  el("file").disabled = on;
  el("pick").style.opacity = on ? ".4" : "";
  el("examples").disabled = on;
}

// ---- the worker ---------------------------------------------------------------------------------
worker.onmessage = ({ data }) => {
  if (data.type === "cached") { cachedKnown = data.cached; waiting.get("cached")?.(data.cached); return; }
  if (data.type === "ready") { loaded = true; return; }
  if (data.type === "progress") {
    if (data.phase === "download") {
      bar(data.loaded / data.total);
      status(`Downloading the recognizer… ${MB(data.loaded)} of ${MB(data.total)} MB`);
    } else if (data.phase === "init") {
      bar(null);
      status("Starting the recognizer… this takes a moment");
    } else if (data.phase === "listen") {
      bar(data.fraction);
      status(data.pieces > 1 ? `Listening… part ${data.piece} of ${data.pieces}` : "Listening…");
    } else if (data.phase === "decode") {
      bar(null);
      status("Writing it out…");
    }
    return;
  }
  const job = data.id != null ? waiting.get(data.id) : null;
  if (data.type === "result" && job) { waiting.delete(data.id); job.resolve(data); }
  else if (data.type === "error") {
    if (job) { waiting.delete(data.id); job.reject(Object.assign(Error(data.message), { cancelled: data.cancelled })); }
    else { fail(data.message); }
  }
};
worker.onerror = () => fail("The recognizer could not start in this browser. Try a recent Chrome, Edge or Firefox on a computer.");

function isCached() {
  if (cachedKnown !== null) return Promise.resolve(cachedKnown);
  return new Promise(resolve => {
    waiting.set("cached", resolve);
    worker.postMessage({ type: "cached" });
    setTimeout(() => resolve(false), 3000);
  });
}

function confirmDownload() {
  return new Promise(resolve => {
    const d = el("confirm");
    const done = v => { d.close(); resolve(v); };
    el("yes").onclick = () => done(true);
    el("no").onclick = () => done(false);
    d.oncancel = () => resolve(false);
    d.showModal();
  });
}

function transcribe(samples) {
  return new Promise((resolve, reject) => {
    const id = ++jobId;
    waiting.set(id, { resolve, reject });
    worker.postMessage({ type: "transcribe", id, samples }, [samples.buffer]);
  });
}

function fail(message) {
  bar(null);
  status(message, true);
  lock(false);
  setRecButton(false);
}

// ---- the audio the recognizer heard, kept so it can be played again --------------------------------
let clipUrl = null;
function wavBlob(samples, rate = 16000) {
  const n = samples.length, buf = new ArrayBuffer(44 + 2 * n), v = new DataView(buf);
  const text = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  text(0, "RIFF"); v.setUint32(4, 36 + 2 * n, true); text(8, "WAVE"); text(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, 2 * rate, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  text(36, "data"); v.setUint32(40, 2 * n, true);
  for (let i = 0; i < n; i++) v.setInt16(44 + 2 * i, Math.max(-1, Math.min(1, samples[i])) * 32767, true);
  return new Blob([buf], { type: "audio/wav" });
}
function keepClip(samples) {
  const clip = el("clip");
  clip.pause();
  if (clipUrl) URL.revokeObjectURL(clipUrl);
  clipUrl = URL.createObjectURL(wavBlob(samples));
  clip.src = clipUrl;
}

// ---- showing a result ---------------------------------------------------------------------------
function show(res, reference) {
  el("resultPanel").hidden = false;
  el("result").textContent = res.text;
  const total = (res.listenMs + res.decodeMs) / 1000;
  el("note").textContent = `${res.seconds.toFixed(1)} s of audio, transcribed in ${total.toFixed(1)} s`
    + (res.greedy !== res.text ? " · with the language model" : "");
  el("reference").hidden = !reference;
  if (reference) el("referenceText").textContent = reference;
  el("copy").disabled = !res.text;
}

async function run(getSamples, reference = null) {
  lock(true);
  el("resultPanel").hidden = true;
  try {
    status("Reading the audio…");
    const samples = await getSamples();
    if (samples.length / 16000 > MAX_SECONDS) throw new Error(`That audio is ${stamp(samples.length / 16000)} long. Please use up to ${stamp(MAX_SECONDS)}.`);
    if (samples.length < 1600) throw new Error("That audio is too short.");
    keepClip(samples);            // before the samples go to the worker (which takes them over)
    if (!loaded && !(await isCached())) {
      el("confirmSize").textContent = GB(siteMB * 1e6) + " GB";
      if (!(await confirmDownload())) { status(""); lock(false); return; }
    }
    const res = await transcribe(samples);
    bar(null);
    status("");
    show(res, reference);
  } catch (e) {
    if (e.cancelled) status("");
    else fail(e.message || String(e));
  } finally {
    bar(null);
    lock(false);
  }
}

// ---- recording ----------------------------------------------------------------------------------
function setRecButton(recording) {
  const b = el("rec");
  b.classList.toggle("recording", recording);
  b.querySelector("use").setAttribute("href", recording ? "#stop" : "#mic");
  b.querySelector("span").textContent = recording ? "Stop" : "Record";
  el("meter").hidden = !recording;
  b.disabled = false;
}

async function toggleRecord() {
  if (rec) {
    const r = rec; rec = null;
    setRecButton(false);
    const blob = await r.stop();
    run(() => toSamples(blob));
    return;
  }
  if (busy) return;
  try {
    status("");
    rec = await Recorder.start((level, secs) => {
      el("level").style.width = Math.round(level * 100) + "%";
      el("clock").textContent = stamp(secs);
      if (secs >= MAX_SECONDS && rec) toggleRecord();
    });
    setRecButton(true);
    lock(true);
    el("rec").disabled = false;
    el("file").disabled = true;
  } catch (e) {
    status(e.message, true);
    // Inside the Hugging Face page the recognizer is an embedded frame, where some browsers refuse the
    // microphone without asking; on its own the page can ask directly.
    if (e.blocked && window.top !== window.self) {
      const a = document.createElement("a");
      a.href = location.href; a.target = "_blank"; a.rel = "noopener"; a.textContent = "Open in its own tab";
      el("status").append(" ", a);
    }
  }
}
el("rec").onclick = toggleRecord;
el("file").onchange = e => {
  const f = e.target.files[0];
  e.target.value = "";
  if (f) run(() => toSamples(f));
};
el("pick").onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); el("file").click(); } };

// ---- examples and dialogs -----------------------------------------------------------------------
const player = el("player");
const SCENARIO = { Conversation: "Conversation", Extempore: "Spontaneous speech", Read: "Read aloud" };
let previewing = null;            // the example row whose clip is playing in the sheet
function stopPreview() {
  player.pause();
  if (previewing) previewing.querySelector(".listen use").setAttribute("href", "#play");
  previewing = null;
}
player.onended = stopPreview;
async function loadExamples() {
  try { examples = await (await fetch("examples.json")).json(); } catch { examples = []; }
  el("options").replaceChildren(...examples.map(ex => {
    const row = document.createElement("div");
    row.className = "row";
    const name = `${SCENARIO[ex.scenario] || ex.scenario}, ${ex.gender === "Female" ? "woman" : "man"}`;
    row.innerHTML = `<button class="listen" aria-label="Listen to ${name}"><svg><use href="#play"/></svg></button>`
      + `<button class="go"><span class="txt"><span>${name}</span><small>${ex.seconds} s</small></span><span class="cta">Transcribe</span></button>`;
    // Listen only: play or stop the clip here, without sending it to the recognizer.
    row.querySelector(".listen").onclick = () => {
      if (previewing === row) { stopPreview(); return; }
      stopPreview();
      player.src = ex.file;
      player.currentTime = 0;
      player.play().then(() => {
        previewing = row;
        row.querySelector(".listen use").setAttribute("href", "#pause");
      }).catch(() => {});
    };
    // Transcribe: no sound; the clip can be played afterwards under the transcript.
    row.querySelector(".go").onclick = () => {
      stopPreview();
      el("sheet").close();
      run(async () => toSamples(await (await fetch(ex.file)).blob()), ex.reference);
    };
    return row;
  }));
  el("examples").hidden = !examples.length;
}
el("sheet").addEventListener("close", stopPreview);
el("clip").onplay = stopPreview;
el("examples").onclick = () => el("sheet").showModal();
el("close").onclick = () => el("sheet").close();
el("about").onclick = () => el("about-sheet").showModal();
el("closeAbout").onclick = () => el("about-sheet").close();
for (const d of document.querySelectorAll("dialog")) d.addEventListener("click", e => { if (e.target === d && d.id !== "confirm") d.close(); });
el("copy").onclick = async () => {
  try { await navigator.clipboard.writeText(el("result").textContent); toast("Copied"); }
  catch { toast("Select the text and copy it"); }
};

let siteMB = 1100;
fetch("site.json", { cache: "no-cache" }).then(r => r.json()).then(s => {
  siteMB = s.model_mb || siteMB;
  el("modelSize").textContent = siteMB >= 1000 ? GB(siteMB * 1e6) + " GB" : siteMB + " MB";
}).catch(() => {});
worker.postMessage({ type: "cached" });
loadExamples();
if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") el("rec").hidden = true;
