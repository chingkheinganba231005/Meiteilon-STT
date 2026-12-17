import { toSamples, Recorder, MAX_SECONDS, isApple } from "./audio.js";

const el = id => document.getElementById(id);
const MB = n => Math.round(n / 1e6);
const GB = n => (n / 1e9).toFixed(1);
let rec = null, busy = false, jobId = 0, toastTimer, examples = [], loaded = false;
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
  el("clear").disabled = on;
}

// ---- the worker ---------------------------------------------------------------------------------
// The recognizer starts downloading (or loading from the browser's cache) as soon as the page opens.
// Several threads are faster, but need cross-origin isolation, and iPhones and iPads fail with them on a
// model this large, so those get one. If anything fails with several threads, the page starts again
// with one.
let worker = null, threads = 1;
const wantThreads = () => (isApple() || !self.crossOriginIsolated) ? 1 : Math.min(4, navigator.hardwareConcurrency || 1);

function dropJobs(message) {           // jobs the old worker will never answer
  for (const [id, job] of waiting) if (typeof id === "number") { waiting.delete(id); job.reject(Object.assign(Error(message), { worker: true })); }
}

function startWorker(n) {
  worker?.terminate();
  dropJobs("the recognizer was restarted");
  threads = n;
  loaded = false;
  worker = new Worker("worker.js", { type: "module" });
  worker.onmessage = onWorker;
  worker.onerror = e => {
    e.preventDefault?.();
    if (threads > 1) startWorker(1);
    else { dropJobs("it could not start"); fail("The recognizer could not start in this browser. Try a recent Chrome, Edge, Firefox or Safari."); }
  };
  worker.postMessage({ type: "load", threads });
}

function onWorker({ data }) {
  if (data.type === "ready") {
    if (!loaded && !busy) { bar(null); status("The recognizer is ready."); }
    loaded = true;
    return;
  }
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
    if (job) { waiting.delete(data.id); job.reject(Object.assign(Error(data.message), { cancelled: data.cancelled, worker: true })); }
    else if (threads > 1) startWorker(1);                  // the load failed with several threads: try one
    else if (!busy) fail(explain(data.message));
  }
}

const explain = m => `Something went wrong in the recognizer (${m}). Reload the page to try again`
  + (isApple() ? "; close other tabs first, since it needs a lot of memory." : ".");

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

// Take the transcript and the recording off the screen (and free the audio).
function clearResult() {
  const clip = el("clip");
  clip.pause();
  clip.removeAttribute("src");
  clip.load();
  if (clipUrl) { URL.revokeObjectURL(clipUrl); clipUrl = null; }
  el("resultPanel").hidden = true;
  el("result").textContent = "";
  el("note").textContent = "";
  el("referenceText").textContent = "";
  el("reference").hidden = true;
  status("");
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
    if (!loaded) status("Waiting for the recognizer to finish loading…");
    const copy = samples.slice(), used = threads;
    let res;
    try { res = await transcribe(samples); }
    catch (e) {
      if (e.cancelled || used === 1) throw e;
      if (threads > 1) startWorker(1);                       // failed with several threads: once more with one
      res = await transcribe(copy);
    }
    bar(null);
    status("");
    show(res, reference);
  } catch (e) {
    if (e.cancelled) status("");
    else fail(e.worker ? explain(e.message) : e.message || String(e));
  } finally {
    bar(null);
    lock(false);
  }
}

// ---- recording ----------------------------------------------------------------------------------
function setRecButton(recording) {
  const b = el("rec");
  b.classList.toggle("recording", recording);
  b.querySelector("use").setAttribute("href", recording ? "#i-stop" : "#i-mic");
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
  if (previewing) previewing.querySelector(".listen use").setAttribute("href", "#i-play");
  previewing = null;
}
player.onended = stopPreview;
async function loadExamples() {
  try { examples = await (await fetch("examples.json")).json(); } catch { examples = []; }
  el("options").replaceChildren(...examples.map(ex => {
    const row = document.createElement("div");
    row.className = "row";
    const name = `${SCENARIO[ex.scenario] || ex.scenario}, ${ex.gender === "Female" ? "woman" : "man"}`;
    row.innerHTML = `<button class="listen" aria-label="Listen to ${name}"><svg><use href="#i-play"/></svg></button>`
      + `<button class="go"><span class="txt"><span>${name}</span><small>${ex.seconds} s</small></span><span class="cta">Transcribe</span></button>`;
    // Listen only: play or stop the clip here, without sending it to the recognizer.
    row.querySelector(".listen").onclick = () => {
      if (previewing === row) { stopPreview(); return; }
      stopPreview();
      player.src = ex.file;
      player.currentTime = 0;
      player.play().then(() => {
        previewing = row;
        row.querySelector(".listen use").setAttribute("href", "#i-pause");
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
for (const d of document.querySelectorAll("dialog")) d.addEventListener("click", e => { if (e.target === d) d.close(); });
el("clear").onclick = clearResult;
el("copy").onclick = async () => {
  try { await navigator.clipboard.writeText(el("result").textContent); toast("Copied"); }
  catch { toast("Select the text and copy it"); }
};

let siteMB = 1100;
fetch("site.json", { cache: "no-cache" }).then(r => r.json()).then(s => {
  siteMB = s.model_mb || siteMB;
  el("modelSize").textContent = siteMB >= 1000 ? GB(siteMB * 1e6) + " GB" : siteMB + " MB";
}).catch(() => {});
startWorker(wantThreads());
loadExamples();
if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") el("rec").hidden = true;
