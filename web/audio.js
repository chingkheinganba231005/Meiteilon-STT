// Getting audio into the recognizer: files and recordings become 16 kHz mono samples.

export const RATE = 16000;
export const MAX_SECONDS = 180;       // longer audio is refused: the page would be busy for minutes

// Any audio the browser can play -> Float32Array, 16 kHz, mono. The browser resamples while decoding.
export async function toSamples(blob) {
  const bytes = await blob.arrayBuffer();
  const ctx = new OfflineAudioContext(1, 1, RATE);
  let buf;
  try { buf = await ctx.decodeAudioData(bytes); }
  catch { throw new Error("This browser can’t read that audio. Try a WAV, MP3, M4A or OGG file."); }
  const n = buf.numberOfChannels, out = new Float32Array(buf.length);
  for (let c = 0; c < n; c++) {
    const ch = buf.getChannelData(c);
    for (let i = 0; i < out.length; i++) out[i] += ch[i] / n;
  }
  return out;
}

// iPhone and iPad (iPadOS reports itself as a Mac with a touch screen).
export const isApple = () => /iPad|iPhone|iPod/.test(navigator.userAgent) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);

function blockedMessage() {
  if (isApple()) {
    return "The microphone is blocked for this page. In Safari, tap the aA (or ⋯) button in the address bar → Website Settings → "
      + "Microphone → Ask or Allow, and check Settings → Apps → Safari → Microphone. Then reload, or open the page in its own tab.";
  }
  return "The microphone is blocked for this page. Allow it with the icon in the address bar, then try again, or upload a file.";
}

const SUPPORTED = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg;codecs=opus"];

// A microphone recording. stop() resolves with the recorded Blob.
export class Recorder {
  static async start(onLevel = () => {}) {
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      throw new Error("This browser can’t record. Upload an audio file instead.");
    }
    let stream;
    try { stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } }); }
    catch (e) {
      if (e?.name === "NotAllowedError" || e?.name === "SecurityError") throw Object.assign(new Error(blockedMessage()), { blocked: true });
      throw new Error("No microphone was found. Upload an audio file instead.");
    }
    const type = SUPPORTED.find(t => MediaRecorder.isTypeSupported?.(t));
    const rec = new Recorder(stream, type ? new MediaRecorder(stream, { mimeType: type }) : new MediaRecorder(stream), onLevel);
    rec.mr.start(250);
    return rec;
  }

  constructor(stream, mr, onLevel) {
    this.stream = stream; this.mr = mr; this.chunks = []; this.t0 = performance.now();
    mr.ondataavailable = e => e.data.size && this.chunks.push(e.data);
    const AC = window.AudioContext || window.webkitAudioContext;
    try {
      this.ac = new AC();
      const an = this.ac.createAnalyser();
      an.fftSize = 512;
      this.ac.createMediaStreamSource(stream).connect(an);
      const buf = new Float32Array(an.fftSize);
      this.timer = setInterval(() => {
        an.getFloatTimeDomainData(buf);
        let s = 0; for (const v of buf) s += v * v;
        onLevel(Math.min(1, Math.sqrt(s / buf.length) * 5), (performance.now() - this.t0) / 1000);
      }, 80);
    } catch { /* no level meter */ }
  }

  stop() {
    return new Promise(resolve => {
      this.mr.onstop = () => {
        clearInterval(this.timer);
        this.stream.getTracks().forEach(t => t.stop());
        this.ac?.close().catch(() => {});
        resolve(new Blob(this.chunks, { type: this.mr.mimeType || "audio/webm" }));
      };
      if (this.mr.state !== "inactive") this.mr.stop(); else this.mr.onstop();
    });
  }
}
