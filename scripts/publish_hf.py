"""Publish MeiteiLon STT: the model on the Hugging Face Hub and a free in-browser demo Space.

    HF_WRITE_TOKEN=... python scripts/publish_hf.py --run /content/drive/MyDrive/MeiteiLon/stt/runs/omni1b_r1

Reads the training run's folder (`best.pt`, `decode/decoder.json` and its language model) and:

  1. Checks the token can write to the two repos, before any slow work.
  2. Writes the model folder: float16 safetensors in the Transformers layout, the decoder settings and
     language model, the model card.
  3. Exports the browser model (int8 ONNX and the compact language model) to its `onnx/` folder.
  4. Measures the published folder and the int8 browser model on IndicVoices validation clips, decoded
     the same way, so the model card states what the int8 copy costs. Stops if it costs too much.
  5. Uploads the model repo, then the static Space (the page, pointing at that exact model revision),
     and checks both answer as a browser asks.

--page_only uploads only the page (after a change to web/), keeping the published model:

    HF_WRITE_TOKEN=... python scripts/publish_hf.py --page_only

--dry_run does steps 2 to 4 and puts the page next to the model (out/site/model/) so the folder can be
served and tried locally; nothing is uploaded and no write token is needed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PAGE_FILES = ["index.html", "ui.css", "ui.js", "audio.js", "worker.js", "lm.js", "ctc.js", "signal.js",
              "icon.svg", "mayek.ttf", "OFL.txt", "examples.json"]
MAX_COST = 3.0      # int8 may cost this many WER points (absolute) before publishing stops


def check_token(token: str | None, repos: list[str]) -> None:
    """Fail before the build, not after it, if the token cannot create or update the repos."""
    if not token:
        raise SystemExit("set HF_WRITE_TOKEN to a Hugging Face token with write access")
    from huggingface_hub import HfApi
    me = HfApi(token=token).whoami()
    role = (me.get("auth") or {}).get("accessToken", {}).get("role")
    if role == "read":
        raise SystemExit("this Hugging Face token is read-only: make one with write access")
    owners = {me["name"].lower()} | {o["name"].lower() for o in me.get("orgs", [])}
    for repo in repos:
        if repo.split("/")[0].lower() not in owners:
            raise SystemExit(f"signed in as {me['name']}, who cannot write to {repo}")
    print("signed in as", me["name"])


def git_commit() -> str:
    import subprocess
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def code_url() -> str:
    base = "https://github.com/chingkheinganba231005/Meiteilon-STT"
    commit = git_commit()
    return f"{base}/tree/{commit}" if commit else base


def build_model(run: Path, folder: Path) -> dict:
    """The Hugging Face folder, and the decoder settings and language model next to it."""
    from meiteilon_stt.model import load, save_pretrained
    ck, dec = run / "best.pt", run / "decode" / "decoder.json"
    for f in (ck, dec):
        if not f.exists():
            raise SystemExit(f"{f} not found: finish the training notebook first")
    cfg = json.loads(dec.read_text())
    if not cfg.get("lm"):
        raise SystemExit("decoder.json chose greedy decoding: this script publishes the language-model decoder")
    if not (dec.parent / cfg["lm"]).exists():
        raise SystemExit(f"{dec.parent / cfg['lm']} not found")
    if folder.exists():
        shutil.rmtree(folder)
    model, meta = load(ck)
    save_pretrained(model, folder, {"base": meta.get("base"), "step": meta.get("step"), "dev": meta.get("dev")})
    (folder / "generation_config.json").unlink(missing_ok=True)
    shutil.copy2(dec.parent / cfg["lm"], folder / cfg["lm"])
    (folder / "decoder.json").write_text(json.dumps({k: v for k, v in cfg.items() if k != "report"}, indent=1))
    return cfg


def export_browser(run: Path, folder: Path) -> dict:
    from meiteilon_stt.web_export import export
    meta = export(folder, folder / "onnx", folder / "decoder.json")
    for f, info in meta["files"].items():
        print(f"  onnx/{f}: {info['bytes'] / 1e6:.1f} MB")
    return meta


def pick_clips(n: int, data: str) -> list[dict]:
    """About n IndicVoices validation clips (every k-th, up to 20 s), as (audio, rate, reference)."""
    from meiteilon_stt.data.dataset import resample
    from meiteilon_stt.data.indicvoices import decode, download, records
    from meiteilon_stt.text import normalize
    files = download("valid", data)
    step = max(1, 2700 // n)
    out, i = [], 0
    for f in files:
        for r in records(f):
            i += 1
            if i % step or not normalize(r["text"]) or r["duration"] > 20:
                continue
            wav, sr = decode(r["audio_bytes"])
            out.append({"audio": resample(wav, sr), "text": r["text"], "scenario": r.get("scenario")})
    return out


def measure(folder: Path, clips: list[dict]) -> dict:
    """Word error rates of the published folder (PyTorch) and of the int8 browser model, with the same decoder."""
    import numpy as np
    import onnxruntime as ort
    from meiteilon_stt.data.dataset import normalize_wave
    from meiteilon_stt.decode import greedy
    from meiteilon_stt.metrics import score
    from meiteilon_stt.recognize import Recognizer

    asr = Recognizer.from_pretrained(folder)
    ref = asr.log_probs([(c["audio"], 16000) for c in clips])
    sess = ort.InferenceSession(str(folder / "onnx" / "model.int8.onnx"), providers=["CPUExecutionProvider"])
    int8, t0 = [], time.time()
    for k, c in enumerate(clips):
        x = normalize_wave(c["audio"])[None]
        int8.append(sess.run(None, {"audio": x})[0][0])
        if (k + 1) % 20 == 0:
            print(f"  int8: {k + 1}/{len(clips)} clips, {time.time() - t0:.0f} s")
    res = {"clips": len(clips), "seconds": round(sum(len(c["audio"]) for c in clips) / 16000)}
    for name, lps in (("torch", ref), ("int8", int8)):
        for mode, dec in (("greedy", greedy), ("lm", asr.decode)):
            rows = [{"text": c["text"], "hyp": dec(lp)} for c, lp in zip(clips, lps)]
            s = score(rows)["all"]
            res[f"{name}_{mode}_wer"] = round(100 * s["wer"], 2)
            res[f"{name}_{mode}_cer"] = round(100 * s["cer"], 2)
    n = [min(len(a), len(b)) for a, b in zip(ref, int8)]
    res["frame_agreement"] = round(float(np.mean([(a[:m].argmax(-1) == b[:m].argmax(-1)).mean()
                                                  for a, b, m in zip(ref, int8, n)])), 4)
    return res


def int8_note(m: dict) -> str:
    return (f"\n**The browser copy (int8).** On {m['clips']} validation clips ({m['seconds'] // 60} min, every "
            f"{max(1, 2700 // m['clips'])}th clip), with the language model: {m['torch_lm_wer']} % WER for the "
            f"float16 model above and {m['int8_lm_wer']} % for `onnx/model.int8.onnx` "
            f"(greedy: {m['torch_greedy_wer']} and {m['int8_greedy_wer']}). Browsers may differ from this "
            f"CPU measurement by a little: integer kernels are not bit-exact across devices.\n")


def write_cards(folder: Path, site: Path, mb: int, model_repo: str, space: str, lm_file: str, note: str) -> None:
    code = code_url()
    space_url = f"https://huggingface.co/spaces/{space}"
    (folder / "README.md").write_text((ROOT / "hf" / "MODEL_CARD.md").read_text(encoding="utf-8").format(
        space_url=space_url, code=code, model_repo=model_repo, lm_file=lm_file, int8_note=note), encoding="utf-8")
    (site / "README.md").write_text((ROOT / "hf" / "SPACE_README.md").read_text(encoding="utf-8").format(
        model_repo=model_repo, size=f"{mb / 1000:.1f} GB" if mb >= 1000 else f"{mb} MB", code=code), encoding="utf-8")


def assemble(out: Path, model_url: str, mb: int) -> Path:
    site = out / "site"
    if site.exists():
        shutil.rmtree(site)
    site.mkdir(parents=True)
    for f in PAGE_FILES:
        shutil.copy2(ROOT / "web" / f, site / f)
    shutil.copytree(ROOT / "web" / "examples", site / "examples")
    cfg = json.loads((ROOT / "web" / "site.json").read_text())
    cfg.update({"model": model_url, "model_mb": mb})
    (site / "site.json").write_text(json.dumps(cfg), encoding="utf-8")
    return site


def upload_model(api, folder: Path, model_repo: str) -> str:
    """-> the commit the files were uploaded in (the page asks for that exact revision)."""
    api.create_repo(model_repo, repo_type="model", private=False, exist_ok=True)
    info = api.upload_folder(repo_id=model_repo, repo_type="model", folder_path=str(folder),
                             commit_message="MeiteiLon STT: first GPU run, with the browser model")
    commit = getattr(info, "oid", None) or api.model_info(model_repo).sha
    print(f"model in https://huggingface.co/{model_repo} (revision {commit[:12]})")
    return commit


def static_url(api, space: str) -> str:
    try:
        host = getattr(api.space_info(space), "host", None)
    except Exception:
        host = None
    return (host or "https://" + re.sub(r"[^a-z0-9-]", "-", space.replace("/", "-").lower()) + ".static.hf.space").rstrip("/")


def publish_space(api, site: Path, space: str) -> None:
    if not api.repo_exists(space, repo_type="space"):
        api.create_repo(space, repo_type="space", space_sdk="static", private=False)
        print("created the static Space", space)
    api.upload_folder(repo_id=space, repo_type="space", folder_path=str(site), commit_message="MeiteiLon STT in the browser",
                      delete_patterns=["*.py", "requirements.txt", "static/*"])
    print(f"page uploaded: https://huggingface.co/spaces/{space}")


def check_live(api, space: str, model_url: str, wait_minutes: float) -> None:
    """Fetch what a browser will fetch: the page (with its isolation headers), site.json and the model files."""
    import requests
    origin = static_url(api, space)
    deadline = time.time() + 60 * wait_minutes
    while True:
        try:
            r = requests.get(origin + "/site.json", timeout=30)
            if r.ok and r.json().get("model") == model_url:
                break
        except (requests.RequestException, ValueError):
            pass
        if time.time() > deadline:
            raise SystemExit(f"{origin} did not serve the new page within {wait_minutes} minutes")
        time.sleep(15)
    page = requests.get(origin + "/", timeout=30)
    coep = page.headers.get("cross-origin-embedder-policy")
    print(f"page live at {origin}/ (cross-origin isolation: {'on' if coep else 'off: runs single-threaded'})")
    meta = requests.get(model_url + "meta.json", headers={"Origin": origin}, timeout=30)
    meta.raise_for_status()
    if meta.headers.get("access-control-allow-origin") not in ("*", origin):
        raise SystemExit("the model repo does not allow the page to read its files (CORS)")
    for name, info in meta.json()["files"].items():
        r = requests.get(model_url + name, headers={"Origin": origin, "Range": "bytes=0-15"}, timeout=60)
        if r.status_code not in (200, 206) or r.headers.get("access-control-allow-origin") not in ("*", origin):
            raise SystemExit(f"{name}: not readable from the page ({r.status_code})")
        size = int(r.headers.get("content-range", "/0").rsplit("/", 1)[-1] or 0)
        if size and size != info["bytes"]:
            raise SystemExit(f"{name}: {size} bytes on the Hub, {info['bytes']} expected")
    print("model files readable from the page, sizes as expected")


def update_page(args) -> None:
    """Upload the current page to the Space, keeping the model revision and size it already uses."""
    token = os.environ.get("HF_WRITE_TOKEN")
    check_token(token, [args.space])
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=token)
    live = json.loads(Path(hf_hub_download(args.space, "site.json", repo_type="space", token=token)).read_text())
    readme = Path(hf_hub_download(args.space, "README.md", repo_type="space", token=token))
    site = assemble(Path(args.out), live["model"], live["model_mb"])
    shutil.copy2(readme, site / "README.md")
    publish_space(api, site, args.space)
    check_live(api, args.space, live["model"], args.wait_minutes)
    print(f"\nDone: https://huggingface.co/spaces/{args.space}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="the training run folder (best.pt, decode/decoder.json)")
    ap.add_argument("--model_repo", default="Chingkheinganba/meiteilon-stt")
    ap.add_argument("--space", default="Chingkheinganba/meiteilon-stt")
    ap.add_argument("--out", default="hf_build")
    ap.add_argument("--data", default="data/indicvoices", help="where IndicVoices valid is downloaded")
    ap.add_argument("--check_clips", type=int, default=100, help="validation clips for the int8 check (0: skip)")
    ap.add_argument("--force", action="store_true", help=f"publish even if int8 costs more than {MAX_COST} WER points")
    ap.add_argument("--wait_minutes", type=float, default=10)
    ap.add_argument("--dry_run", action="store_true", help="build and check, upload nothing")
    ap.add_argument("--page_only", action="store_true",
                    help="update only the demo page; the model it points to stays as published (--run not needed)")
    args = ap.parse_args()
    if args.page_only:
        update_page(args)
        return
    if not args.run:
        ap.error("--run is required")

    token = os.environ.get("HF_WRITE_TOKEN")
    if not args.dry_run:
        check_token(token, [args.space, args.model_repo])
    run, out = Path(args.run), Path(args.out)
    folder = out / "model"
    print("1/4 model folder")
    cfg = build_model(run, folder)
    print("2/4 browser model")
    meta = export_browser(run, folder)
    mb = round(sum(v["bytes"] for v in meta["files"].values()) / 1e6)
    note = ""
    if args.check_clips:
        print("3/4 int8 against float16")
        m = measure(folder, pick_clips(args.check_clips, args.data))
        (out / "int8_check.json").write_text(json.dumps(m, indent=1))
        print(json.dumps(m, indent=1))
        cost = m["int8_lm_wer"] - m["torch_lm_wer"]
        if cost > MAX_COST and not args.force:
            raise SystemExit(f"int8 costs {cost:.1f} WER points here (limit {MAX_COST}); nothing uploaded. "
                             "Send this output back, or run again with --force.")
        note = int8_note(m)
    site = assemble(out, "./model/" if args.dry_run else "", mb)
    write_cards(folder, site, mb, args.model_repo, args.space, cfg["lm"], note)
    if args.dry_run:
        shutil.copytree(folder / "onnx", site / "model")
        print(f"dry run: serve {site} and open it; nothing uploaded")
        return
    print("4/4 upload")
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    commit = upload_model(api, folder, args.model_repo)
    model_url = f"https://huggingface.co/{args.model_repo}/resolve/{commit}/onnx/"
    cfg_site = json.loads((site / "site.json").read_text())
    cfg_site["model"] = model_url
    (site / "site.json").write_text(json.dumps(cfg_site), encoding="utf-8")
    publish_space(api, site, args.space)
    check_live(api, args.space, model_url, args.wait_minutes)
    print(f"\nDone.\n  model: https://huggingface.co/{args.model_repo}\n  demo:  https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
