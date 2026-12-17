"""Fine-tune the recognizer (see `meiteilon_stt.model`) on packed corpora.

    python -m meiteilon_stt.train --packs /content/packs/iv_train --out /content/drive/MyDrive/meiteilon_stt/run1

* Steps 1 to `--freeze_steps` train the new head only, then the whole encoder (but the convolutional
  front end) trains, with a tri-stage learning rate: linear warm-up, hold, then exponential decay.
* bf16 autocast on GPUs that have it. A batch that runs out of memory is split in two and retried.
* Every `--eval_every` steps the model is scored on the held-out dev clips (greedy CTC, WER and CER);
  the best is exported to `best.pt` (fp16, for inference). `last.pt` (weights in fp32, Adam moments in
  bf16) is written every `--save_minutes`, at each evaluation and at the end; a run started again with
  the same `--out` resumes from it, at the same batch.
* `log.jsonl` keeps the training loss, learning rate and speed, and every dev score.
* The speakers in `meiteilon_stt/data/heldout_speakers.txt` are left out (`--keep_heldout` keeps them),
  so the test split also measures voices the model never heard.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

from .data.dataset import Collate, LengthBatches, PackedCorpus, load_items, split_dev
from .data.holdout import drop_heldout
from .metrics import score
from .model import build, freeze_subsampling, save
from .vocab import decode_ids


def lr_factor(step: int, total: int, warmup: float = 0.1, hold: float = 0.4, final: float = 0.05) -> float:
    """Tri-stage schedule (as in the wav2vec 2.0 fine-tuning recipes), as a factor of the peak."""
    w, h = int(total * warmup), int(total * hold)
    if step < w:
        return max(step, 1) / max(w, 1)
    if step < w + h:
        return 1.0
    frac = (step - w - h) / max(1, total - w - h)
    return final ** min(1.0, frac)


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate(model, items: list[dict], device, max_seconds: float = 400, dtype=torch.bfloat16) -> dict:
    model.eval()
    collate = Collate(PackedCorpus(), augment=False)
    rows = []
    for batch_idx in LengthBatches(items, max_seconds, seed=0).batches(0):
        b = collate([items[i] for i in batch_idx])
        with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
            out = model(input_values=b["input_values"][:, None].to(device),
                        padding_mask=b["padding_mask"].int().to(device), output_attention_mask=True)
        logits = out.logits.float()
        lengths = model.model.audio_tower._get_output_attention_mask(
            b["padding_mask"].int().to(device), target_length=logits.shape[1]).sum(-1)
        for j, i in enumerate(batch_idx):
            hyp = decode_ids(logits[j, :lengths[j]].argmax(-1).tolist())
            rows.append({"text": items[i]["target"], "hyp": hyp})
    model.train()
    s = score(rows)["all"]
    return {"wer": s["wer"], "cer": s["cer"], "n": s["n"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--packs", nargs="+", required=True, help="packed corpora (meiteilon_stt.data.pack)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="1b", help="300m, 1b, 3b, 7b or a Hugging Face repo")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max_steps", type=int, default=0, help="stop after this many steps (for a trial)")
    ap.add_argument("--max_duration", type=float, default=30.0, help="skip longer training clips")
    ap.add_argument("--max_seconds", type=float, default=320.0, help="audio per batch, in seconds")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--head_lr", type=float, default=3e-4)
    ap.add_argument("--freeze_steps", type=int, default=300)
    ap.add_argument("--time_mask", type=float, default=0.05)
    ap.add_argument("--layerdrop", type=float, default=0.05)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (less memory, slower)")
    ap.add_argument("--dev_per_mille", type=int, default=3)
    ap.add_argument("--max_dev", type=int, default=800)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--save_minutes", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (CPU runs)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--keep_heldout", action="store_true", help="train on the held-out speakers too")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.jsonl", "a", encoding="utf-8")

    items = [it for p in args.packs for it in load_items(p)]
    if not args.keep_heldout:
        items, gone = drop_heldout(items)
        print(f"left out {gone['clips']} clips ({gone['hours']:.1f} h) of {gone['speakers']} held-out speakers", flush=True)
    train, dev = split_dev(items, args.dev_per_mille)
    train = [it for it in train if it["duration"] <= args.max_duration]
    dev = sorted(dev, key=lambda it: it["id"])[:args.max_dev]
    sampler = LengthBatches(train, args.max_seconds, seed=args.seed)
    per_epoch = len(sampler.batches(0))
    total = args.max_steps or math.ceil(per_epoch * args.epochs)
    hours = sum(it["duration"] for it in train) / 3600
    print(f"{len(train)} training clips ({hours:.1f} h), {len(dev)} dev clips; "
          f"{per_epoch} batches per epoch, {total} steps", flush=True)

    model = build(args.base, time_mask=args.time_mask, layerdrop=args.layerdrop)
    freeze_subsampling(model)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
    model.to(device).train()
    head = list(model.ctc_head.parameters())
    body = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("ctc_head.")]
    opt = torch.optim.AdamW([{"params": body, "lr": args.lr, "base": args.lr},
                             {"params": head, "lr": args.head_lr, "base": args.head_lr}],
                            betas=(0.9, 0.98), eps=1e-8, weight_decay=0.0)

    state = {"step": 0, "epoch": 0, "pos": 0, "best_wer": None, "best_step": None}
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False, mmap=True)
        model.load_state_dict(ck["model"])
        if ck.get("optim") is not None:
            osd = ck["optim"]
            for s in osd["state"].values():
                for k, v in s.items():
                    if torch.is_tensor(v) and v.is_floating_point() and v.dim() > 0:
                        s[k] = v.float()
            opt.load_state_dict(osd)
            del osd
        state.update(ck["state"])
        print(f"resumed at step {state['step']} (epoch {state['epoch']}, batch {state['pos']})", flush=True)
        del ck
        import gc
        gc.collect()

    def checkpoint():
        osd = opt.state_dict()
        osd = {"state": {k: {n: (v.to(torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point() and v.dim() > 0 else v)
                             for n, v in s.items()} for k, s in osd["state"].items()},
               "param_groups": osd["param_groups"]}
        atomic_save({"model": model.state_dict(), "optim": osd, "state": state, "args": vars(args)}, last)

    def set_lr(step):
        f = lr_factor(step, total)
        for g in opt.param_groups:
            g["lr"] = g["base"] * f
        frozen = step < args.freeze_steps
        for p in body:
            p.requires_grad_(not frozen)
        return f

    from torch.utils.data import DataLoader

    stats = {"splits": 0}
    t_save = time.time()
    t0, seen_audio, loss_sum, loss_n = time.time(), 0.0, 0.0, 0
    while state["step"] < total:
        batches = sampler.batches(state["epoch"])
        todo = batches[state["pos"]:]
        loader = DataLoader(todo, batch_size=None, shuffle=False, num_workers=args.workers,
                            collate_fn=_WorkerCollate(train, args.seed + state["epoch"]),
                            prefetch_factor=4 if args.workers else None)
        for b in loader:
            if state["step"] >= total:
                break
            f = set_lr(state["step"])
            opt.zero_grad(set_to_none=True)
            loss, n = _run_prepared(model, b, device, amp, stats)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.grad_clip)
            opt.step()
            state["step"] += 1
            state["pos"] += 1
            seen_audio += b["seconds"]
            loss_sum, loss_n = loss_sum + loss, loss_n + n
            step = state["step"]
            if step % 50 == 0 or step == 1:
                el = time.time() - t0
                rec = {"step": step, "epoch": state["epoch"], "loss": loss_sum / max(loss_n, 1), "lr_factor": round(f, 4),
                       "audio_s_per_s": round(seen_audio / el, 1), "s_per_step": round(el / 50 if step > 1 else el, 2),
                       "eta_h": round((total - step) * el / max(1, 50 if step > 1 else 1) / 3600, 2), "oom_splits": stats["splits"],
                       "ram_gb": _rss_gb(), **({"gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)} if device.type == "cuda" else {})}
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                t0, seen_audio, loss_sum, loss_n = time.time(), 0.0, 0.0, 0
            if step % args.eval_every == 0 or step == total:
                opt.zero_grad(set_to_none=True)          # free the gradients' memory while scoring
                d = evaluate(model, dev, device, max_seconds=args.max_seconds)
                better = state["best_wer"] is None or d["wer"] < state["best_wer"]
                if better:
                    state["best_wer"], state["best_step"] = d["wer"], step
                    save(model, out / "best.tmp", meta={"step": step, "dev": d, "base": args.base}, half=True)
                    os.replace(out / "best.tmp", out / "best.pt")
                rec = {"step": step, "dev_wer": d["wer"], "dev_cer": d["cer"], "best": better}
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                checkpoint()
                t_save = time.time()
            elif time.time() - t_save > args.save_minutes * 60:
                checkpoint()
                t_save = time.time()
        else:
            state["epoch"] += 1
            state["pos"] = 0
    checkpoint()
    print(json.dumps({"done": state}), flush=True)


def _rss_gb() -> float | None:
    try:
        return round(int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30, 1)
    except OSError:
        return None


class _WorkerCollate:
    """Decodes and augments a batch inside a DataLoader worker."""

    def __init__(self, items, seed):
        self.items, self.seed, self.collate = items, seed, None

    def __call__(self, idx):
        if self.collate is None:
            import torch.utils.data as tud
            info = tud.get_worker_info()
            self.collate = Collate(PackedCorpus(), augment=True, seed=self.seed * 1000 + (info.id if info else 0))
        b = self.collate([self.items[i] for i in idx])
        b["seconds"] = float(b["padding_mask"].sum()) / 16000
        b["items"] = [self.items[i] for i in idx]
        return b


def _run_prepared(model, b, device, amp, stats, scale=1.0):
    """Forward and backward a collated batch; on out-of-memory, split it in two and retry."""
    try:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            o = model(input_values=b["input_values"][:, None].to(device, non_blocking=True),
                      padding_mask=b["padding_mask"].int().to(device, non_blocking=True),
                      labels=b["labels"].to(device, non_blocking=True))
        (o.loss * scale).backward()
        n = b["input_values"].shape[0]
        return float(o.loss.detach()) * n, n
    except torch.cuda.OutOfMemoryError:
        n = b["input_values"].shape[0]
        if n == 1:
            raise
        o = None
        torch.cuda.empty_cache()
        stats["splits"] += 1
        h = n // 2
        parts = [_slice(b, 0, h), _slice(b, h, n)]
        tot, cnt = 0.0, 0
        for p in parts:
            m = p["input_values"].shape[0]
            l, c = _run_prepared(model, p, device, amp, stats, scale * m / n)
            tot, cnt = tot + l, cnt + c
        return tot, cnt


def _slice(b, i, j):
    mask = b["padding_mask"][i:j]
    T = int(mask.sum(-1).max())
    lab = b["labels"][i:j]
    L = max(1, int((lab != -100).sum(-1).max()))
    return {"input_values": b["input_values"][i:j, :T], "padding_mask": mask[:, :T], "labels": lab[:, :L]}


if __name__ == "__main__":
    main()
