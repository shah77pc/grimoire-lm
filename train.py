"""Train one variant and log val loss in bits-per-byte.

Example:
  python train.py --data path/to/your_corpus.txt --variant looped_attn --steps 3000
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

from grimoire.data import batches, encode, load_entries, split
from grimoire.model import LM, Config

VARIANTS = {
    "dense_attn": dict(mixer="attn", looped=False),
    "dense_ssm": dict(mixer="ssm", looped=False),
    "looped_attn": dict(mixer="attn", looped=True),
    "looped_ssm": dict(mixer="ssm", looped=True),
}


@torch.no_grad()
def evaluate(model, data, args, device, iters=20):
    model.eval()
    it = batches(data, args.batch, args.ctx, device)
    loss = sum(model(*next(it))[1].item() for _ in range(iters)) / iters
    model.train()
    return loss / math.log(2)  # nats/byte -> bits/byte


def sample(model, device, n):
    model.eval()
    out = model.generate(torch.tensor([list(b"Title: ")], device=device), n)
    model.train()
    return bytes(out[0].tolist()).decode("utf-8", errors="replace")


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # cp1252 console can't print sampled bytes
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--variant", choices=VARIANTS, default="dense_attn")
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--ctx", type=int, default=256)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--sample-len", type=int, default=200)
    p.add_argument("--out", default="runs")
    p.add_argument("--name", default="")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    train, val = split(load_entries(a.data))
    train_t, val_t = encode(train), encode(val)
    print(f"entries train={len(train)} val={len(val)}  bytes train={len(train_t):,} val={len(val_t):,}")

    c = Config(ctx=a.ctx, dim=a.dim, heads=a.heads, layers=a.layers, dropout=a.dropout, **VARIANTS[a.variant])
    model = LM(c).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{a.variant}: {n_params/1e6:.2f}M params on {device}")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1)
    it = batches(train_t, a.batch, a.ctx, device)
    log, t0, best = [], time.time(), float("inf")
    out = Path(a.out) / (a.name or a.variant)
    out.mkdir(parents=True, exist_ok=True)
    for step in range(1, a.steps + 1):
        lr = a.lr * min(1, step / 100) * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            _, loss = model(*next(it))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % a.eval_every == 0 or step == a.steps:
            bpb = evaluate(model, val_t, a, device)
            log.append(dict(step=step, train_bpb=loss.item() / math.log(2), val_bpb=bpb, sec=time.time() - t0))
            print(json.dumps(log[-1]))
            if bpb < best:
                best = bpb
                torch.save(model.state_dict(), out / "best.pt")
            print(f"--- sample @ {step} ---\n{sample(model, device, a.sample_len)}\n", flush=True)

    torch.save(model.state_dict(), out / "model.pt")
    (out / "log.json").write_text(json.dumps(dict(params=n_params, args=vars(a), log=log), indent=2))


if __name__ == "__main__":
    main()
