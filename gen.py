"""Generate from a checkpoint with a custom prompt.

Example:
  python gen.py --ckpt runs/big/best.pt --dim 512 --layers 8 --heads 8 --ctx 512 --prompt "Title: X"
"""
import argparse
import sys

import torch

from grimoire.model import LM, Config


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ctx", type=int, default=256)
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.7)
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LM(Config(ctx=a.ctx, dim=a.dim, heads=a.heads, layers=a.layers)).to(device)
    model.load_state_dict(torch.load(a.ckpt, map_location=device))
    model.eval()
    prompt = a.prompt.replace("\\n", "\n").encode("utf-8")
    idx = torch.tensor([list(prompt)] * a.samples, device=device)
    out = model.generate(idx, a.n, temperature=a.temperature)
    for i, row in enumerate(out):
        print(f"=== sample {i + 1} ===\n{bytes(row.tolist()).decode('utf-8', errors='replace')}\n")


if __name__ == "__main__":
    main()
