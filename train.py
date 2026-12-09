"""
Train one tiny GPT variant on TinyShakespeare (character level).

Example:
    python train.py --attn fox --ctx 256 --steps 3000
    python train.py --attn rope --steps 20          # smoke test

Saves checkpoints/{attn}.pt and results/train_log_{attn}.json.
"""

import argparse
import json
import math
import os
import time

import torch
from tqdm import tqdm

from fox.data import CharDataset, get_batch
from fox.model import ATTN_TYPES, GPT, GPTConfig


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--attn", choices=ATTN_TYPES, required=True)
    p.add_argument("--name", default=None, help="run name for checkpoint/log files (default: --attn)")
    p.add_argument("--gate_bias_init", choices=["zero", "spread"], default="zero", help="FoX only")
    p.add_argument("--ctx", type=int, default=256, help="training context length")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3, help="peak learning rate")
    p.add_argument("--warmup", type=int, default=200, help="linear warmup steps")
    p.add_argument("--min_lr_frac", type=float, default=0.1, help="cosine decays to this fraction of lr")
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--eval_batches", type=int, default=20)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    return p.parse_args()


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def lr_at(step, args):
    """Linear warmup to args.lr, then cosine decay to args.lr * min_lr_frac."""
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, args.steps - args.warmup)      # 0 -> 1
    cosine = 0.5 * (1 + math.cos(math.pi * progress))                        # 1 -> 0
    return args.lr * (args.min_lr_frac + (1 - args.min_lr_frac) * cosine)


def make_optimizer(model, args):
    """AdamW; weight decay only on matrices (not on LayerNorm weights or the gate bias)."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": args.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95))


@torch.no_grad()
def estimate_val_loss(model, data, args, device):
    model.eval()
    gen = torch.Generator().manual_seed(0)              # same validation batches every time
    losses = []
    for _ in range(args.eval_batches):
        x, y = get_batch(data.val, args.batch, args.ctx, device, generator=gen)
        _, loss = model(x, y)
        losses.append(loss.mean().item())
    model.train()
    return sum(losses) / len(losses)


def main():
    args = parse_args()
    name = args.name or args.attn
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    data = CharDataset()

    cfg = GPTConfig(vocab_size=data.vocab_size, attn=args.attn, n_layers=args.n_layers,
                    d_model=args.d_model, n_heads=args.n_heads, gate_bias_init=args.gate_bias_init)
    model = GPT(cfg).to(device)
    print(f"attn={args.attn}  device={device}  params={model.num_params():,}")
    if args.attn == "fox":
        print(f"  forget-gate params: {model.num_gate_params():,} "
              f"= {cfg.n_layers} layers x {cfg.n_heads} heads x ({cfg.d_model} + 1)")

    opt = make_optimizer(model, args)
    gen = torch.Generator().manual_seed(args.seed)      # identical training batches for every variant
    log = {"args": vars(args), "config": cfg.to_dict(), "num_params": model.num_params(),
           "train": [], "val": []}
    t0 = time.time()

    pbar = tqdm(range(args.steps), desc=name)
    for step in pbar:
        lr = lr_at(step, args)
        for group in opt.param_groups:
            group["lr"] = lr

        x, y = get_batch(data.train, args.batch, args.ctx, device, generator=gen)   # (B, ctx) each
        _, loss = model(x, y)
        loss = loss.mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()

        if step % 50 == 0:
            log["train"].append({"step": step, "loss": loss.item(), "lr": lr})
            pbar.set_postfix(loss=f"{loss.item():.3f}")
        if step % args.eval_every == 0 or step == args.steps - 1:
            val = estimate_val_loss(model, data, args, device)
            log["val"].append({"step": step, "loss": val})
            tqdm.write(f"step {step:5d}  train {loss.item():.4f}  val {val:.4f}  lr {lr:.2e}")

    log["train_time_sec"] = time.time() - t0
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "args": vars(args),
                "chars": data.chars}, f"checkpoints/{name}.pt")
    with open(f"results/train_log_{name}.json", "w") as fh:
        json.dump(log, fh, indent=1)
    print(f"done in {log['train_time_sec'] / 60:.1f} min; final val loss {log['val'][-1]['loss']:.4f}")


if __name__ == "__main__":
    main()
