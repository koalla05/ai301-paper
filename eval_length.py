"""
Length extrapolation: evaluate every trained variant at contexts longer than the training context.

For each context length L we cut the validation text into non-overlapping windows of length L,
run the model once per window, and average the loss at every position i over all windows:

    loss(i) = mean over windows of  -log p(x_{i+1} | x_1..x_i)          (paper Sec. 4.2, "per-token loss")

A model that extrapolates well keeps loss(i) flat (or decreasing) beyond the training context.
We also report the prefix perplexity  P(l) = exp( mean_{i < l} loss(i) ).

Usage:
    python eval_length.py                          # contexts 1024 and 2048, all four variants
    python eval_length.py --contexts 1024

Outputs: results/length_extrapolation.png, results/length_eval.json, results/length_eval.md
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from fox.data import CharDataset, eval_windows
from fox.model import GPT, GPTConfig
from train import pick_device

# Fixed colour per variant (never depends on which variants are present). Validated categorical palette.
STYLE = {
    "fox":   dict(color="#257de0", linestyle="-",  label="FoX (learned gate)"),
    "alibi": dict(color="#f47230", linestyle="--", label="ALiBi (fixed gate)"),
    "rope":  dict(color="#00b894", linestyle="-.", label="RoPE"),
    "nope":  dict(color="#f2a600", linestyle=":",  label="NoPE"),
    # ablation: same model as "fox" with a different gate-bias init -> same hue family (darker blue)
    "fox_spread": dict(color="#0e3d7e", linestyle=(0, (6, 2)), label="FoX, spread gate init (T = 2..128)"),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", default=["fox", "alibi", "rope", "nope"])
    p.add_argument("--contexts", nargs="+", type=int, default=[1024, 2048])
    p.add_argument("--train_ctx", type=int, default=256)
    p.add_argument("--smooth", type=int, default=32, help="moving-average window for the plot")
    p.add_argument("--tokens_per_batch", type=int, default=8192, help="batch size = this / context")
    p.add_argument("--device", default="auto")
    p.add_argument("--tag", default="", help="suffix for output file names (e.g. an ablation)")
    return p.parse_args()


def load_model(attn, device):
    ckpt = torch.load(f"checkpoints/{attn}.pt", map_location="cpu")
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


@torch.no_grad()
def per_token_loss(model, data, ctx, batch_size, device):
    """Mean loss at every position over all non-overlapping validation windows.  -> (ctx,) numpy"""
    x_all, y_all = eval_windows(data, ctx)                       # (N, ctx) each
    total = torch.zeros(ctx, dtype=torch.float64)
    for start in range(0, len(x_all), batch_size):
        x = x_all[start:start + batch_size].to(device)          # (b, ctx)
        y = y_all[start:start + batch_size].to(device)
        _, loss = model(x, y)                                    # (b, ctx)
        total += loss.sum(0).cpu().double()               # MPS has no float64: move first
    return (total / len(x_all)).numpy(), len(x_all)


def prefix_perplexity(curve, l):
    """P(l) = exp(mean of the first l per-token losses)."""
    return float(np.exp(curve[:l].mean()))


def smooth(curve, window):
    """Centered moving average ('valid' part only). Returns positions and smoothed values."""
    kernel = np.ones(window) / window
    values = np.convolve(curve, kernel, mode="valid")
    positions = np.arange(len(values)) + (window - 1) / 2
    return positions, values


def plot(curves, ctx, args, path):
    """Two panels sharing the x-axis: full y-range, and a zoom on the well-behaved region."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, zoom in zip(axes, (False, True)):
        for name in args.variants:
            if name not in curves:
                continue
            pos, val = smooth(curves[name], args.smooth)
            ax.plot(pos, val, linewidth=2, **STYLE[name])
        ax.axvline(args.train_ctx, color="#6b6b6b", linewidth=1, linestyle="--")
        ax.text(args.train_ctx, 0.98, "  training context", transform=ax.get_xaxis_transform(),
                va="top", ha="left", color="#6b6b6b", fontsize=9)
        ax.set_xlabel("token position in the sequence")
        ax.set_xlim(0, ctx)
        ax.grid(True, color="#e6e6e6", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        if zoom:
            # zoom: from the lowest curve point up to a bit above the in-distribution loss level
            all_vals = np.concatenate([smooth(c, args.smooth)[1] for c in curves.values()])
            in_dist = np.concatenate([c[64:args.train_ctx] for c in curves.values()])
            ax.set_ylim(all_vals.min() - 0.05, np.median(in_dist) + 0.4)
            ax.set_title("zoomed", fontsize=10, loc="left")
        else:
            ax.set_ylabel("per-token loss (nats)")
            ax.set_title("full range", fontsize=10, loc="left")
    fig.suptitle(f"Per-token validation loss vs. position (trained at {args.train_ctx}, evaluated at {ctx}; "
                 f"moving average over {args.smooth} positions)", fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    suffix = f"_{args.tag}" if args.tag else ""
    device = pick_device(args.device)
    data = CharDataset()
    os.makedirs("results", exist_ok=True)

    results = {"train_ctx": args.train_ctx, "contexts": {}}
    for ctx in args.contexts:
        batch_size = max(1, args.tokens_per_batch // ctx)
        curves = {}
        for name in args.variants:
            if not os.path.exists(f"checkpoints/{name}.pt"):
                print(f"skip {name}: no checkpoint")
                continue
            model = load_model(name, device)
            curves[name], n_windows = per_token_loss(model, data.val, ctx, batch_size, device)
            print(f"ctx {ctx:5d}  {name:6s}  windows {n_windows}  "
                  f"mean loss in-range {curves[name][:args.train_ctx].mean():.3f}  "
                  f"beyond {curves[name][args.train_ctx:].mean():.3f}")
        results["contexts"][str(ctx)] = {
            "n_windows": n_windows,
            "per_token_loss": {k: [round(float(x), 5) for x in v] for k, v in curves.items()},
            "prefix_ppl": {k: {str(l): prefix_perplexity(v, l)
                               for l in (256, 512, 1024, 2048) if l <= ctx}
                           for k, v in curves.items()},
        }
        plot_ctx, plot_curves = ctx, curves

    # Plot the longest evaluated context.
    out = f"results/length_extrapolation{suffix}.png"
    plot(plot_curves, plot_ctx, args, out)

    # Table: P(256), P(512), P(1024) from the 1024 run (more windows), P(2048) from the 2048 run.
    lines = ["| model | P(256) | P(512) | P(1024) | P(2048) |", "|---|---|---|---|---|"]
    for name in args.variants:
        cells = []
        for l in (256, 512, 1024, 2048):
            source = next((c for c in sorted(args.contexts) if c >= l), None)
            ppl = results["contexts"].get(str(source), {}).get("prefix_ppl", {}).get(name, {}).get(str(l))
            cells.append(f"{ppl:.3f}" if ppl is not None else "-")
        lines.append(f"| {STYLE[name]['label']} | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    print("\nPrefix perplexity P(l) = exp(mean per-token loss over the first l positions):\n" + table)

    results["table_markdown"] = table
    with open(f"results/length_eval{suffix}.json", "w") as fh:
        json.dump(results, fh)
    with open(f"results/length_eval{suffix}.md", "w") as fh:
        fh.write(table + "\n")
    print(f"saved {out}, results/length_eval{suffix}.json, results/length_eval{suffix}.md")


if __name__ == "__main__":
    main()
