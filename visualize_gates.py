"""
What did the forget gates learn?  Analysis of a trained FoX checkpoint on validation text.

Figures (in results/):
  gates_histograms.png    distribution of f_t for every layer/head
  gates_heatmaps.png      exp(D) next to the actual attention map, for a few heads, on one text sample
  gates_text.png          f_t along a text snippet (characters on the x-axis) + mean f_t per character class
  gates_memory.png        "memory length" per head, FoX vs. ALiBi
  gates_stats.json        the numbers behind the figures

Usage:
    python visualize_gates.py                                   # checkpoints/fox.pt
    python visualize_gates.py --ckpt checkpoints/other.pt --tag other   # writes gates_*_other.png
"""

import argparse
import json
import math
import os

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import torch

from fox.attention import alibi_bias, alibi_slopes, decay_bias
from fox.data import CharDataset, eval_windows
from fox.model import GPT, GPTConfig

THRESHOLD = 0.1            # "memory length" = distance at which exp(D) falls below this
PUNCT = set(",.;:!?'-")
BLUE = "#257de0"
ORANGE = "#f47230"         # ALiBi colour, same as in the length-extrapolation plot
HEAD_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # validated categorical palette, fixed order


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/fox.pt")
    p.add_argument("--alibi_ckpt", default="checkpoints/alibi.pt", help="for the memory-length comparison")
    p.add_argument("--tag", default="", help="suffix for output file names")
    p.add_argument("--ctx", type=int, default=512, help="window length for the statistics")
    p.add_argument("--n_windows", type=int, default=32)
    return p.parse_args()


def load(path):
    ckpt = torch.load(path, map_location="cpu")
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.eval()


# ---------------------------------------------------------------------------
# Run the model and collect gates, decay bias and attention maps for every layer
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect(model, x):
    """
    x: (B, L) token ids.  Returns a list (one entry per layer) of dicts with
        log_f : (B, H, L)     (FoX only, else None)
        bias  : (B or 1, H, L, L)  D for FoX, the fixed ALiBi bias for ALiBi
        attn  : (B, H, L, L)  softmax(QK^T/sqrt(d) + bias), the actual attention weights
    The attention input is captured with a forward pre-hook, then q, k are recomputed from it.
    """
    inputs = {}
    hooks = [blk.attn.register_forward_pre_hook(lambda mod, inp, i=i: inputs.__setitem__(i, inp[0]))
             for i, blk in enumerate(model.blocks)]
    model(x)
    for h in hooks:
        h.remove()

    out = []
    for i, blk in enumerate(model.blocks):
        a = blk.attn
        h_in = inputs[i]                                                   # (B, L, d_model), after LayerNorm
        B, L, C = h_in.shape
        q, k, _ = a.qkv(h_in).split(C, dim=-1)
        q, k = (t.view(B, L, a.n_heads, a.d_head).transpose(1, 2) for t in (q, k))   # (B, H, L, d)
        if a.attn_type == "fox":
            log_f = a.last_log_f                                           # (B, H, L)
            bias = decay_bias(log_f)                                       # (B, H, L, L)
        elif a.attn_type == "alibi":
            log_f = None
            bias = alibi_bias(a.n_heads, L).unsqueeze(0)                   # (1, H, L, L)
        else:
            raise ValueError("only fox / alibi checkpoints are supported")
        scores = q @ k.transpose(-2, -1) / math.sqrt(a.d_head) + bias      # (B, H, L, L)
        out.append({"log_f": log_f, "bias": bias, "attn": torch.softmax(scores, dim=-1)})
    return out


def memory_length_from_bias(bias):
    """
    For every query i: the number of keys j <= i with exp(D_ij) >= THRESHOLD.
    D_ij only decreases as j moves back, so these keys are a contiguous block ending at i,
    and the count is the distance at which exp(D) first drops below the threshold.
    bias: (B, H, L, L) -> (B, H, L)
    """
    return (bias >= math.log(THRESHOLD)).sum(-1).float()


def mean_attention_distance(attn):
    """sum_j A_ij * (i - j): how far back each query looks on average.  (B, H, L, L) -> (B, H, L)"""
    L = attn.shape[-1]
    dist = (torch.arange(L).view(L, 1) - torch.arange(L).view(1, L)).clamp(min=0).float()  # (L, L)
    return (attn * dist).sum(-1)


def char_classes(tokens, data):
    """Boolean masks for letters, spaces, newlines, punctuation.  tokens: (N,)"""
    chars = np.array([data.chars[t] for t in tokens.tolist()])
    space, newline = chars == " ", chars == "\n"
    punct = np.isin(chars, list(PUNCT))
    letter = ~(space | newline | punct)
    return {"letter": letter, "space": space, "newline": newline, "punctuation": punct}


def pretty(ch):
    return {" ": "␣", "\n": "↵"}.get(ch, ch)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_histograms(f, stats, path):
    """f: (n_layers, H, N) gate values.

    An extra bottom row shows ALiBi for comparison: as a forget gate, ALiBi head h is the
    constant f = exp(-m_h) at every token (and in every layer), so its "histogram" is one spike at 100%.
    """
    n_layers, H, _ = f.shape
    n_rows = n_layers + 1
    fig, axes = plt.subplots(n_rows, H, figsize=(3 * H, 2.1 * n_rows), sharex=True)
    bins = np.linspace(0, 1, 41)
    width = bins[1] - bins[0]
    for l in range(n_layers):
        for h in range(H):
            ax = axes[l, h]
            # weights -> each bar is the % of all characters whose gate falls in that bin
            weights = np.full(f[l, h].shape, 100.0 / f[l, h].size)
            ax.hist(f[l, h], bins=bins, weights=weights, color=BLUE, edgecolor="white", linewidth=0.5)
            s = stats["heads"][f"L{l}H{h}"]
            ax.axvline(s["median_f"], color="#333333", linewidth=1, linestyle="--")
            ax.set_title(f"FoX layer {l}, head {h}:  median f = {s['median_f']:.2f}", fontsize=8.5, loc="left")

    # ALiBi row: constant gate f_h = exp(-m_h), the same value for every character
    f_alibi = torch.exp(-alibi_slopes(H)).tolist()                          # (H,)
    for h in range(H):
        ax = axes[n_layers, h]
        ax.bar(f_alibi[h], 100.0, width=width, color=ORANGE, edgecolor="white", linewidth=0.5)
        ax.set_ylim(0, 105)
        ax.set_title(f"ALiBi head {h} (all layers):  f = {f_alibi[h]:.3f}", fontsize=8.5, loc="left")

    for l in range(n_rows):
        for h in range(H):
            ax = axes[l, h]
            ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
            ax.tick_params(axis="y", labelsize=7.5)
            style(ax)
            if h == 0:
                ax.set_ylabel("% of characters", fontsize=8)
            if l == n_rows - 1:
                ax.set_xlabel("forget gate f_t")
    fig.suptitle("Distribution of forget-gate values on validation text "
                 "(f ≈ 1: keep memory, f ≈ 0: forget everything before this token)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_heatmaps(layers, heads, tokens, data, path):
    """exp(D) and attention for selected (layer, head, reason) on one sample (batch index 0)."""
    from matplotlib.colors import PowerNorm
    n = len(heads)
    L = tokens.shape[0]
    labels = [pretty(data.chars[t]) for t in tokens.tolist()]
    fig, axes = plt.subplots(n, 2, figsize=(10, 4.6 * n))
    for row, (l, h, reason) in enumerate(heads):
        decay = layers[l]["bias"][0, h].exp().numpy()                     # (L, L)  F = exp(D)
        attn = layers[l]["attn"][0, h].numpy()                            # (L, L)
        panels = [(decay, "decay exp(D)", None),
                  (attn, "attention softmax(QKᵀ/√d + D)", PowerNorm(0.5, vmin=0, vmax=1))]
        for col, (mat, name, norm) in enumerate(panels):
            ax = axes[row, col]
            if norm is None:
                im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
            else:
                im = ax.imshow(mat, cmap="Blues", norm=norm)
            ax.set_title(f"layer {l}, head {h} ({reason}): {name}", fontsize=9, loc="left")
            ax.set_xticks(range(L))
            ax.set_xticklabels(labels, fontsize=6, family="monospace")
            ax.set_yticks(range(L))
            ax.set_yticklabels(labels, fontsize=6, family="monospace")
            ax.set_xlabel("key", fontsize=8)
            ax.set_ylabel("query", fontsize=8)
            fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Decay matrix vs. actual attention on one validation snippet "
                 "(attention colour scale is square-root, to show small weights)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_text(log_f, heads, tokens, class_table, data, path):
    """Top: f_t along a snippet for selected heads.  Bottom: mean f_t per character class for all heads."""
    L = tokens.shape[0]
    chars = [data.chars[t] for t in tokens.tolist()]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 8.5), gridspec_kw={"height_ratios": [1.2, 1]})

    # shade the positions of spaces and newlines, so drops can be matched to them
    for i, ch in enumerate(chars):
        if ch in (" ", "\n"):
            ax1.axvspan(i - 0.5, i + 0.5, color="#ececec", zorder=0)
    for c, (l, h, reason) in zip(HEAD_COLORS, heads):
        ax1.plot(range(L), log_f[l][0, h].exp().numpy(), color=c, linewidth=2, marker="o", markersize=3,
                 label=f"layer {l}, head {h} ({reason})")
    ax1.set_xticks(range(L))
    ax1.set_xticklabels([pretty(ch) for ch in chars], family="monospace", fontsize=8)
    ax1.set_xlim(-0.5, L - 0.5)
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("forget gate f_t")
    ax1.set_title("Gate values along a validation snippet (grey columns: spaces and newlines)",
                  fontsize=10, loc="left", pad=28)
    ax1.legend(frameon=False, fontsize=8, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
    style(ax1)

    # table: rows = heads, columns = character classes
    names = list(class_table.keys())                                     # "L0H0", ...
    classes = list(next(iter(class_table.values())).keys())
    mat = np.array([[class_table[n][c] for c in classes] for n in names]).T   # (classes, heads)
    im = ax2.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax2.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8,
                     color="white" if mat[i, j] > 0.6 else "#1a1a1a")
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels([n.replace("L", "layer ").replace("H", "\nhead ") for n in names], fontsize=8)
    ax2.set_yticks(range(len(classes)))
    ax2.set_yticklabels(classes)
    ax2.set_title("Mean f_t when the current character is a ... (all validation windows)", fontsize=10, loc="left")
    fig.colorbar(im, ax=ax2, fraction=0.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_memory(stats, path):
    """Grouped bars per head: FoX bias-based memory, FoX attention distance, ALiBi same two."""
    names = list(stats["heads"].keys())
    x = np.arange(len(names))
    series = [("fox_memory_len", "FoX: distance where exp(D) < 0.1", BLUE, None),
              ("fox_attn_dist", "FoX: mean attention distance", BLUE, "//"),
              ("alibi_memory_len_exact", "ALiBi: distance where exp(bias) < 0.1  (= ln 10 / m_h)", "#f47230", None),
              ("alibi_attn_dist", "ALiBi: mean attention distance", "#f47230", "//")]
    width = 0.2
    fig, ax = plt.subplots(figsize=(15, 4.8))
    for i, (key, label, color, hatch) in enumerate(series):
        vals = [stats["heads"][n].get(key, np.nan) for n in names]
        ax.bar(x + (i - 1.5) * width, vals, width * 0.9, color=color if hatch is None else "white",
               edgecolor=color, hatch=hatch, linewidth=1.2, label=label)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("L", "layer ").replace("H", "\nhead ") for n in names], fontsize=8)
    ax.set_ylabel("tokens (log scale)")
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.set_title("How far back does each head look?  (measured on queries at positions ≥ 256 "
                 "of 512-character validation windows)", fontsize=10, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------

def find_snippet_start(text_tokens, data, length):
    """A window that starts at the beginning of a line, for readable plots."""
    text = data.decode(text_tokens[:20000].tolist())
    start = text.find("\n", 5000) + 1
    return start


def main():
    args = parse_args()
    os.makedirs("results", exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    data = CharDataset()
    model = load(args.ckpt)
    n_layers, H = model.cfg.n_layers, model.cfg.n_heads

    # ---- statistics over many validation windows
    x, _ = eval_windows(data.val, args.ctx)
    x = x[:args.n_windows]                                                 # (N, ctx)
    layers = collect(model, x)
    half = args.ctx // 2                                                   # use queries with >= half a window of history
    f_all = np.stack([np.stack([layers[l]["log_f"][:, h].exp().flatten().numpy() for h in range(H)])
                      for l in range(n_layers)])                           # (n_layers, H, N*ctx)
    classes = char_classes(x.flatten(), data)

    alibi_layers = collect(load(args.alibi_ckpt), x) if os.path.exists(args.alibi_ckpt) else None
    slopes = alibi_slopes(H)

    stats = {"threshold": THRESHOLD, "ctx": args.ctx, "n_windows": len(x), "heads": {}, "char_class_mean_f": {}}
    for l in range(n_layers):
        for h in range(H):
            name = f"L{l}H{h}"
            f = f_all[l, h]
            mem = memory_length_from_bias(layers[l]["bias"])[:, h, half:]
            s = {"median_f": float(np.median(f)),
                 "mean_f": float(f.mean()),
                 "fox_memory_len": float(mem.mean()),
                 "fox_memory_censored_frac": float((mem >= half).float().mean()),
                 "fox_attn_dist": float(mean_attention_distance(layers[l]["attn"])[:, h, half:].mean())}
            if alibi_layers is not None:
                s["alibi_memory_len_exact"] = math.log(1 / THRESHOLD) / slopes[h].item()   # ln(10) / m_h
                s["alibi_attn_dist"] = float(mean_attention_distance(alibi_layers[l]["attn"])[:, h, half:].mean())
            stats["heads"][name] = s
            stats["char_class_mean_f"][name] = {c: float(f[m].mean()) for c, m in classes.items()}
    del alibi_layers

    # ---- choose heads to show: longest memory, shortest memory, strongest reset at spaces / punctuation
    cm = stats["char_class_mean_f"]
    by_mem = sorted(stats["heads"], key=lambda n: stats["heads"][n]["fox_attn_dist"])
    picks = [(by_mem[-1], "longest reach"), (by_mem[0], "shortest reach"),
             (min(cm, key=lambda n: cm[n]["space"] / cm[n]["letter"]), "drops at spaces"),
             (min(cm, key=lambda n: cm[n]["punctuation"] / cm[n]["letter"]), "drops at punctuation")]
    heads, seen = [], set()
    for n, reason in picks:
        if n not in seen:
            seen.add(n)
            heads.append((int(n[1]), int(n[3]), reason))
    stats["shown_heads"] = [f"L{l}H{h} ({r})" for l, h, r in heads]

    # ---- single readable snippets
    start = find_snippet_start(data.val, data, 96)
    snippet = data.val[start:start + 96].unsqueeze(0)                     # (1, 96)
    snip_layers = collect(model, snippet)
    small = data.val[start:start + 48].unsqueeze(0)                       # (1, 48) for the heatmaps
    small_layers = collect(model, small)

    plot_histograms(f_all, stats, f"results/gates_histograms{suffix}.png")
    plot_heatmaps(small_layers, heads, small[0], data, f"results/gates_heatmaps{suffix}.png")
    plot_text([sl["log_f"] for sl in snip_layers], heads, snippet[0], cm, data, f"results/gates_text{suffix}.png")
    plot_memory(stats, f"results/gates_memory{suffix}.png")
    with open(f"results/gates_stats{suffix}.json", "w") as fh:
        json.dump(stats, fh, indent=1)

    # ---- console summary
    print(f"{'head':6s} {'median f':>9s} {'memory(exp D<0.1)':>18s} {'attn dist':>10s} "
          f"{'f@letter':>9s} {'f@space':>8s} {'f@newline':>10s} {'f@punct':>8s}")
    for n, s in stats["heads"].items():
        c = cm[n]
        print(f"{n:6s} {s['median_f']:9.2f} {s['fox_memory_len']:18.1f} {s['fox_attn_dist']:10.1f} "
              f"{c['letter']:9.2f} {c['space']:8.2f} {c['newline']:10.2f} {c['punctuation']:8.2f}")
    print("shown heads:", ", ".join(stats["shown_heads"]))
    print(f"saved results/gates_*{suffix}.png and results/gates_stats{suffix}.json")


if __name__ == "__main__":
    main()
