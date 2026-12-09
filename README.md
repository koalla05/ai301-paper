# Forgetting Transformer (FoX): a minimal reproduction

A small, readable PyTorch reimplementation of the core idea of
**"Forgetting Transformer: Softmax Attention with a Forget Gate"** (Lin, Nikishin, He, Courville, ICLR 2025,
[paper](https://openreview.net/pdf?id=q2Lnyegkr8)), written for a Deep Learning course bonus task.

**The idea in one sentence:** let every token decide how much of the past to *forget*, and turn that decision
into a simple additive bias on the attention scores, so ordinary softmax attention gets an RNN-style forget gate
without giving up exact attention or needing positional embeddings.

**What this repo does:**
1. Implements Forgetting Attention in several equivalent forms and **checks the math numerically** (Part A).
2. Trains four tiny GPTs that differ only in their attention (NoPE, RoPE, ALiBi, FoX) and tests **length extrapolation**: train on 256 characters, evaluate on up to 2048 (Part B).
3. Looks inside the trained model: **what did the forget gates learn?** (Part C), plus an ablation on the gate's initialisation.

Everything runs on a laptop (about 6 minutes per model on an Apple-silicon GPU).

![Per-token loss vs position](results/length_extrapolation.png)
*Trained on 256 characters, evaluated on 2048. RoPE and NoPE break down as soon as they pass the training length;
ALiBi and FoX stay flat, and FoX has the lowest loss everywhere.*

---

## Contents
- [Results at a glance](#results-at-a-glance)
- [The math, step by step](#the-math-step-by-step)
- [Architecture](#architecture)
- [Part A: verifying the math](#part-a-verifying-the-math)
- [Part B: length extrapolation](#part-b-length-extrapolation)
- [Part C: what did the gates learn?](#part-c-what-did-the-gates-learn)
- [Ablation: does the gate initialisation matter?](#ablation-does-the-gate-initialisation-matter)
- [Limitations and what I would do next](#limitations-and-what-i-would-do-next)
- [How to run](#how-to-run)
- [Repository structure](#repository-structure)

---

## Results at a glance

| model | extra parameters | val loss (ctx 256) | perplexity P(256) | P(1024) | P(2048) |
|---|---|---|---|---|---|
| NoPE (no positional info) | 0 | 1.604 | 4.96 | 15.70 | 27.79 |
| RoPE | 0 | 1.513 | 4.50 | 25.44 | 56.77 |
| ALiBi (fixed forget gate) | 0 | 1.585 | 4.84 | 4.77 | 4.76 |
| **FoX (learned forget gate)** | **2,064** (0.26%) | **1.492** | **4.42** | **4.37** | **4.37** |

*P(l) = exp(average loss over the first l positions). All models have about 805k parameters and were trained identically: same data, seed, batches and hyperparameters.*

1. **FoX and ALiBi extrapolate; RoPE and NoPE do not.** RoPE's perplexity over 2048 characters is about 13× its perplexity over the first 256. FoX's stays the same (4.42 → 4.37).
2. **FoX is the best model overall**, including *inside* the training length. FoX's perplexity is lower than ALiBi's by about the same amount at every length (4.42 vs 4.84 at 256, 4.37 vs 4.76 at 2048). So FoX doesn't win because it extrapolates better (both stay flat); it wins because it is already better on the training length, and it keeps that lead.
3. **The gates learn readable behaviour.** Some heads reset at every space (they only look inside the current word), others reset at punctuation.
4. **But the gates stay very short-sighted** (memory of about 3 characters) unless initialised otherwise. An ablation shows that the initialisation largely decides this, and that FoX still extrapolates when its heads look 50+ characters back.

---

## The math, step by step

Notation: query $q_i$, key $k_j$ and value $v_j$ for token positions $i, j$. Causal: query $i$ only sees keys $j \le i$.

**1. Softmax attention** is a weighted average of past values:

$$o_i = \frac{\sum_{j \le i} \exp(q_i^\top k_j)\, v_j}{\sum_{j \le i} \exp(q_i^\top k_j)}$$

(In practice $q_i^\top k_j$ is divided by $\sqrt{d}$; omitted here for readability.)

**2. Linear attention is an RNN.** Replace $\exp(q^\top k)$ by $\phi(q)^\top \phi(k)$ (I use $\phi = \text{elu} + 1$). The sums can then be carried forward as a running state:

$$S_t = S_{t-1} + v_t \phi(k_t)^\top, \qquad z_t = z_{t-1} + \phi(k_t), \qquad o_t = \frac{S_t\, \phi(q_t)}{z_t^\top \phi(q_t)}$$

**3. Add a forget gate**, as in LSTMs, GLA and Mamba-2. Each token produces a scalar $f_t \in (0, 1)$ per head that shrinks the old state:

$$f_t = \sigma(w_f^\top x_t + b_f), \qquad S_t = f_t\, S_{t-1} + v_t \phi(k_t)^\top, \qquad z_t = f_t\, z_{t-1} + \phi(k_t)$$

**4. Unroll the recurrence.** The contribution of token $j$ to the state at time $i$ has been multiplied by every gate in between:

$$o_i = \frac{\sum_{j \le i} F_{ij}\, \phi(q_i)^\top \phi(k_j)\, v_j}{\sum_{j \le i} F_{ij}\, \phi(q_i)^\top \phi(k_j)}, \qquad F_{ij} = \prod_{l=j+1}^{i} f_l$$

**5. Go back to softmax (this is FoX).** Put $\exp(q_i^\top k_j)$ back in place of $\phi(q_i)^\top \phi(k_j)$. Since $F_{ij}\exp(s) = \exp(s + \log F_{ij})$, the gate becomes an **additive bias on the attention logits**:

$$D_{ij} = \log F_{ij} = \sum_{l=j+1}^{i} \log f_l = c_i - c_j, \qquad c_i = \sum_{l \le i} \log f_l$$

$$\boxed{\;O = \text{softmax}\!\left(\frac{QK^\top}{\sqrt d} + D\right) V\;}$$

with $D_{ij} = -\infty$ for $j > i$ (the causal mask, "log 0"). A cumulative sum computes all $c_i$ at once, so building $D$ costs almost nothing. I use `F.logsigmoid` to get $\log f$ without numerical trouble.

**6. ALiBi is a special case.** If the gate is a **constant** per head, $f^{(h)} = e^{-m_h}$, then $D_{ij} = -m_h (i - j)$, which is exactly ALiBi's linear distance penalty. FoX generalises ALiBi by letting the decay **depend on the content**.

A few properties that follow directly:
- $D_{ij} \le 0$ always: the gate can only down-weight older tokens, never boost them.
- $D_{ii} = 0$: a token never down-weights itself.
- The cost is one `Linear(d_model, n_heads)` per layer, and no positional embedding is needed.

### A toy example

Six tokens with gate values `0.9, 0.9, 0.9, 0.05, 0.9, 0.9`. Token 3 says "forget what came before me". The table shows $F = \exp(D)$ (row = query, column = key):

| query \ key | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| **0** | 1 | · | · | · | · | · |
| **1** | 0.90 | 1 | · | · | · | · |
| **2** | 0.81 | 0.90 | 1 | · | · | · |
| **3** | **0.041** | **0.045** | **0.050** | 1 | · | · |
| **4** | 0.036 | 0.041 | 0.045 | 0.90 | 1 | · |
| **5** | 0.033 | 0.036 | 0.041 | 0.81 | 0.90 | 1 |

Every query from token 3 onwards gives tokens 0–2 only about 4% of the weight they would otherwise get. (`·` = masked future.)

---

## Architecture

A tiny GPT, character-level. The four variants are **identical except inside the attention layer**.

```mermaid
flowchart LR
    A["characters<br/>(65 symbols)"] --> B["token embedding<br/>65 → 128"]
    B --> C["4 × transformer block"]
    C --> D["LayerNorm"]
    D --> E["linear head<br/>128 → 65"]
    E --> F["next-character<br/>probabilities"]
```

Each block is a standard pre-LayerNorm block (no learned position embedding anywhere):

```mermaid
flowchart LR
    X["x"] --> LN1["LayerNorm"] --> ATT["attention<br/>(nope / rope / alibi / fox)"] --> P1(("+"))
    X --> P1
    P1 --> LN2["LayerNorm"] --> MLP["MLP<br/>128 → 512 → 128, GELU"] --> P2(("+"))
    P1 --> P2
    P2 --> Y["output"]
```

Inside the **FoX attention layer**, the gate branch is the only addition:

```mermaid
flowchart LR
    X["x (B, L, 128)"] --> QKV["linear → Q, K, V<br/>4 heads × 32 dims"]
    X --> G["gate: linear 128 → 4<br/>log f = logsigmoid(·)"]
    G --> CS["c = cumsum(log f)"]
    CS --> DD["D_ij = c_i − c_j<br/>−∞ above diagonal"]
    QKV --> S["Q Kᵀ / √d"]
    S --> ADD(("+"))
    DD --> ADD
    ADD --> SM["softmax"] --> O["× V → output projection"]
```

| variant | what is added to the attention logits | position information |
|---|---|---|
| `nope` | causal mask only | none (only what the causal mask implies) |
| `rope` | causal mask; Q and K are rotated by position | rotary embeddings |
| `alibi` | fixed bias $-m_h(i-j)$, slopes $m_h = 2^{-8h/H}$ = 1/4, 1/16, 1/64, 1/256 | fixed distance penalty |
| `fox` | learned, data-dependent bias $D$ | only through the forget gates |

**Sizes:** 4 layers, d_model 128, 4 heads (head dim 32), MLP 512. That is 805,376 parameters, or 807,440 for FoX: the gate adds exactly 4 layers × 4 heads × (128 + 1) = 2,064.
**Init:** N(0, 0.02²) for all weights; the gate bias starts at 0, so every gate starts at f = 0.5, as in the paper.

---

## Part A: verifying the math

`fox/attention.py` implements the formulas above as plain functions, and `tests/` checks them in float64:

| test | what it shows |
|---|---|
| naive vs. fast FoX | explicit double loop with products of gates (step 4–5) = `softmax(QKᵀ/√d + D)V` with D from a cumsum |
| GLA recurrent vs. parallel | the RNN form (step 3) = the unrolled form with $F_{ij}$ (step 4) |
| all gates = 1 | FoX = plain causal softmax attention |
| constant gate $e^{-m_h}$ | gives exactly ALiBi's bias and output, and the gate can express it ($b = -\log(e^{m}-1)$, weights = 0) |
| gradients | the gate parameters get finite, non-zero gradients; naive and fast versions have identical gradients |
| model | FoX adds exactly `n_layers · n_heads · (d_model+1)` parameters; gate initialisations are correct |

All 10 tests pass (`pytest`, about 2 seconds). The largest differences are around 1e-15.

---

## Part B: length extrapolation

**Setup.**
- **Data:** TinyShakespeare at character level, 1.0M training and 111k validation characters.
- **Training:** context 256, batch 32, 3000 steps, AdamW (lr 1e-3, betas 0.9/0.95, weight decay 0.1), 200 warmup steps then cosine decay, gradient clipping 1.0, seed 1337. The training batches are identical for every model.
- **Evaluation:** cut the validation text into non-overlapping windows of 1024 or 2048 characters (108 / 54 windows) and compute the **loss at every position**, averaged over the windows. If a model extrapolates, this curve stays flat beyond position 256.

![Training curves](results/training_curves.png)

| model | mean loss at positions < 256 | mean loss at positions 256–2048 |
|---|---|---|
| NoPE | 1.588 | 3.573 |
| RoPE | 1.478 | 4.405 |
| ALiBi | 1.541 | 1.562 |
| **FoX** | **1.461** | **1.476** |

**How to read this:**
- **RoPE fails** because positions beyond 256 produce rotation angles it never saw in training, so the attention scores at long distances are out of distribution.
- **NoPE fails too.** It still learns a sense of position (a causal model can infer position from how many tokens it is averaging over), and that signal also breaks beyond the training length.
- **ALiBi and FoX stay flat**, because their bias only *subtracts* from the scores of far-away tokens. Distant tokens fade out, so attention at position 2000 looks like what the model saw in training.
- **FoX beats ALiBi by about 0.08 nats at every position**, including inside the training length. In this experiment the learned gate gives a better model overall; it does not extrapolate *more* than the fixed one.
- FoX's training loss is slightly *higher* than ALiBi's and RoPE's (≈1.16 vs ≈1.13), but its validation loss is the lowest, so it overfits less.

---

## Part C: what did the gates learn?

`visualize_gates.py` runs the trained FoX model on validation text and records, for every layer and head, the gate values $f_t$, the decay matrix $\exp(D)$ and the actual attention weights.

### Gates react to the text

![Gates along text](results/gates_text.png)

Top: gate values along a real snippet (grey columns = spaces and newlines). Bottom: the average gate value for each kind of character, per head.

- **Word-boundary heads:** layer 0 heads 0–1 and layer 1 head 1 drop to **f ≈ 0.03–0.05 at every space and newline** (bottom table, "space" and "newline" rows). The top panel shows only one of them, layer 0 head 0, as an example. They "forget everything before the current word".
- **Punctuation heads:** layer 2 head 3 drops at punctuation (0.09) but not at spaces. Layer 2 head 1 does the opposite: it stays open at spaces (0.75) and closes at punctuation (0.14).
- A fixed ALiBi slope cannot do any of this: its decay is the same whatever the character.

### Decay vs. actual attention

![Heatmaps](results/gates_heatmaps.png)

- For the word-boundary head, $\exp(D)$ splits into **one block per word**, and the attention stays mostly inside those blocks.
- $D$ is a strong default, not a hard wall. In layer 3 head 2, a few queries put *all* their attention on the very first character, although $\exp(D) \approx 5 \cdot 10^{-5}$ there (about a 10-nat penalty). A strong enough query–key match can override the decay. This happens rarely (0.3% of that head's attention mass).

### Gate distributions

![Histograms](results/gates_histograms.png)

- **Layer 0 is a set of spikes.** Its input is only the character embedding, so its gate is a lookup table with at most 65 values, one per character. Later layers see context, so their distributions are smooth.
- **No head keeps f ≈ 1.** Medians are 0.3–0.55, and 0.73 for the "longest" head.
- **ALiBi for comparison (orange, bottom row).** Written as a forget gate, ALiBi head $h$ is the constant $f = e^{-m_h}$ (0.78, 0.94, 0.98, 0.996) at every character and in every layer, so each histogram is a single spike at 100%. FoX's gates are spread out because they depend on the character and its context. They also sit much lower than ALiBi's: even FoX's longest head (median 0.73) forgets faster than ALiBi's shortest one (0.78).

### Memory length per head

![Memory length](results/gates_memory.png)

"Memory length" = the average distance at which $\exp(D)$ drops below 0.1. For ALiBi it is exactly $\ln 10 / m_h$: 9, 37, 147 and 589 tokens.

- **Every FoX head is very local.** $\exp(D)$ drops below 0.1 within about 3 characters (7 for layer 3 head 2), and the attention reaches only 1–2 characters back on average.
- ALiBi's fixed slopes force it to keep heads that look 60–140 characters back.
- So, for Part B: FoX's flat curve is partly "easy", because a model that hardly looks back more than ~10 characters never notices that the sequence is longer than in training. This raised the question tested next.

---

## Ablation: does the gate initialisation matter?

The gate is $f_t = \sigma(w_f^\top x_t + b_f)$. In both runs the weights $w_f$ start small ($\mathcal N(0, 0.02)$, so $w_f^\top x_t \approx 0$), so at the start the gate value is set by the **bias** $b_f$ alone. The two runs differ only in that bias.

**Main run: "zero" init.** $b_f = 0$ for every head, so every gate starts at $f \approx \sigma(0) = 0.5$, and the memory at init is $\ln 0.1 / \ln 0.5 \approx 3.3$ tokens. A token 10 positions back starts with weight $0.5^{10} \approx 0.001$ and receives almost no gradient. **Is the short memory learned, or forced by the initialisation?**

**Ablation: "spread" init** (from the paper's appendix). Each head gets its own time scale $T_h$, spaced geometrically from 2 to 128 (the same in every layer). The bias is chosen so that the gate starts at $f_h = e^{-1/T_h}$:

$$b_h = -\log\big(e^{1/T_h} - 1\big) \quad\Rightarrow\quad \sigma(b_h) = e^{-1/T_h}$$

| head | $T_h$ | starting gate $f_h$ | memory at init ($T_h \ln 10$) |
|---|---|---|---|
| 0 | 2 | 0.61 | ≈ 5 tokens |
| 1 | 8 | 0.88 | ≈ 18 tokens |
| 2 | 32 | 0.97 | ≈ 74 tokens |
| 3 | 128 | 0.992 | ≈ 295 tokens |

($T_h$ is roughly the number of tokens over which the memory shrinks by a factor $e$.) The gate weights still start near zero, so the gate can still learn to depend on the content. In code: `spread_gate_bias` in [fox/model.py](fox/model.py), selected with `--gate_bias_init spread` in `train.py` (full command in [How to run](#how-to-run)). Everything else (data, seed, hyperparameters) is the same as in the main run.

![Ablation](results/length_extrapolation_gate_init.png)

![Memory length with spread init](results/gates_memory_spread.png)

| | zero init (main run) | spread init | ALiBi |
|---|---|---|---|
| val loss (ctx 256) | **1.492** | 1.521 | 1.585 |
| train loss (end) | 1.159 | 1.112 | 1.131 |
| P(2048) | **4.37** | 4.49 | 4.76 |
| longest mean attention distance | ~7 chars | **53 chars** | ~144 chars |

**What it shows:**
1. **The initialisation largely decides the memory length.** Heads that start long *stay* long: the $T = 128$ heads end with memory lengths of 22–120 tokens, against at most ~7 with zero init.
2. **Training still pushes towards locality.** In the spread run every head got shorter (the $T = 128$ heads went from ≈295 to 22–120 tokens). With zero init (start ≈3.3) the heads end at 2.5–3.8, and only layer 3 head 2 grows noticeably (to 7.4).
3. **Long memory does not help on this data.** Validation loss is slightly worse and training loss lower, so the model overfits more. Shakespeare character prediction depends mostly on nearby characters.
4. **FoX does not extrapolate only because it is local.** The spread-init model has heads attending 50+ characters back, and its loss is still flat up to 2048.

---

## Limitations and what I would do next

**Limitations (please read the results with these in mind):**
- **One seed per model.** The 0.08-nat gap between FoX and ALiBi is consistent across positions; the 0.02 gap between FoX and RoPE inside the training length, and the 0.03 gap in the ablation, may be noise.
- **Small, short-range task.** Character-level Shakespeare mostly needs local context, so the loss does not keep falling with longer context. The paper shows that on long web documents with 16k-token training contexts. My setting cannot show whether long-memory heads help.
- **All models overfit somewhat** (train ≈ 1.1–1.2 vs. val ≈ 1.5). There is no dropout, to keep the code simple.
- **Simple implementation.** I build the full L×L matrix D (fine up to 2048 tokens). The paper instead computes $c_i - c_j$ on the fly inside a FlashAttention kernel.
- **"FoX (LLaMA)"-style only.** The paper's stronger "Pro" block (output gate, output norm, QK-norm, KV-shift) is not implemented.

**Next steps:**
- **A synthetic "reset" task.** Sequences of `key=value` writes with occasional `RESET` tokens; the query asks for the latest value written *after the last reset*. FoX should solve this by learning f ≈ 0 exactly at `RESET`, which a plain Transformer struggles with. Report accuracy and plot the gates over a sequence.
- **KV-cache pruning with the gates.** Because $D_{ij}$ only decreases as $i$ grows, once a key's decay falls below a threshold it stays there for all future queries, so the key could be dropped from the cache. Part C.3 shows the caveat: a strong query–key match can sometimes override a tiny decay, so the threshold must be chosen carefully.
- **Several seeds**, to put error bars on the FoX vs. ALiBi gap.
- **Longer-range data** (whole books, word-level tokens), to see whether the long-memory heads from the spread initialisation start to pay off.

---

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Part A: math checks (~2 s)
pytest -v

# Part B: train the four models (~5-6 min each on Apple-silicon MPS; uses CUDA if available)
for a in nope rope alibi fox; do python train.py --attn $a --ctx 256 --steps 3000; done
python eval_length.py                     # per-token loss at 1024 and 2048 -> results/length_*

# Part C: gate analysis (~10 s)
python visualize_gates.py                 # -> results/gates_*

# Ablation: spread gate initialisation
python train.py --attn fox --name fox_spread --gate_bias_init spread --ctx 256 --steps 3000
python eval_length.py --variants fox fox_spread alibi --tag gate_init
python visualize_gates.py --ckpt checkpoints/fox_spread.pt --tag spread
```

- **Data:** TinyShakespeare is downloaded automatically into `data/` the first time.
- **Quick smoke test:** add `--steps 20` to any training command.
- **Notebook:** [`fox_pipeline.ipynb`](fox_pipeline.ipynb) walks through the whole pipeline step by step, with all outputs saved. It uses the saved checkpoints by default; set `TRAIN = True` to retrain. It also runs on Colab: see its first cell.

---

## Repository structure

```
fox/
  attention.py        all attention variants as plain functions (naive FoX, fast FoX, ALiBi, gated linear attention)
  model.py            tiny GPT with switchable attention: nope | rope | alibi | fox
  data.py             TinyShakespeare download, character tokenizer, batches
tests/
  test_equivalence.py numerical checks of the math (Part A)
  test_model.py       parameter count and gate initialisation
train.py              trains one variant -> checkpoints/{name}.pt, results/train_log_{name}.json
eval_length.py        per-token loss vs. position at long context, perplexity table, figure
visualize_gates.py    gate analysis figures for a trained FoX model
fox_pipeline.ipynb    the whole pipeline as a notebook, with outputs
results/              all figures and metrics shown in this README
```

`data/` and `checkpoints/` are not committed.

---

## Reference

Zhixuan Lin, Evgenii Nikishin, Xu Owen He, Aaron Courville. *Forgetting Transformer: Softmax Attention with a Forget Gate.* ICLR 2025. [OpenReview](https://openreview.net/forum?id=q2Lnyegkr8) · [arXiv:2503.02130](https://arxiv.org/abs/2503.02130)

This is an independent, minimal implementation written for learning purposes. It does not use the authors' code.
