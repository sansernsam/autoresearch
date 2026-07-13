# CLAUDE.md

Guidance for AI assistants (Claude Code and similar) working in this repository.

## What this repository is

**autoresearch** is a minimal, single-GPU LLM pretraining harness designed for
*autonomous AI research*: an AI agent repeatedly modifies the training code, runs a
fixed 5-minute training experiment, checks whether the validation metric improved,
keeps or discards the change, and loops. The training code is a simplified
single-GPU derivative of [nanochat](https://github.com/karpathy/nanochat).

The single optimization target is **`val_bpb`** (validation bits per byte) —
**lower is better**. It is vocab-size-independent, so architectural and tokenizer-
adjacent changes remain fairly comparable.

## Repository layout

The repo is deliberately tiny. Only three files really matter:

| File | Role | Who edits it |
|---|---|---|
| `prepare.py` | Fixed constants, one-time data prep (downloads parquet shards, trains a BPE tokenizer), and runtime utilities (dataloader, `evaluate_bpb`) | **Nobody — read-only by convention** |
| `train.py` | The full GPT model, MuonAdamW optimizer, hyperparameters, and training loop | **The AI agent** (this is the experiment surface) |
| `program.md` | Instructions/"skill" describing the autonomous experiment loop | **The human** |

Supporting files:

- `pyproject.toml` — dependencies, managed with [uv](https://docs.astral.sh/uv/). Python `>=3.10` (`.python-version` pins 3.10). PyTorch 2.9.1 is pulled from the `pytorch-cu128` index (CUDA 12.8).
- `analysis.ipynb` — notebook that plots experiment progress from `results.tsv` (kept/discarded experiments, running-best frontier) and saves `progress.png`.
- `results.tsv` — experiment log, **gitignored, never committed**.
- `README.md` — project context, quick start, tuning tips for smaller hardware, and notable forks.

There are no tests, no linters, and no CI in this repo — verification is "the
training run completes and prints a summary".

## Hard rules and conventions

1. **Never modify `prepare.py`.** It contains the fixed evaluation harness
   (`evaluate_bpb`), the dataloader, the tokenizer utilities, and the fixed
   constants (`MAX_SEQ_LEN=2048`, `TIME_BUDGET=300` seconds, `EVAL_TOKENS`).
   These make experiments comparable; changing them invalidates all results.
2. **Only `train.py` is fair game for experiments.** Architecture, optimizer,
   hyperparameters, batch size, model size, training loop — anything, as long as
   it runs without crashing and respects the time budget.
3. **No new dependencies.** Use only what is already in `pyproject.toml`.
4. **Fixed 5-minute time budget.** Training wall-clock (excluding startup and
   torch.compile warmup — the first 10 steps are not counted) always runs
   `TIME_BUDGET = 300` seconds. Do not circumvent this.
5. **Simplicity criterion.** All else equal, simpler wins. A tiny val_bpb gain
   that adds hacky complexity is not worth keeping; an equal-or-better result
   from *deleting* code is a great outcome.
6. **VRAM is a soft constraint.** Modest increases are fine for real gains, but
   it should not blow up dramatically.
7. **`results.tsv` stays untracked.** Log experiments there but never commit it.
8. **Hardware assumption:** a single NVIDIA GPU (tested on H100). The code loads
   a Flash Attention 3 kernel via `kernels` (Hopper uses `varunneal/flash-attention-3`,
   other GPUs fall back to `kernels-community/flash-attn3`). There is no CPU/MPS path;
   see the README's "Platform support" section and notable forks for other hardware.

## Development workflow

### One-time setup

```bash
uv sync                 # install dependencies
uv run prepare.py       # download data shards + train tokenizer (~2 min)
```

Data and the tokenizer are cached in `~/.cache/autoresearch/` (`data/` and
`tokenizer/`). `prepare.py --num-shards N` downloads fewer shards for testing;
the validation shard (`shard_06542.parquet`) is always pinned and downloaded.

### Running an experiment

```bash
uv run train.py > run.log 2>&1     # redirect output — do NOT tee or stream into context
grep "^val_bpb:\|^peak_vram_mb:" run.log   # extract the key metrics
```

The script prints a final summary block after `---`:

```
val_bpb:          0.997900
training_seconds: 300.1
total_seconds:    325.9
peak_vram_mb:     45060.2
mfu_percent:      39.80
total_tokens_M:   499.6
num_steps:        953
num_params_M:     50.3
depth:            8
```

If the grep is empty, the run crashed — read `tail -n 50 run.log` for the trace.
If a run exceeds ~10 minutes total, kill it and treat it as a failure.

### The autonomous experiment loop (from `program.md`)

Experiments run on a dedicated branch named `autoresearch/<tag>` (e.g.
`autoresearch/mar5`), created fresh from master. The loop:

1. Modify `train.py` with one experimental idea.
2. `git commit` the change.
3. Run `uv run train.py > run.log 2>&1`.
4. Grep the results out of `run.log`.
5. Log a row to `results.tsv` (untracked).
6. If `val_bpb` improved (lower): keep the commit and advance the branch.
   If equal or worse: `git reset` back to the previous state.
7. Repeat. Once started, the loop runs indefinitely without asking the human
   for permission to continue.

Crashes: fix trivial bugs (typos, missing imports) and re-run; if the idea is
fundamentally broken, log it as `crash` and move on.

### results.tsv format

Tab-separated (never commas — descriptions may contain them), 5 columns with a
header row:

```
commit	val_bpb	memory_gb	status	description
a1b2c3d	0.997900	44.0	keep	baseline
b2c3d4e	0.993200	44.2	keep	increase LR to 0.04
c3d4e5f	1.005000	44.0	discard	switch to GeLU activation
d4e5f6g	0.000000	0.0	crash	double model width (OOM)
```

- `commit`: short (7-char) git hash
- `val_bpb`: 6 decimal places; `0.000000` for crashes
- `memory_gb`: `peak_vram_mb / 1024`, rounded to 1 decimal; `0.0` for crashes
- `status`: `keep`, `discard`, or `crash`
- `description`: short free text of what was tried

The **first run of any fresh setup must be the unmodified baseline**.

## Architecture of `train.py` (current state)

Single file, roughly four sections:

1. **GPT model** (`GPTConfig`, `CausalSelfAttention`, `MLP`, `Block`, `GPT`):
   - Rotary embeddings, RMSNorm (functional `norm()`), QK-norm.
   - ReLU² MLP (`F.relu(x).square()`), no biases anywhere.
   - Flash Attention 3 with **sliding-window pattern** `WINDOW_PATTERN` ("S" =
     half-context window, "L" = full context; default `"SSSL"`, last layer forced long).
   - **Value embeddings (ResFormer-style)** on alternating layers (`has_ve`),
     mixed in via a learned, input-dependent sigmoid gate.
   - Per-layer learned scalars: `resid_lambdas` (residual scaling) and
     `x0_lambdas` (skip connection back to the embedded input `x0`).
   - Logit softcap at 15 via `tanh`.
   - Model is built on the `meta` device, then materialized and initialized;
     embeddings are cast to bf16; the whole model is `torch.compile`d.
2. **MuonAdamW optimizer**: Muon (polar-express orthogonalization + NorMuon
   variance reduction + cautious weight decay) for 2D matrix params, grouped and
   stacked by shape; AdamW for embeddings/unembedding/scalars. Both steps are
   `torch.compile`d with 0-D CPU tensors for hyperparameters to avoid
   recompilation. AdamW LRs scale by `1/sqrt(model_dim/768)`.
3. **Hyperparameters** — plain module-level constants (no CLI flags); edit them
   directly. Key knobs: `DEPTH` (model size driver; `model_dim = DEPTH * ASPECT_RATIO`
   rounded up to a multiple of `HEAD_DIM`), `DEVICE_BATCH_SIZE`, `TOTAL_BATCH_SIZE`
   (gradient accumulation is derived), the various LRs, `WARMUP_RATIO`/`WARMDOWN_RATIO`.
4. **Training loop**: time-based (not step-based). Progress = elapsed training
   time / `TIME_BUDGET`; LR schedule, Muon momentum warmup, and weight-decay decay
   are all functions of progress or step. First 10 steps are excluded from the
   time budget (compile warmup). NaN/exploding loss triggers immediate `exit(1)`
   with `FAIL`. Python GC is frozen/disabled after step 0 to avoid stalls.
   After the loop: `model.eval()` then `evaluate_bpb(...)` produces the final metric.

## Key details in `prepare.py` (for reference — do not edit)

- Data: `karpathy/climbmix-400b-shuffle` parquet shards from Hugging Face;
  shard `06542` is the pinned validation shard.
- Tokenizer: rustbpe-trained BPE, `VOCAB_SIZE = 8192` (4 reserved special
  tokens, `<|reserved_0|>` used as BOS), saved as a tiktoken `Encoding` pickle
  plus a `token_bytes.pt` lookup used by the BPB metric.
- Dataloader: BOS-aligned, best-fit document packing, 100% utilization (no
  padding), pinned-memory CPU→GPU double buffering.
- `evaluate_bpb`: sums per-token cross-entropy in nats and target byte lengths,
  excludes special tokens, converts to bits/byte. Always evaluates at the fixed
  `MAX_SEQ_LEN` over `EVAL_TOKENS` tokens.

## Git conventions

- Ordinary development happens on feature branches; autonomous experiment runs
  happen on `autoresearch/<tag>` branches.
- Commit messages in the history are short and descriptive, often with
  conventional-commit-style prefixes (e.g. `fix(analysis): ...`); a one-line
  summary of what the experiment/change did is the norm.
- Note: `.gitignore` lists `CLAUDE.md` and `AGENTS.md` (upstream treats agent
  prompt files as per-session generated artifacts). This checked-in copy was
  added deliberately with `git add -f`.
- Also gitignored: `.venv/`, `worktrees/`, `results/`, `queue/`, `dev/`,
  `results.tsv`.
