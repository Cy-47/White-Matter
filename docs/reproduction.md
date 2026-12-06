# Reproduction tools

The repository and source distribution include the complete reproduction code.
The wheel installs only the reusable `white_matter` package.

| Directory | Purpose |
| --- | --- |
| `src/white_matter/` | Model families, feedback blocks, and attention kernels |
| `training/`, `evals/` | Shared training and evaluation commands |
| `recipes/paper/` | Main quality configurations |
| `recipes/benchmarks/`, `benchmarks/` | Runtime controls and measurement tools |
| `studies/` | Ablation models, recipes, evaluation protocols, and analysis |
| `scripts/` | Data preparation, checkpoint conversion, and package checks |
| `slurm/` | Portable cluster launch examples |
| `tests/` | CPU checks, CUDA correctness gates, and typing contracts |

Run checkout commands from the repository root after installing the data,
training, and GPU dependencies:

```bash
pip install -e '.[research,flash-attn]'
```

See the [installation guide](installation.md) for CUDA setup. Activate that environment before submitting
Slurm jobs. Pass your account, partition, and GPU type at submission time.

Training automatically resumes an output directory containing `ckpt_full.pt`.
If metrics or model exports exist without that checkpoint, choose a new output
directory; training refuses to mix a fresh trajectory with existing artifacts.
To resume an external checkpoint, pass `--resume-from-checkpoint` and a new
output directory.

CUDA study evaluators and recipes with `loss_backend: cce` also require the
tested Cut Cross-Entropy revision, which provides `cce_exact`:

```bash
pip install 'cut-cross-entropy @ git+https://github.com/apple/ml-cross-entropy.git@b7a02791b234e187b524fb1dba6a812d521b203a'
```

Install the `dev` extra to run tests and build distributions. The optional
lm-eval tests additionally require the harness revision in the main guide.

## Data

Build the FineWeb-Edu cache used by the paper recipes:

```bash
pip install -e '.[research]'
python scripts/prepare_fineweb_edu.py --reproduce-paper-order
```

The `research` extra includes Gigatoken. To require its Hugging Face compatibility
backend explicitly:

```bash
python scripts/prepare_fineweb_edu.py --reproduce-paper-order --tokenizer-backend gigatoken
```

The default (`--tokenizer-backend auto`) uses Gigatoken when installed and
Hugging Face otherwise. Use `--tokenizer-backend hf` to force Hugging Face. Both backends use
identical filtering, EOS packing, and partitioning; the selected backend and
installed tokenizer package versions are recorded in `cache_meta.json`.
An explicitly requested but unavailable Gigatoken backend raises an error.
Automatic selection warns when Gigatoken is missing and the builder falls back
to slower Hugging Face tokenization. Explicit `--tokenizer-backend hf` selection
does not warn.
A broken installation or failing tokenizer also raises rather than silently
switching tokenizers. Omit `--reproduce-paper-order` for continuous source-order
packing; in paper mode the eight logical partitions are independent of `--workers`.

Run the opt-in real-data parity test after installing the `dev` extra:

```bash
WM_TEST_TOKENIZER_PARITY=1 python -m pytest --noconftest -s tests/integration/test_qwen_cache_parity.py
```

This downloads the Qwen3 tokenizer and streams 512 qualifying FineWeb-Edu
documents. It compares exact token IDs (plus Unicode, code, and special-token
edge cases) and packed `.npy` bytes across backends and batch sizes. The output
records resolved model/dataset revisions, package versions, and the cache hash.
This sample check does not establish equality for the entire corpus.

The cache is written to `data/cache_fineweb_edu_20b_len2048`.
Study commands validate the data settings and array layout.

### Train the 32K or 16K byte-level BPE tokenizer

Both tokenizers train on the continuous source-order cache of
`karpathy/fineweb-edu-100b-shuffle`, packed with Qwen3-0.6B-Base and EOS 151643:

```bash
python scripts/prepare_fineweb_edu.py --tokenizer-backend gigatoken \
  --output data/fineweb_edu_qwen_source_order
python -m scripts.train_tokenizer \
  --source-cache data/fineweb_edu_qwen_source_order \
  --source-tokenizer /path/to/qwen3/tokenizer.json \
  --output data/tokenizer_32k --vocab-size 32768
```

The trainer reads 128 evenly spaced windows of 8,192 rows from the 9,765,625
training rows and keeps documents bounded by EOS in each window (2,092,448
documents, 9,967,003,995 UTF-8 bytes in the historical sample). It uses Qwen3's
normalizer and pre-tokenizer, the full byte alphabet, a minimum frequency of 2,
and a maximum token length of 128. Both tokenizers place `<|endoftext|>` at
ID 0. Pass `--vocab-size 16384 --output data/tokenizer_16k` for the 16K variant.
Historical runs used `tokenizers==0.22.2` and `gigatoken==0.9.0`.

Build a fresh cache with the saved tokenizer:

```bash
python scripts/prepare_fineweb_edu.py --tokenizer data/tokenizer_32k \
  --output data/fineweb_edu_32k
```

The historical caches decoded and re-encoded each original Qwen split in source
order into 2,048-token `uint16` rows, with remaining tokens stored in
`train_tail.npy`, `val_tail.npy`, and `test_tail.npy`.

| Vocabulary | Train rows / tail tokens | Validation rows / tail tokens | Test rows / tail tokens |
| --- | ---: | ---: | ---: |
| 32,768 | 9,963,421 / 374 | 2,040 / 1,268 | 5,098 / 1,787 |
| 16,384 | 10,644,921 / 1,395 | 2,179 / 1,166 | 5,448 / 1,432 |

Use the matching historical cache for exact split reproduction and keep its
tails when copying or converting it.

For a 32K training run, set `model.vocab_size: 32768`, `model.eos_token_id: 0`,
`data.eos_token_id: 0`, and `data.tokenizer: data/tokenizer_32k` in the recipe,
and pass the matching cache via `--data-dir`. Set
`model.document_separator_token_id: 0` when the recipe uses EOS as a document
separator. For 16K, set `model.vocab_size: 16384` and point to the 16K
tokenizer and cache.

Training saves a resume checkpoint every 45 minutes, at the next completed
update. It also saves on preemption and at completion. Use
`--save-every-seconds 1800` for a 30-minute interval, or `--save-every N` for
an explicit update interval. Each periodic save replaces `ckpt_full.pt` and
the `latest/` model export.

## Legacy checkpoint conversion

Training in this repository exports Hugging Face checkpoints directly. For a
trusted checkpoint in the legacy `.pt` format, use:

```bash
python scripts/import_paper_eval_checkpoints.py \
  --architecture lckv_w4 \
  --checkpoint /path/to/final_model.pt \
  --output outputs/imported/lckv_w4
```

Use `--help` for supported architectures. Conversion validates tensor names and
shapes, preserves tied embeddings, and refuses to overwrite an existing export.
It loads Python pickle data, so the input must come from a trusted source.

## Exact autoregressive held-out evaluation

Evaluate WhiteMatter or LCKV through the complete model's exact AR prefill:

```bash
sbatch --account=YOUR_ACCOUNT --partition=YOUR_PARTITION \
  slurm/evaluate_paper_ar_heldout.sbatch \
  outputs/imported/lckv_w4 /path/to/fineweb_edu_cache outputs/evals/lckv_ar.json \
  --batch-size 16
```

The launcher uses the active Python environment and accepts the options from
`python -m evals.heldout_ar --help`, including `--mode configured` to evaluate
the checkpoint's original execution schedule.

## Additional evaluation tasks

Install the pinned lm-eval harness from the main guide, then run the portable
launcher with an explicit checkpoint and output path:

```bash
sbatch --account=YOUR_ACCOUNT --partition=YOUR_PARTITION \
  slurm/evaluate_paper_additions.sbatch \
  outputs/imported/lckv_w4 outputs/evals/lckv_extra.json smoke --batch-size 8
```

The groups are `smoke`, `likelihood` (BLiMP, SciQ, ReCoRD), and `generation`
(SQuAD completion). Extra arguments go to `evals.lm_eval`; use `--prefill-mode cyclic` to
override the checkpoint's configured WhiteMatter prefill policy.

## Main-body experiment map

The checkout supports the current paper's main-body experiments. Rebuilding
the data follows the documented protocol; exact published numbers additionally
require the original token cache and checkpoints. Throughput depends on the
GPU and software environment.

| Experiment | Entry points | Collected result |
| --- | --- | --- |
| Main training at both scales | `training.train`, `recipes/paper/*.yaml` | Complete `final/` checkpoint |
| Held-out quality | `evals.heldout` | `heldout.json` |
| Exact-AR quality | `evals.heldout_ar` for WhiteMatter/LCKV | `heldout_ar.json` |
| All downstream table tasks | `evals.lm_eval` | `lm_eval.json` |
| Quality tables and model sizes | `evals.paper` | `quality.csv` |
| Controlled prefill convergence | `studies.prefill_convergence` | Joined quality/timing JSON |
| Batch-64 inference throughput/memory | `benchmarks.paper`, `benchmarks.paper_report` | `runtime.csv` |
| Schedule matrix | `studies.schedules` | Per-seed and mean-curve metric CSVs |
| Rank and connectivity | `studies.rank`, `studies.shared_mixture` | Complete ablation CSV |
| Main-body compute-cost ratios | `benchmarks.flops` | Per-operation and per-token FLOP JSON |

### Main quality suite

Use `outputs/<recipe-name>/` for each model, with the final HF export at
`final/`. Run held-out and downstream evaluation on every main recipe except
`lckv_w13_1p3b` (a runtime control). For WhiteMatter and LCKV also run exact AR:

```bash
python -m evals.heldout --model outputs/white_matter_k8/final \
  --data-dir /path/to/cache --output outputs/white_matter_k8/heldout.json
python -m evals.heldout_ar --model outputs/white_matter_k8/final \
  --data-dir /path/to/cache --output outputs/white_matter_k8/heldout_ar.json
python -m evals.lm_eval --model outputs/white_matter_k8/final \
  --output outputs/white_matter_k8/lm_eval.json
```

The default task list covers every displayed main-body task, including BLiMP,
SciQ, ReCoRD, and SQuAD-Completion v1. WhiteMatter prefill defaults to its
configured execution schedule. Task subsets may be saved as `lm_eval_*.json`
inside each model directory. Keep the checkpoint, harness revision, and
protocol identical across subsets. Full result collection requires all nine
models, complete splits, final checkpoints, and matching checkpoint hashes:

```bash
python -m evals.paper --results-dir outputs --output outputs/quality.csv
```

The collector averages the 11 unrounded non-perplexity scores. WikiText uses
word perplexity; LAMBADA uses token perplexity. Parameter counts count the tied
embedding/output matrix once. KV fractions are relative to each architecture's
own full-depth cache; `kv_channels` also permits comparisons across depths.

Quality evaluation retains FP32 checkpoint weights with BF16 decoder autocast
on CUDA. Held-out scoring also uses BF16 head autocast; downstream likelihoods
use an FP32 head, matching the archived harness. Runtime benchmarks instead
store parameters in BF16.

### Runtime and FLOPs

```bash
python -m benchmarks.paper --dry-run
python -m benchmarks.paper --output outputs/runtime
python -m benchmarks.paper_report outputs/runtime/<prefill-run> outputs/runtime/<decode-run> \
  --output outputs/runtime.csv
python -m benchmarks.flops --output outputs/flops.json
```

The runtime preset measures four architectures at batch 64, prompt length
2048, and 128 timed decode steps. It uses the full resident prefill batch;
capacity search is a separate optional benchmark. The report rejects missing
cases, model configurations that differ from the preset recipes, non-BF16
parameter storage, protocol mismatches, and mixed GPU types. Use RTX A6000 for comparison
with the paper.

FLOPs count actual decoder forward/backward execution with the production
CUDA attention operators, two operations per multiply-add, causal pair counts,
and the five-GEMM attention-backward convention. They exclude the LM head,
optimizer, and document segmentation. Compiler fusion is disabled during
counting. Selective checkpointing saves matrix products; any remaining
recomputed matrix products are visible in the per-operation record. FusedKV
uses the paper's cached inference workload: all source-layer prompt tokens,
only the last token through reconstruction layers, and explicit cache-fusion
arithmetic. Vanilla and FusedKV counts are checked against independent formulas.

### Figures

Install `pip install -e '.[research]'` to render PDF/PNG figures from collected
results, without the manuscript checkout:

```bash
python scripts/plot_experiments.py quality --input outputs/quality.csv --output outputs/quality.pdf
python scripts/plot_experiments.py runtime --input outputs/runtime.csv --output outputs/runtime.pdf
python scripts/plot_experiments.py schedules --input outputs/studies/schedules/mean.csv --output outputs/schedules.pdf
python scripts/plot_experiments.py rank --input outputs/studies/rank/summary.csv --output outputs/rank.pdf
```

See [controlled convergence](../studies/prefill_convergence/README.md) for its
full data/training/measurement workflow and figure command. Each ablation's
README documents its training and evaluation protocol.

WhiteMatter defaults to `include_top_output=True`: the mixer reads the feedback
block input and every feedback layer output (L+1 sources for L layers). Set
`include_top_output=False` to reproduce the paper's L-source mixer, which omits
the final feedback layer output. The paper recipes and checkpoint importer set
this explicitly. When loading older checkpoints whose configuration lacks this
field, pass `include_top_output=False` to `from_pretrained`; the new default
changes the pool and router parameter shapes.

WhiteMatter also defaults to `use_dummy_token=False`, using strict-past attention
without a learned initial slot. Paper and study reproduction recipes retain
`use_dummy_token=True`. Pass that option explicitly when loading older
checkpoints whose saved configuration does not contain it.
