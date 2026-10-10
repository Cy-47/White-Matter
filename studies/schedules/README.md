# Figure 7a: iteration schedules

The recipe matrix has 32 schedule cells at each of seeds 1337 and 1338:
no-gradient passes 0/1/2/4, gradient passes 1/2, and TP/C4/C8/C16 execution.
TP uses token-parallel Jacobi iteration; C4, C8, and C16 use 4, 8, and 16
cyclic groups, respectively.
Every recipe uses the same 16-layer k8 architecture, 20,000 updates, global
batch 8, length 2048, and sequential reading of a validated paper cache.
The TP recipes use activation checkpointing for their gradient passes.

For a cell, submit its recipe and keep its outputs under the matching seed and
arm directory:

```bash
sbatch studies/schedules/slurm/train.sbatch \
  studies/schedules/recipes/seed1337/ng1_g2_c8.yaml \
  /path/to/fineweb_edu_cache \
  outputs/studies/schedules/seed1337/ng1_g2_c8
```

Figure 7a measures the trained schedule, a C16 approximation, and a Jacobi
convergence curve. Use `studies/schedules/slurm/evaluate.sbatch` with mode `native`,
`cyclic16`, or `tp`, writing `eval_<mode>.json` inside the arm's output
directory. Evaluate native first: TP reads its target from `eval_native.json`,
or from the evaluator's `--native-result` path. For C16-trained cells the native
curve is also the C16 curve. A TP-trained cell can use its native curve for TP
metrics. Once all curves are available,
`python -m studies.schedules.analyze` writes per-seed and two-seed mean
summaries. This analysis belongs to Figure 7a; Figure 7b uses the
three-pass protocol in its own study.

Aggregate both seeds' curves before selecting metrics:

```bash
python -m studies.schedules.analyze --results-dir outputs/studies/schedules \
  --per-seed-output outputs/studies/schedules/per_seed.csv \
  --averaged-output outputs/studies/schedules/mean.csv
```

Evaluation defaults to batch size 128 and compiled pass kernels. Each batch
shares pass prefixes. Native and C16 stop after three consecutive relative
perplexity changes below 0.1%, once the trained pass count has been reached.
TP stops within 1% of the best observed native perplexity. Both checks use all
5,000 test rows. The evaluator saves progress after each batch and resumes it
when the checkpoint, data metadata, source, and settings match. GPU memory
exhaustion stops evaluation and preserves the configured batch size. The Slurm wrapper requeues a run
after its time-limit signal.

Native and C16 have a ceiling of 32 passes. Jacobi uses the paper's ceiling for
each arm: 128 for `ng4_g1_c8`, 96 for `ng4_g2_c4` and `ng4_g2_c16`, and 32 otherwise.
The evaluator's `--last-pass` option can extend Jacobi curves further.
Use `--no-early-stop` to measure the full paper horizons. These options can
also follow the four positional arguments to the Slurm wrapper.

The mean table selects metrics from pointwise mean perplexities at passes
observed for both seeds. A stopped C16 curve reports its final pass and
perplexity; its pass-32 field stays empty. A mean Jacobi crossing can remain
censored when one seed stops before the other reaches the target.

The public builder's source-order cache uses different test rows from the
paper. Evaluation accepts it with `--allow-source-order-cache` and records
its build metadata in the result.

An empty `jacobi_passes_within_1pct` field means the threshold was not reached:
`jacobi_passes_within_1pct_censored` is true and `jacobi_max_evaluated_pass`
records the observation ceiling. The schedule plot renders this as a bound
such as `>96`. The paper's averaged curves cross at 36 for `ng4_g2_c4` and 105
for `ng4_g1_c8`; `ng4_g2_c16` remains above the threshold through pass 96.
If a TP-trained cell has a separate `eval_tp.json`, aggregation uses it;
otherwise its native curve supplies the Jacobi curve.
