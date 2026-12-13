# Certifying Idle-Timeout Tree Monitors under Gap Delay and Packet Buffering

Version 3.0.0 is a standalone research package for exact gap-delay and ordered-buffering certification, a maximum-interarrival-gap feature extension, and matched feature ablations. All results concern a specified integer-time idle-timeout exporter, an integer tree ensemble, and an OR over record alarms. They do not certify arbitrary intrusion detectors or live application behavior.

The implemented scopes are separate:

| Implementation | Features | Allowed transformation | Result |
|---|---|---|---|
| `core.py` | 12 duration-reducible features | Nonnegative additions to all interpacket gaps | Exact full, fixed-partition and cut-only minimum completion delays |
| `extensions.py` | 12 duration-reducible features | Noncompressing delays restricted by a direction mask; optional bounded additional positive gap jitter | Exact masked costs or benign witnesses with stable partitions under the specified jitter |
| `buffering.py` | 12 duration-reducible features | Ordered packet arrivals no earlier than release times, first arrival anchored; gaps may shrink | Exact full and fixed-original-partition minimum final-arrival delay |
| `maxgap.py` | 12 duration-reducible features plus maximum internal gap, zero for a singleton | Noncompressing additions to all gaps | Exact full, fixed-partition and cut-only minimum completion delays |

The 13-feature maximum-gap extension has **not** been combined with buffering, direction masks or jitter. No such combined certificate is claimed.

## Contents and reproducibility

This repository includes the two checksum-pinned raw JSON inputs, processed cohorts, configuration, fitted integer-tree models, learned checkpoints, per-transcript outcomes, aggregate tables, figures, tests and audit scripts. It requires no private data, sibling project, external model checkpoint or GPU to reproduce the experiments described here. Installing the pinned dependencies requires access to a Python package index; the bundled experiment inputs permit subsequent local execution. Full native CertTA and unchanged TANTRA pipelines are outside the packaged comparisons, as detailed below.

Run every command from this directory. Preserve a copy of the supplied observations before regeneration, since most scripts overwrite their output files. File and directory names such as `results/revision/` and `results/editorial/` are stable artifact identifiers. The parameter grid is defined by `configs/main.json`, the runner defaults, and the saved protocol JSON files. The raw inputs are authenticated by `input_manifest.json`; `fetch_data.py` verifies an existing matching file without downloading it.

To check the delivered file inventory without running experiments:

```bash
python - <<'PY'
from pathlib import Path
import hashlib, json
manifest = json.loads(Path("REVISION_CHECKSUMS.json").read_text())
for name, expected in manifest["sha256"].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name
print("Verified", len(manifest["sha256"]), "files")
PY
```

For scientific checks of the supplied outcomes, run `python audit_revision.py`, `python audit_maxgap.py` and `python audit_editorial.py` after installing dependencies. These audits replay stored witnesses and include selected optimum/model recomputations; they are not merely checksum checks. They write audit summaries. To recreate fitted models and experiment outcomes, execute all command blocks in the three experiment sections below. The package includes the reference data and models used by cross-checks; the baseline driver regenerates and compares all 30 reference models before dependent comparisons use the saved arrays.

## Environment and baseline experiments

Use Python 3.12 on a 64-bit system. Recorded core versions are pinned in `requirements.txt`; the external certification and learned timing comparisons additionally use `requirements-revision.txt`. The recorded host was macOS 14.8.1, Apple M3 Pro, 12 CPU cores and 18 GB memory. CPU execution is supported; learned training selects Apple MPS when available.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-revision.txt
python run_all.py --skip-replay
```

The baseline driver authenticates the two bundled public inputs (or fetches a missing input from its pinned URL), prepares grouped cohorts, runs exhaustive checks, fits 30 forests, runs exact and empirical comparisons, and checks the recorded results. `--quick` runs preparation and exhaustive checks only. `--skip-replay` retains the recorded local timing observations; omit it to repeat the generated-token UDP loopback measurement. That measurement uses `127.0.0.1` only and is hardware dependent. `run_all.py` runs the baseline grid. The complete experiment suite also requires the commands in the following two sections, in order.

## Model controls and comparator experiments

The package includes all recorded model-grid and comparator outputs. To regenerate them after the baseline experiments, run:

```bash
python run_revision.py --workers 4 --force
python tests/test_extensions.py
python tests/test_milp.py
python run_solver.py --workers 2
python run_external.py --workers 4
python run_learned_timing.py
python audit_revision.py
python make_revision_figures.py
python make_mechanism_figure.py
```

`run_revision.py` evaluates 13 timeouts (100, 150, 200, 250, 300, 500, 750 ms; 1, 5, 15, 30, 60, 120 s) at fixed absolute budgets. It compares timeout-specific refits with a frozen 100 ms classifier/threshold, five deterministic grouped assignments and three forest seeds, gradient-boosted trees, and training with additional contiguous fragments. Without `--force`, complete saved model-evaluation files are reused; constrained-witness files are recomputed. `--phase main` or `--phase constraints` selects one part. Preserve an archival copy if comparing regenerated timing fields with the supplied observations.

`audit_revision.py` checks source-input checksums, recalculates all summary counts and clean decisions, replays all saved witnesses, recomputes two exact optima per evaluated configuration and all masked/slack optima, checks the matching reference models, and refits a forest and a boosted ensemble. It writes `results/revision/audited_summary.json`, including fragment and quantization diagnostics. This audit is meaningful for the supplied complete grid and intentionally fails on missing or inconsistent records.

The two figure scripts regenerate the four model-control, comparator and mechanism figures into `figures/`, using only the recorded data and the structural example. `revision_figure_data.json` retains the exact plotted series and input hashes.

The external comparison can be rerun under a separate output prefix:

```bash
python run_external.py --workers 4 --output-prefix revision_external_repeat
```

Full seeded repetitions are already recorded in `results/revision_external_*`. Runtime fields are not expected to reproduce. Learned checkpoints can produce slightly different integer delays on CPU and MPS; the audit reproduced all 29,484 classification outcomes, while 1,258 total delays differed by at most two microseconds. Classification and budget validity, rather than bit-identical learned proposals across accelerators, are the reproducibility claim.

## Buffering, maximum gap and feature ablation

Run these commands from the package directory after the baseline and model-control commands above. The package includes all required inputs, reference models and recorded outputs, so these commands also run directly on an unpacked copy with dependencies installed.

```bash
python tests/test_buffering.py
python tests/test_maxgap.py
python run_buffering.py --workers 4 --force
python run_maxgap.py --phase all --workers 4 --force
python run_feature_ablation.py --workers 4
python audit_maxgap.py
python audit_editorial.py
python make_editorial_figure.py
```

The buffering and maximum-gap studies each contain 20 configurations: both datasets at 100 ms and 5 s with three seeds on the original split (12 configurations), plus four further TII grouped assignments at both timeouts with seed 17 (8 configurations). Each study evaluates 17,670 model/transcript pairs. Buffering retains the existing saved models and thresholds. Maximum-gap models are fitted with the same forest settings, fragment weights, and 1% validation-benign FPR target. They are different predictors from the 12-feature models, so their optima have no cross-model inclusion ordering. Report realized test FPR as well as clean and certified detection.

The feature ablation has 36 configurations: two datasets, two timeouts, three forest seeds and three feature arms. It fits 24 subset models and verifies all 12 full-feature model refits against the saved arrays and thresholds before reusing the full-feature results. It evaluates 30,294 model/transcript pairs. The arms use all 12 features, the eight static features, or the four duration-derived features. The last arm includes packet/byte rates and therefore is not a pure timing-information ablation. All arms retain the same validation threshold protocol; test robustness does not select a model or threshold. Per-category counts and realized test FPR are retained. `--summarize-only` derives category counts from existing checked records without fitting or evaluation.

The original split has 864 CIC-DoH test transcripts (506 malicious, 358 benign) and 819 TII transcripts (361 malicious, 458 benign). Additional TII assignments have the following denominators; they overlap the same finite data collection and are not independent environments:

| Assignment | Test transcripts | Malicious | Benign |
|---|---:|---:|---:|
| 1 | 977 | 441 | 536 |
| 2 | 934 | 429 | 505 |
| 3 | 892 | 446 | 446 |
| 4 | 983 | 368 | 615 |

`audit_editorial.py` independently rebuilds features and traverses saved trees in ordinary Python. It recalculates all 76 validation thresholds, clean decisions/scores, CDR counts, category counts, denominators and required cost inequalities. It independently replays all stored witnesses and recomputes two initially detected optimum sets per maximum-gap/buffering configuration. The recorded audit passed:

| Study | Configurations | Records checked | Witnesses replayed | Recomputed optimum sets |
|---|---:|---:|---:|---:|
| Maximum gap | 20 | 17,670 | 3,865 | 40 |
| Buffering | 20 | 17,670 | 26,097 | 40 |
| Feature ablation | 36 | 30,294 | 6,688 | 10,098 static-only structural checks |

The static-only checks require the fixed-partition cost to be zero on a clean miss and infinity on a clean detection, and the full cost to equal the cut-only cost. This isolates exporter-created boundaries from within-record timing changes. The audit writes `results/editorial/audited_summary.json`; observed output is retained in `audit_run.log`. The maximum-gap and buffering unit tests separately provide independent exhaustive optimum checks, described below.

`make_editorial_figure.py` regenerates `figures/editorial_extensions.pdf` and `.png`, comparing gap-additive and buffered CDR on the same saved predictors. It checks raw records against summary counts and retains plotted values and source hashes in `editorial_extensions_data.json`. If `../images` exists, the script also copies the figure there; no parent directory or external project file is required.

Reproduction overwrites the corresponding experiment outputs; preserve the supplied observations separately if comparing runtimes. The buffering and maximum-gap scripts reuse complete cached configurations without `--force`. Runtime figures describe the recorded concurrent workload, not a controlled speedup comparison. Maximum-gap runtime summaries condition on clean-alarm-positive inputs, including false positives; buffering timing includes full and fixed optimization on all inputs.

## Files

| File or directory | Purpose |
|---|---|
| `flowbound/core.py` | Exact integer monitor, duration sweep, DAG costs and witnesses |
| `flowbound/extensions.py` | Direction masks and bounded positive-jitter witnesses with stable partitions |
| `flowbound/milp.py` | Independent leaf/path-constraint MILP formulation |
| `flowbound/buffering.py`, `flowbound/maxgap.py` | Separate exact buffering and maximum-gap extensions |
| `tests/test_buffering.py`, `tests/test_maxgap.py` | Independent exhaustive release-schedule and maximum-gap checks |
| `run_buffering.py`, `run_maxgap.py`, `run_feature_ablation.py` | Buffering, maximum-gap and matched-feature experiments |
| `audit_editorial.py`, `results/editorial/audited_summary.json` | Independent scalar-monitor audit and results |
| `results/editorial/` | Recorded buffering, maximum-gap and feature-ablation outcomes, models, protocols and tests |
| `make_editorial_figure.py` | Matched gap-additive/buffered figure and source provenance |
| `input_manifest.json`, `fetch_data.py`, `prepare.py` | Public-input hashes, retrieval and grouped cohort preparation |
| `tests/test_exact.py`, `tests/test_intervals.py` | Independent exhaustive and interval checks |
| `tests/test_extensions.py`, `tests/test_milp.py` | Exhaustive checks for masked/slack costs and the independent MILP |
| `run_experiments.py`, `run_baselines.py`, `run_extended.py` | Baseline forest grid, search/smoothing and scaling |
| `run_replay.py` | Generated-token local timing replay |
| `run_revision.py` | Fixed-budget, frozen/refit, grouped-split, boosted-tree, training and constraint experiments |
| `run_external.py` | Released CertTA kernels with explicit base-classifier adapters |
| `run_learned_timing.py` | TANTRA-based learned timing comparison with explicit adaptations |
| `run_solver.py` | Same-input comparison with the independent MILP |
| `audit_revision.py` | Consistency checks and reproducible diagnostics |
| `make_revision_figures.py`, `make_mechanism_figure.py` | Regenerate four model-control, comparator and mechanism figures with provenance |
| `recorded_results/` | Reference observations and saved models used for exact reproduction comparisons |
| `results/revision/` | Model-control grid, fitted models, constraints and audited summary |
| `results/revision_learned/` | Learned predictor checkpoints, history and outcomes |
| `results/revision_external_*`, `results/revision_solver_*` | External comparator and solver observations/protocols |
| `vendor/certta/` | Unmodified pinned kernels, source hashes, license and dependencies |

## Interpretation and limits

The test set has 1,683 distinct transcripts: 864 CIC-DoH (506 malicious) and 819 TII (361 malicious). Grid rows repeat these transcripts; they are not independent samples. The maximum original interpacket gaps are 255,976 and 255,990 microseconds, respectively, so all original partitions have no idle cuts at 300 ms or above. Long-timeout rows are therefore not independent deployment regimes. The public subsets contain at most 100 packets and do not establish live traffic representativeness.

For noncompressing gap delay, a positive-detection certificate at budget B requires `radius > B`, with `2**60` representing infinity. Initially missed malicious transcripts have radius zero, and CDR at zero equals clean TPR. `fixed_radius` is the authors' controlled no-new-cut ablation, not a reproduction of a published certifier. The direction mask permits only gaps immediately before a selected signed direction; it does not enforce live response causality.

For buffering, use `buffered_radius > B` or `buffered_fixed_radius > B` for the corresponding action set. A feasible schedule satisfies `y[0] = 0`, `y[i] >= t[i]` and nondecreasing arrival times; its cost is `y[-1] - t[-1]`. This budget bounds final-completion inflation, **not** each packet's waiting time, total packet holding time, or queue occupancy. Earlier packets may wait substantially while the final arrival stays unchanged. Thus zero completion cost can still change the transcript, merge or create record boundaries, and evade a previously detected input; buffering CDR at zero need not equal clean TPR. For example, releases `(0,1,4)` can become `(0,2,4)` at zero final-delay cost, removing a cut at timeout 3. Per-witness maximum and summed packet waits are recorded explicitly. This is an offline observation-path model; it does not establish a live endpoint's causal control or preserved transport/application behavior.

Jitter output is a *witness* that remains benign when every gap receives any additional integer delay from zero through J, with its partition preserved. Its nominal radius is not a detector certificate. To keep all realized schedules inside a total completion budget B, additionally require `radius + (n - 1) * J <= B`. These guarantees do not cover arbitrary signed scheduling errors or TCP feedback.

At a 100 ms timeout and 100 ms budget, the original TII three-forest mean CDR is 12.2807%, compared with 91.9668% for the fixed-partition ablation. Across the five grouped assignments, corresponding mean CDRs are 12.28%, 40.36%, 43.28%, 46.34% and 41.30%; the original magnitude is not universal. Fragment-aware training raises the original-split mean to 57.34% but increases test FPR from 0.44% to 1.67%. All reported TPR/FPR/CDR values use the exported integer predictor, whose labels can differ slightly from its unquantized training model.

CertTA comparisons run released sampling/confidence/radius functions with explicit idle-monitor and one-record adapters, not the entire released pretrained-model pipeline. The released sampler selects exactly `ceil(0.15*n)` packet indices uniformly without replacement; 0.15 is not an independent Bernoulli retention probability. The unsorted order returned by upstream `random.sample` is deliberately retained. Thus these sampled sequences define an offline smoothed classifier and are not chronological packet replays. Smoothing changes the predictor and packet-selection distribution, so it is not an interchangeable guarantee for the deterministic monitor. In particular, the TII 250 ms smoothing scale at a 100 ms timeout has 30.79% empirical FPR. The TANTRA-based comparison reimplements the published timing-prediction mechanism with normalization, validation checkpoint selection and noncompressing budget projection; it is not an unchanged released attack. Its recorded proposal-generation time excludes projection and monitor evaluation. Failed attacks are not robustness certificates.

The independent MILP uses the same restricted feature representation but independently constructs leaf/path constraints without FLOWBOUND's benign-duration sweep or edge costs. Its 20-second optimizer limit is soft and excludes construction. The 48-case benchmark has 45 resolved outcomes and three timeouts, with no disagreement on resolved cases. Use runtime comparisons conditioned on initially detected inputs; a zero-cost shortcut for already-benign inputs otherwise dominates the all-case median.

Baseline paired-gap confidence intervals use 10,000 bootstrap draws of groups within each category. CertTA confidence intervals use 2,000 draws of malicious groups without category stratification. Both condition on the fitted models; the latter also conditions on the sampled certificate outcomes. Neither includes model-fitting or dataset-selection uncertainty.

## Empirical context

At a 100 ms timeout and budget on the original split, adding maximum gap yields mean TII CDR 13.20% across three forests, with clean TPR 92.80% and test FPR 0.22%. The added feature broadens the certifiable model class; it is not a general robustness defense. The eight-static-feature ablation retains 100% CIC-DoH CDR at the same budget, supporting the invariant-signature explanation for that cohort. On TII the static-only classifier remains vulnerable to boundary changes: certified counts are 39, 197 and 39 of 361 across seeds. Its large seed variation must remain visible.

For the unchanged 12-feature predictors at 100 ms, buffering changes mean CDR at B=100 ms from 100% to 54.08% on CIC-DoH and from 12.28% to 7.48% on TII. These comparisons hold each predictor fixed and broaden the allowed action set. Their interpretation depends on the holding-time caveat above; a small completion budget is not a small bound on all packet delays. These evaluations do not include live endpoint replay, an independent environment, or combined maximum-gap/buffering experiments.

## Validation, provenance and attribution

Observed test output is retained in `results/revision/unit_check_log.txt`, with individual JSON summaries alongside the other results. The recorded checks cover 1,600 exact cases over 287,839 schedules, 1,000 interval cases over 55,145 duration points, 640 masked/slack cases over 5,207 nominal and 4,404 jitter schedules, and 120 MILP cases over 22,967 schedules, all without discrepancies. The model-control audit checked 77,895 model-control evaluations and replayed 15,886 witnesses. This is implementation evidence within the stated model, not a proof about external deployments.

The maximum-gap checks cover 600 transcript instances over 59,113 exhaustive schedules, 600 interval characterizations over 21,605 gap vectors, and 100 embedded 12-feature regressions. Buffering checks cover 640 instances over 92,572 ordered release schedules, including positive finite optima, zero-completion-cost evasions and anchored-first-packet regressions. All recorded checks report zero discrepancies. The independent scalar-monitor audit covers 65,634 record checks and 36,650 witness replays across the buffering, maximum-gap and feature-ablation studies; these are repeated evaluations, not that many distinct transcripts.

The MIT license applies to original software. Public data and vendored sources retain their upstream attribution and terms; see `THIRD_PARTY_NOTICES.md`, `licenses/`, and `vendor/certta/LICENSE`. `REVISION_CHECKSUMS.json` authenticates all version 3 deliverables, including `.gitignore`; `CHECKSUMS.json` authenticates a compact reference subset of the same package. Use `CITATION.cff` for software metadata.

Recorded protocol and audit source hashes identify the exact files used for those runs. Version 3 documentation-only edits to current runners do not change their computations; `SOURCE_PROVENANCE.json` records before/after hashes and an AST-equivalence check excluding docstrings. The preserved feature-ablation run-source snapshot remains exact. Recorded result provenance hashes and observations are retained, and no experiment rerun is implied by the documentation update. Current file integrity is defined by the checksum manifests.
