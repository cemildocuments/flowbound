# CertTA certification core

This directory preserves selected files from the MIT-licensed CertTA artifact at
commit `db2e11be64fba04e4dad24a1eda8256d999f6ee5`:
<https://github.com/InspiringGroup-NeoLab/CertTA>.

- `certification/smoothing.py` supplies the released randomized sampler.
- `certification/radius.py` supplies its confidence bound and robustness-region calculations.
- `evaluation/utilities.py` supplies the imports used by the sampler.
- `LICENSE` preserves the upstream MIT license and copyright notice.
- `UPSTREAM.json` records the source commit and SHA-256 checksums.
- `SOURCE_VERIFICATION.json` also verifies each Git blob identifier against the pinned repository tree.
- `requirements.txt` records the extra packages used by this benchmark.

From the FlowBound package root, install the base requirements and these additional
requirements, then execute:

```sh
python -m pip install -r requirements.txt -r vendor/certta/requirements.txt
python run_external.py --workers 4
```

The runner evaluates two explicit base-classifier adapters on saved public test
arrays: an idle-timeout exporter followed by the OR of record alarms, and a
single-record classifier. It uses the saved seed-17 model arrays at 100 ms and
5 s, 1,000 Monte Carlo draws, a per-input failure probability of 0.001, packet
selection of exactly `ceil(0.15*n)` indices uniformly without replacement, and
timing-noise means of 10, 40, 100, and 250 ms.
Packet-length noise is disabled. The delay-only slice of the released robustness
region is recorded in microseconds.

The unsorted order returned by the released `random.sample` call is retained;
these sequences define an offline smoothed classifier rather than a chronological
packet replay. The released non-PCAP sampler's direction normalization and
`sqrt(2/pi)` scaling are retained. The radius is the unmodified returned value,
converted from milliseconds to microseconds. The output identifies the base
model hashes, random seeds, raw positive counts, confidence bounds, certificate
radii, and runtimes. Sampling and array conversion are shared by the two adapters
and both timeout-specific models. Reported inference timing covers both adapters.

The output files use the prefix `results/revision_external`. A repeat run can be
saved separately with `--output-prefix revision_external_repeat`. Certificate
counts and radii use deterministic seeds; runtime depends on the host.

Only the released certification kernels and their imports are vendored. This
benchmark does not include or evaluate the full upstream pretrained-model
pipeline. Its two adapters use the package's integer-tree predictors.
