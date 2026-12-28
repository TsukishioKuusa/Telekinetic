# Two-key benchmark on public Muse 2 data

Offline test of the pipeline **Universal Brain proposes (Key 1: eyes closed) -> jaw clench confirms (Key 2)** against the current Key 1 decoders: EEGNet trained end to end (the pipeline's decoder) and a threshold on raw alpha power. Nothing here can reach the arm.

- Report: [paper/main.pdf](../paper/main.pdf) (IROS format, source [paper/main.tex](../paper/main.tex))
- All numbers: [results/summary.md](results/summary.md), raw in [results/results.json](results/results.json)
- What to record from volunteers next: [VOLUNTEER_RECORDING_GUIDE.md](../VOLUNTEER_RECORDING_GUIDE.md)

## Run it

From the repo root, with the Python of `UBM/.venv` (Python 3.13, `universal-brain` installed):

```powershell
$py = "UBM\.venv\Scripts\python.exe"
& $py benchmark\twokey_benchmark.py fetch              # downloads about 490 MB into datasets/
& $py benchmark\twokey_benchmark.py embed --workers 3  # frozen encoder over all recordings, CPU, roughly 20 min
& $py benchmark\twokey_benchmark.py eegnet --workers 6 --threads 1  # trains EEGNet for every design, CPU, roughly 2.5 h; cached per training set
& $py benchmark\twokey_benchmark.py run                # writes benchmark/results/results.json
& $py benchmark\make_report.py                         # tables, figures and numbers for the paper
& $py -m pytest benchmark\tests -q                     # 14 tests, synthetic data
```

Compile the paper with any LaTeX that has `ieeeconf.cls` next to `main.tex` (it is in `paper/`):

```powershell
cd paper
tectonic main.tex        # or: pdflatex main.tex (twice)
```

## Data

| | Dataset A | Dataset B |
|---|---|---|
| Name | HEROIC (Sugden et al., BMC Bioinformatics 2024) | Lee et al., Scientific Data 2026 |
| Source | Zenodo 11493897, CC BY 4.0 | Figshare 30162868, CC BY 4.0 |
| Used | 13 people, 61 sessions | Muse 2 part: 27 people, 102 recordings |
| Content | 1 min eyes closed, 1 min eyes open, visual oddball task | Blinks, jaw clenches with eyes closed, head turns with eyes open and closed |

The HEROIC archive lists 14 people, but the four sessions under `sub005` are exact copies of `sub012`'s remote sessions. `sub005` is left out; the loader fails on any other duplicate.

## Files

| File | Purpose |
|---|---|
| `twokey_benchmark.py` | Loaders, features, the four train/test designs, scoring |
| `make_report.py` | Statistics, LaTeX tables, figures, `paper/generated/numbers.tex` |
| `tests/test_twokey_benchmark.py` | Window bookkeeping, two-key rule, thresholds, train/test separation |
| `results/` | `results.json` and `summary.md` of the reported run |

The benchmark imports the live `ClenchDetector` (from `muse-mycobot-bci`), and the Universal Brain helpers and `EEGNetDecoder` (from `UBM/telekinetic`), so it tests the code that runs. EEGNet sees 1 s windows after the pipeline's causal 1-40 Hz filter; for a longer decision window its score is the mean over the 1 s windows inside. The alpha score is rewritten for whole arrays; a test checks that it equals the live `relative_alpha_power`.

## Known limits

See section VI-B of the paper. The main ones: no motion-sensor data in either dataset, so the motion veto is untested; the eyes stay closed through all twenty clenches of the public clench task, so Key 1 re-arms on every positive window instead of once per eye closure; no talking, chewing or yawning.
