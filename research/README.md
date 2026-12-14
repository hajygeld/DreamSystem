# Dream System

Hajymyrat (Ata) Geldimuradov · Research preview 0.1.1

[Study overview](DreamSystem.pdf) · [Inspect the 37 pairs](Explore-pairs.html) · [Technical note](TECHNICAL_NOTE.md) · [Data sources](DATA_CARD.md)

A sleeper records two nights of EEG at home and describes each dream the next morning. Given a diary from earlier nights, can we tell which report belongs to which recording?

Dream System matched both reports to the right nights in **47 of 63 pairs**. The original analysis processed all of a sleeper’s recordings together, so later EEG could influence an earlier reading. We went back to the recordings and processed each night separately. With that restriction, the system matched **28 of 37 eligible pairs**. The original method matched 31 of those same 37.

Open [Explore-pairs.html](Explore-pairs.html) in a browser to see all 28 matches and nine misses. Each comparison shows what the model predicted and how a blinded annotator rated the reports. A model can match the pair and still get details wrong. Asked to name one detail from a single dream, the experimental reader and the diary alone each made 26 supported choices in 61 attempts.

The home study had 13 participants. Seven had enough earlier recordings for the separate readings. The pairs shared nights, and we developed the method on this cohort. A blind test with a different recording setup matched 19 of 42 pairs, consistent with its controls.

## Reproduce the study

Run these commands in the folder containing this file. The code targets Python 3.10 and later. We tested it on Python 3.13. Once NumPy is installed, the numerical checks run offline on CPU.

```sh
python -m pip install -r requirements.txt
python run.py
```

The default command checks file hashes, recomputes the benchmark scores and regenerates the separate readings. It checks all 85 combinations of night and diary history with unavailable inputs masked. It then combines the supplied control distributions to calculate the exact probabilities for the 37 pairs.

| To investigate | Command |
|---|---|
| Every permitted EEG reassignment for the 37 pairs | `python run.py --exact` |
| 199 shuffles and 199 order shifts for the separate readings, including the content comparisons | `python run.py --sampled` |
| The 61 detail forecasts, simulated events and the effect of changing the EEG weight | `python run.py --events` |
| Recording duration, filtering, electrode choice and aggregate results from other studies | `python run.py --experiments` |
| A worked example using three other reports, including later nights | `python release/demo.py DL017 1 2` |
| The original benchmark’s 200 shuffles and 200 shifts | `python release/reproduce.py --out controls.json` |
| The test suites, after installing pytest | `python -m pytest -q release/tests tests` |

You can combine the `run.py` options. Allow several minutes for `--exact`. The [recording guide](RECORDINGS.md) lists the additional files needed to start from raw EEG. The five decoder checkpoints are separate from this download.

## Reading the results

- [Technical note](TECHNICAL_NOTE.md) explains how report assignment, broad content differences and individual statements are scored.
- [Separate readings](morning/README.md) shows how much the result varied from sleeper to sleeper and how the exact controls account for shared nights.
- [Reconstruction](reconstruction/README.md) examines why adding EEG changed so few choices.
- [Additional experiments](experiments/README.md) gives the comparison tables and identifies which external results can be checked only from totals.

The `release/` directory preserves the original 0.1.1 benchmark, including the documentation that accompanied it. The technical note above covers the whole bundle and records corrections to that earlier account. The dated protocols describe the planned analyses. The study guides report what ran.

## Citation and reuse

Use [CITATION.cff](CITATION.cff) to cite the version you used. See the [software agreement](LICENSE.md) for citation, credit and redistribution requirements and the [decoder licence](REVE-LICENSE.md) for restrictions on the models. The original data licences apply separately.

For replication, collaboration or equipment loans, contact [Hajymyrat Geldimuradov](LICENSE.md#9-contact). A particularly useful independent test would follow several sleepers over repeated nights at home, with a report collected on waking.
