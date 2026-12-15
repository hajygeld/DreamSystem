# Dream System

Hajymyrat (Ata) Geldimuradov · Version 0.1.1, GitHub maintenance copy

[Study overview](DreamSystem.pdf) · [Inspect the 37 pairs](Explore-pairs.html) · [Model architecture](TECHNICAL_NOTE.md#3-model-architecture) · [Technical note](TECHNICAL_NOTE.md) · [Data sources](DATA_CARD.md)

Dream System is a multimodal machine learning system for personalized dream decoding. The goal is to reconstruct dream content from sleep EEG. Its current reader predicts how a dream differs from the sleeper’s usual reports along two broad dimensions.

Five fine-tuned REVE-large transformers process the EEG. M-CLIP encodes diary entries in the language the sleeper used. The reader compares a new recording with earlier ones, then uses those similarities to weight their reports. This is how the model adapts to a sleeper while keeping all five neural networks fixed.

Dream System matched both reports to the right nights in **47 of 63 pairs**. The original analysis processed all of a sleeper’s recordings together, so later EEG could influence an earlier reading. A second analysis processed each recording separately. Dream System then matched **28 of 37 eligible pairs**. The original method matched 31 of those same 37.

Open [Explore-pairs.html](Explore-pairs.html) in a browser to see all 28 matches and nine misses. Each comparison shows what the model predicted and how a blinded annotator rated the reports. A model can match the pair and still get details wrong. Asked to name one detail from a single dream, the experimental reader and the diary alone each made 26 supported choices in 61 attempts.

The home study had 13 participants. Seven had enough earlier recordings for the separate readings. Some pairs shared nights. The same cohort served for development and evaluation. A blind test with different equipment on SCAN matched 19 of 42 pairs (45.2%), at chance.

This maintenance copy adds a [training overlap check](morning/README.md) and resolves numerical ties consistently in the [single-detail experiment](reconstruction/README.md). The observed results stayed the same. One of 99 shuffled controls changed the single-detail probability from .82 to .83. The [Zenodo record](https://doi.org/10.5281/zenodo.25223908) preserves the original files.

## Follow one prediction

The [architecture and worked example](TECHNICAL_NOTE.md#3-model-architecture) explain how 15 EEG representations, four measures of similarity and nine weighting rules combine into one reading. After installing NumPy, try `python trace_pair.py 8`. It prints the weight of each earlier report, the two predictions and the final score.

Next run `python trace_pair.py 10`. Both pairs include night 7. Its prediction stays the same when the other night changes. One pair matches, the other misses. Add `--method original` to see how processing the full EEG series changes the weights.

## Reproduce the study

Run these commands in the folder containing this file. The code targets Python 3.10 and later. The test suite passed on Python 3.13. Once NumPy is installed, the numerical checks run offline on CPU.

```sh
python -m pip install -r requirements.txt
python run.py
```

The default command starts from stored neural features and report coordinates. It checks file hashes, recomputes the benchmark scores and regenerates the separate readings. It checks all 85 combinations of night and diary history with unavailable inputs masked. It then combines the supplied control distributions to calculate the exact probabilities for the 37 pairs.

| To investigate | Command |
|---|---|
| Every permitted EEG reassignment for the 37 pairs | `python run.py --exact` |
| 199 shuffles and 199 order shifts for the separate readings, including the content comparisons | `python run.py --sampled` |
| The 61 detail forecasts, simulated events and the effect of changing the EEG weight | `python run.py --events` |
| Recording duration, filtering, electrode choice and aggregate results from other studies | `python run.py --experiments` |
| A worked example using three other reports, including later nights | `python release/demo.py DL017 1 2` |
| The original benchmark’s 200 shuffles and 200 shifts | `python release/reproduce.py --out controls.json` |
| The test suites, after installing pytest | `python -m pytest -q release/tests tests` |

You can combine the `run.py` options. Allow several minutes for `--exact`. The [recording guide](RECORDINGS.md) lists the additional files needed to start from raw EEG. The five decoder checkpoints are in `DreamSystem-decoders-0.1.1.zip` on [Zenodo](https://doi.org/10.5281/zenodo.25223908).

## Reading the results

- [Technical note](TECHNICAL_NOTE.md) explains how report assignment, broad content differences and individual statements are scored.
- [Separate readings](morning/README.md) shows how much the result varied from sleeper to sleeper and how the exact controls account for shared nights.
- [Reconstruction](reconstruction/README.md) examines why adding EEG changed so few choices.
- [Additional experiments](experiments/README.md) gives the comparison tables and identifies which external results can be checked only from totals.

The `release/` directory preserves the original 0.1.1 benchmark, including the documentation that accompanied it. The technical note above covers the whole bundle and records corrections to that earlier account. The dated protocols describe the planned analyses. The study guides report what ran.

## Citation and reuse

Geldimuradov, H. (2026). *Dream System: reading broad differences between dreams from home EEG* (Version 0.1.1) [Software]. Zenodo. [10.5281/zenodo.25223908](https://doi.org/10.5281/zenodo.25223908)

Hajymyrat (Ata) Geldimuradov offers the Dream System code and accompanying documentation under the [MIT License](LICENSE.md). This includes his code and documentation in the archived 0.1.1 release. You can use them under MIT even where the original files show the earlier agreement. Keep the copyright and permission notices with copies or substantial portions of the software.

If Dream System contributes to your research, please [cite the version you used](CITATION.cff). Citation is optional.

The [REVE Responsible Use License](REVE-LICENSE.md) applies separately to the decoder weights and model configuration. The [source datasets](DATA_CARD.md) retain their own licenses, including CC BY 4.0 attribution requirements.

For replication, collaboration or equipment loans, contact [Hajymyrat Geldimuradov](mailto:hajygeld@gmail.com). A particularly useful independent test would follow several sleepers over repeated nights at home, with a report collected on waking.
