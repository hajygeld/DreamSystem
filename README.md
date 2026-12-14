# Dream System

**Can home EEG tell two dreams apart?** Using each sleeper’s earlier diary, Dream System matched both dream reports to the right nights in **47 of 63 comparisons**. When each recording was processed separately, it matched **28 of 37** eligible pairs.

[Study overview](docs/DreamSystem.pdf) · [Interactive study](#explore-the-study) · [Methods](research/release/TECHNICAL_NOTE.md) · [Reproduce the results](#reproduce-the-results) · [Citation](CITATION.cff)

![Dream System’s interactive home EEG study, with the original and separate-reading results](preview.png)

## Explore the study

Download or clone this repository and open [docs/index.html](docs/index.html) in a browser. Keep the files in that folder together. The interactive study works offline.

- **Try matching a pair.** Compare the EEG predictions with two sets of blinded ratings, choose a report, then reveal the actual pairing.
- **Inspect the predictions.** Select a sleeper, a pair and a reading method. Switch between correct and missed assignments.
- **Check the evidence.** Explore the exact distribution of scores when the EEG recordings are reassigned within each sleeper, stage and session.
- **Examine single nights.** Compare all 61 attempts to name one detail using the diary alone or the diary with EEG.

## What the results mean

The study uses 87 home recordings from 13 participants in [LODE, The Language of Dreams](https://doi.org/10.6084/m9.figshare.22147085.v1). Dream System uses up to 118 seconds of EEG near awakening and earlier diary entries to predict two broad scene coordinates. The two test reports are withheld until scoring, when the system compares the two possible assignments.

| Reading method | Sleepers | Matched pairs |
|---|---:|---:|
| Original benchmark | 13 | 47/63 (74.6%) |
| Original benchmark on the subset below | 7 | 31/37 (83.8%) |
| Each recording read separately | 7 | 28/37 (75.7%) |

The original method processes EEG across the sleeper’s full series. The [separate replay](research/morning/README.md) uses the same earlier history for both nights. Each reading has access to its own recording and at least three earlier nights. It cannot access the other test recording. Free shuffles averaged 48.8% correct (exact *p* = .0023) and order shifts averaged 55.7% (*p* = .0167).

Both results come from the same development cohort. Pairs share nights, and the exact tests hold the selected method fixed. A blind test with a different recording setup matched 19 of 42 pairs, consistent with its controls.

**Can it describe a single dream?** The [exploratory detail test](research/reconstruction/README.md) asked the system to choose one of five details. Blinded report ratings supported 26 of 61 choices with EEG and 26 with the diary alone. Accurate descriptions of a single dream remain an open research goal.

## Reproduce the results

Run these commands from the repository root with Python 3.10 or newer. The numerical replay requires NumPy and runs on CPU.

```sh
cd research
python -m pip install -r requirements.txt
python run.py
```

To regenerate the exact control distributions, run the reconstruction checks and execute the test suites from the same directory.

```sh
python run.py --exact --events
python -m pip install pytest
python -m pytest -q release/tests tests
```

The [research guide](research/README.md) explains each test. The [downloadable bundle](docs/DreamSystem.zip) contains the same files as the `research/` directory. Its [SHA-256 checksum](docs/DreamSystem.zip.sha256) is included.

The [raw recording pipeline](research/release/PIPELINE.md) separately requires the original recordings and five decoder checkpoints. Neither the waveforms nor the report text are included. Derived numerical records retain public dataset identifiers. See the [data card](research/release/data/DATA_CARD.md) for sources, attribution and privacy.

## Author and reuse

Hajymyrat (Ata) Geldimuradov · Dream System 0.1.1 · Research preview

See the [software agreement](LICENSE.md) for citation, attribution and other reuse conditions. The [decoder terms](research/REVE-LICENSE.md) and original data licences apply separately. Citation metadata is available in [CITATION.cff](CITATION.cff).

For replication, collaboration or equipment loan inquiries, contact the author listed in [the agreement](LICENSE.md#9-contact).
