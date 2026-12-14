# Dream System

**Can home EEG tell two dreams apart?** Given a sleeper’s earlier diary, Dream System matched two dream reports to the right nights in **47 of 63 comparisons**. When we processed each recording separately, the system matched **28 of 37 eligible pairs**.

[One-page overview](docs/DreamSystem.pdf) · [Explore the study](#explore-the-study) · [Technical note](research/TECHNICAL_NOTE.md) · [Reproduce the results](#reproduce-the-results) · [Citation](CITATION.cff)

![The interactive study compares the original benchmark with readings made one night at a time](preview.png)

## Explore the study

Clone or download the repository and open [docs/index.html](docs/index.html) in a browser. Keep the folder together. The study works offline.

Try assigning two reports to their nights, then reveal the answer. The pair explorer shows every match and miss. You can switch between the two methods, inspect the predictions for each sleeper and see how often reassigning EEG would produce a result as good as the observed one.

## Two ways to read the same nights

The [LODE study](https://doi.org/10.6084/m9.figshare.22147085.v1) provided 87 home recordings from 13 people. Dream System uses up to 118 seconds of EEG near awakening and a personal diary to predict two broad scene coordinates. We withhold both test reports until scoring. The closer of the two possible assignments wins.

| Reading method | Sleepers | Matched pairs |
|---|---:|---:|
| Original benchmark | 13 | 47/63 (74.6%) |
| Original method on the 37 pairs below | 7 | 31/37 (83.8%) |
| Each recording read separately | 7 | 28/37 (75.7%) |

The original method processed each sleeper’s full EEG series together. Could we have made the first prediction before the second night happened? In the [separate readings](research/morning/README.md), each prediction used only its own recording and a shared history of at least three earlier nights. That left 37 pairs. The system retained 28 of the original 31 matches on those pairs.

We then reassigned EEG recordings within each sleeper, stage and session. Free shuffles averaged 48.8% correct (exact *p* = .0023). Order shifts averaged 55.7% (*p* = .0167). Pairs share nights, and the tests hold the chosen method fixed. We developed both methods in this cohort. A blind test with different equipment matched 19 of 42 pairs, consistent with its controls.

## How much of a dream can it describe?

When the diary included later nights, predicted changes across ten broad dimensions agreed in direction with blinded AI ratings in **62% of comparisons**. The figure rose to **67%** for six dimensions selected after seeing the results. Food and eating accounted for much of the agreement.

Naming a detail from a single dream proved harder. In [61 attempts](research/reconstruction/README.md), the experimental EEG reader and the diary alone each made 26 supported choices. The interactive study shows all 61, including the four nights when EEG changed the answer.

## Reproduce the results

Run these commands from the repository root. The numerical checks use NumPy and run on CPU. The code targets Python 3.10 or later and was tested on Python 3.13.

```sh
cd research
python -m pip install -r requirements.txt
python run.py
```

The [research guide](research/README.md) explains the optional checks. To repeat the controls, run the reconstruction tests, compare recording conditions and check the external study totals, continue in the same directory.

```sh
python run.py --sampled --exact --events --experiments
python -m pip install pytest
python -m pytest -q release/tests tests
```

[Additional experiments](research/experiments/README.md) covers recording length, filtering, electrode choice and the results from other studies. The [recording guide](research/RECORDINGS.md) lists the original files and five decoder checkpoints needed to start from EEG waveforms. The repository contains derived numerical inputs, including public study identifiers. See the [data card](research/DATA_CARD.md) for provenance and privacy.

The [research ZIP](docs/DreamSystem.zip) contains the same files as `research/`. Verify it with the [SHA-256 checksum](docs/DreamSystem.zip.sha256). Inside that folder, `release/` preserves the original benchmark and its historical documentation. The [technical note](research/TECHNICAL_NOTE.md) covers the complete study.

## Author and reuse

Hajymyrat (Ata) Geldimuradov · Dream System 0.1.1 · Research preview

See the [software agreement](LICENSE.md) for citation, attribution and reuse conditions. The [decoder terms](research/REVE-LICENSE.md) and original data licences apply separately. [Citation metadata](CITATION.cff) is included.

For replication, collaboration or equipment loans, [contact the author](LICENSE.md#9-contact).
