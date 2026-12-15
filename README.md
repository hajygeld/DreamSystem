# Dream System

**Dream System is a multimodal machine learning system for personalized dream decoding.** It combines five fine-tuned EEG transformers with M-CLIP, a multilingual text encoder that reads the sleeper’s earlier diary entries. The goal is to reconstruct dream content from brain activity recorded during sleep.

**Can home EEG tell two dreams apart?** In a study of 13 sleepers, Dream System matched two dream reports to the right nights in **47 of 63 comparisons**. When the system processed each recording separately, it matched **28 of 37 eligible pairs**.

[One-page overview](docs/DreamSystem.pdf) · [Model architecture](#model-architecture) · [Explore the study](#explore-the-study) · [Technical note](research/TECHNICAL_NOTE.md) · [Reproduce the results](#reproduce-the-results) · [Citation](CITATION.cff) · [Zenodo](https://doi.org/10.5281/zenodo.25223908)

![The interactive study compares the original benchmark with readings made one night at a time](preview.png)

## Model architecture

A new night poses two questions. Which earlier recordings does its EEG resemble? What did the sleeper report on those mornings? Dream System keeps the two questions separate until it makes a prediction.

```mermaid
flowchart TD
    A["New and earlier sleep EEG"] --> B["Five fine-tuned REVE-large decoders"]
    B --> C["15 representations of each recording"]
    C --> D["4 similarity measures × 9 weighting rules"]
    D --> W["Signed weights for earlier nights"]
    E["Earlier dream reports"] --> F["M-CLIP multilingual text encoder"]
    F --> G["Two scene coordinates per report"]
    W --> H["Predicted change from the sleeper’s diary mean"]
    G --> H
```

**EEG.** The five decoders read overlapping two-second windows of EEG. Each uses a fine-tuned version of REVE-large with an added neural projection head. Fine-tuning updated the top eight transformer layers and the query token used for attention pooling.

**Diary.** M-CLIP encodes each report in its original language. A fixed transformation maps the text into a visual representation. Two coordinates summarize where the report falls in that space.

**Personal calibration.** The reader combines 15 EEG representations, four similarity measures and nine weighting rules, including ridge regression and nearest neighbors. It averages these **540 combinations** to decide how much each earlier report contributes. The five neural networks stay fixed as the diary grows.

The [technical note](research/TECHNICAL_NOTE.md#3-model-architecture) follows a real prediction through the [EEG decoders](research/release/dreamsystem/pipeline/_decoder.py), [report encoder](research/release/dreamsystem/pipeline/text.py) and [personalized reader](research/release/dreamsystem/core.py).

## Explore the study

Clone or download the repository and open [docs/index.html](docs/index.html) in a browser. Keep the folder together. The study works offline.

Try assigning two reports to their nights, then reveal the answer. In the pair explorer, open **How did the diary shape each prediction?** to see the actual weights and the calculation behind any match or miss. Compare pairs 8 and 10 with separate readings. Both use the same prediction for night 7, yet only one pair matches.

## Two ways to read the same nights

The [LODE study](https://doi.org/10.6084/m9.figshare.22147085.v1) provided 87 home recordings from 13 people. Dream System uses up to 118 seconds of EEG near awakening and a personal diary to predict two broad scene coordinates. The personal reader withholds both test reports until scoring. The closer of the two possible assignments wins.

| Reading method | Sleepers | Matched pairs |
|---|---:|---:|
| Original benchmark | 13 | 47/63 (74.6%) |
| Original method on the 37 pairs below | 7 | 31/37 (83.8%) |
| Each recording read separately | 7 | 28/37 (75.7%) |

The original method processed each sleeper’s full EEG series together. Could Dream System make the first prediction before the second night? In the [separate readings](research/morning/README.md), each prediction used only its own recording and a shared history of at least three earlier nights. That left 37 pairs. The system retained 28 of the original 31 matches on those pairs.

For the 37 pairs read separately, free shuffles of EEG within each sleeper, stage and session averaged 48.8% correct (exact *p* = .0023). Order shifts averaged 55.7% (*p* = .0167). Pairs share nights. These probabilities hold the method fixed and exclude the search over 121 ensembles in this development cohort. The [technical note](research/TECHNICAL_NOTE.md) details the selection checks for the original benchmark.

**Did it work outside the home study?** A blind test on SCAN with different equipment matched 19 of 42 pairs (45.2%), a chance-level result. In a separate LODE comparison, restricting the input to frontal channels and 1–25 Hz reduced the score from 40/54 to 25.5/54. The [recording comparisons](research/experiments/README.md) show how the results vary with the input.

**Did the decoders encounter these sleepers during training?** A report adapter had access to recordings from seven of the 13 sleepers. Dream System switched it off for the home study. Among the other six sleepers, the original reader matched 14/20 pairs. Three of them qualified for separate readings, with 9/10 matches. This [retrospective check](research/morning/README.md) uses people who also contributed to method development.

## How much of a dream can it describe?

A linear map fitted on other people’s reports translates the two scene coordinates into predicted changes across ten broad dimensions, including setting, travel and food. When the diary included later nights, those changes agreed in direction with blinded AI ratings in **62% of comparisons**. The figure rose to **67%** for six dimensions selected after seeing the results. Food and eating accounted for much of the agreement.

With separate readings and earlier reports only, the corresponding scores were 20/37 and 25/37. Neither passed both controls. The [assignment test](research/tests/test_bundle.py) reproduced every report match after removing the ratings and the mapping to them.

Across 522 yes/no statements about six features of 87 dreams, using all other diary entries, the diary alone scored 74.7% and the diary with EEG scored 64.6%. EEG corrected 21 answers and introduced 74 errors.

A separate experimental reader searched for recurring patterns in six- and twelve-second EEG intervals. Its task was to name one detail from a single dream. In [61 attempts](research/reconstruction/README.md), the experimental EEG reader and the diary alone each made 26 supported choices. Always choosing outdoors scored 27/61. The interactive study shows all 61, including the four nights when EEG changed the answer.

## Reproduce the results

Run these commands from the repository root. The numerical checks use NumPy and run on CPU. The code targets Python 3.10 or later and was tested on Python 3.13.

```sh
cd research
python -m pip install -r requirements.txt
python run.py
```

Run `python trace_pair.py 8` to inspect the worked example. These commands start from stored neural features. The [research guide](research/README.md) explains the optional checks. To repeat the controls, run the reconstruction tests, compare recording conditions and check the external study totals, continue in the same directory.

```sh
python run.py --sampled --exact --events --experiments
python -m pip install pytest
python -m pytest -q release/tests tests
```

The [additional experiments](research/experiments/README.md) cover recording length, filtering, electrode choice and the results from other studies. The [recording guide](research/RECORDINGS.md) lists the original files and five decoder checkpoints needed to start from EEG waveforms. Download `DreamSystem-decoders-0.1.1.zip` (7.9 GB) from [Zenodo](https://doi.org/10.5281/zenodo.25223908) to work with raw EEG. The repository contains derived numerical inputs, including public study identifiers. See the [data card](research/DATA_CARD.md) for provenance and privacy.

The [research ZIP](docs/DreamSystem.zip) contains the current `research/` directory. Verify the [SHA-256 checksum](docs/DreamSystem.zip.sha256) before extracting it. The [Zenodo deposit](https://doi.org/10.5281/zenodo.25223908) preserves the original 0.1.1 release. This maintenance copy adds the training overlap check and stabilizes numerical ties in the single-detail test. Its shuffle probability changed from .82 to .83. All observed scores stayed the same.

## Author and reuse

Hajymyrat (Ata) Geldimuradov · Dream System 0.1.1, GitHub maintenance copy

Hajymyrat (Ata) Geldimuradov offers the Dream System code and accompanying documentation under the [MIT License](LICENSE.md). This includes his code and documentation in the archived 0.1.1 release. You can use them under MIT even where the original files show the earlier agreement. Keep the copyright and permission notices with copies or substantial portions of the software.

If Dream System contributes to your research, please [cite the version you used](CITATION.cff). Citation is optional.

The [REVE Responsible Use License](research/REVE-LICENSE.md) applies separately to the decoder weights and model configuration. The [source datasets](research/DATA_CARD.md) retain their own licenses, including CC BY 4.0 attribution requirements.

For replication, collaboration or equipment loans, [contact the author](mailto:hajygeld@gmail.com).
