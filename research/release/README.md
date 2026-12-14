# Toward dream reconstruction: a home EEG headband and a dream diary predict what individual dreams were about

**Dream System, research preview 0.1.1 — 16 November 2026**

Given two nights of one sleeper, Dream System tells which dream report belongs to which night **75% of the time**, and predicts how the two dreams differed in broad content - chiefly whether they involved food and eating, and outdoor settings - in agreement with blinded annotations of the reports **62–67% of the time**. It uses two minutes of EEG before each awakening, recorded at home with a headband, and the sleeper's own other dream reports. Neither night's report is available to it.

To our knowledge, dream reports have not been matched to the nights they came from using EEG recorded at home before. Everything in this folder can be rerun with one command, and the raw-recording stage rebuilds the inputs from the public EEG files exactly.

![Observed scores against reassignment controls](figures/results.svg)

## Results

All figures are for 13 people and 87 nights recorded at home with a five-electrode headband (LODE dataset), one morning awakening per night.

| What is predicted | Result | Chance (controls) | Status |
|---|---|---|---|
| Which of two nights a dream report belongs to, using only reports from earlier nights | 47 of 63 pairs, **75%** | 50–57% | Reviewed (p ≈ .0003 and .004; .010 and .015 allowing for the choice among 24 ensembles) |
| How two dreams differed in content: does the predicted overall difference point the same way as the blinded annotations of the two reports? All ten dimensions; all other reports used for calibration | 85.5 of 138 pairs, **62%** | 49–52% | Reviewed twice; exploratory (p ≈ .016 and .05 uncorrected; not significant after correction) |
| The same on six visible-content dimensions ("what was seen") | 91.5 of 136 pairs, **67%**; 60% counting people equally | 49–52% | Reviewed twice; exploratory. The six dimensions were chosen after seeing results: allowing for that choice p ≈ .03 and .09 |
| One night on its own: the direction in which the dream departs from the sleeper's usual, earlier reports only | 40 of 61 nights, 66%; 67% counting people equally | 48–49% | Reviewed; exploratory (p ≈ .005, about .02–.08 after correction) |
| More of the sleeper's own nights → better matching (same 92 pairs, five people) | 56% → 63% → 66% with 2 / 4 / 6 known reports | — | Recomputed here; a reviewed analysis gave 56% → 65% → 69% |

Two results from the wider project are quoted here but are not reproduced by this package, because their inputs are not redistributed:

- The same frozen procedure on a second dataset (one person, 72 nights, 58-site cap): 747 of 1,246 pairs, **60%** (p ≈ .02–.04). Independently reviewed.
- Across people, with no diary at all, how rich a dream was can be read from the EEG: 0.61 on four labs never used for training (p = .0006).

It is not report length (49% when length is the target), not time of night, and not drift across nights (time-only and trend-preserving controls sit at 49–53%).

## An example

The pair below was not picked for its outcome: it is the first pair listed for the first participant with at least five nights (`python demo.py DL017 1 2`).

- **Night 1 (report, paraphrased):** talking with their mother, then their father, about which road to take, including a detour over a bridge to reach a concert; part of it in a car, part in a café where the mother reads a newspaper.
- **Night 2:** walking down from a snowy mountain pass through narrow lanes below a castle, past rows of dark stone statues, one with golden horns.

From the EEG of the two nights and this person's three other reports, the system said night 1 had **less outdoors / nature** (right), **less travel** (wrong), less eventfulness (right) and less conversation (wrong) than night 2; on the other six dimensions the annotations of the two reports showed no rated difference. The overall direction of the predicted content profile was right, and so was the part about what was seen. That is what the 62–67% counts: the direction of the whole profile, not each statement.

## What it does not do yet

- **It compares dreams; it does not yet describe a single dream.** Single-night descriptions have not been shown to be more accurate than the sleeper's diary alone: statement by statement, the diary alone is right 75% of the time and the diary with the EEG part added 65% (strictly held-out test, release 0.1.1). `reproduce.py` prints this test with the positive results.
- **The content prediction is narrow.** It is the matching result carried through into annotated content, not separate evidence, and it has two degrees of freedom. In practice it rests on food and eating versus other content (the leading statement in 71% of pairs) and on outdoor settings (29%); without the food dimension it is 54–55% and not above chance. Other people, conversation and emotion are not predicted.
- It needs the sleeper's own reports. Applying one person's mapping to another person does not work.
- Single statements agree with the annotations 55% of the time; specific people, objects and actions are not recovered.
- The strongest comparative result uses the person's reports from later nights as well as earlier ones; with earlier reports only it is 61–63% on 61–62 pairs and not established.
- Thirteen people, four of whom hold 79 of the 136 pairs (73% right; the other nine 59%), and the system was developed on these same recordings. There is no confirmation on new data yet; the one outside dataset tried (frontal electrodes only, 1–25 Hz) showed nothing, and giving the headband recordings those same properties removes the effect here too.

## Run it

Requires Python 3.10 or later and NumPy.

```
pip install -r requirements.txt
python reproduce.py              # every number above, checked against the recorded values, plus controls (about 10 minutes)
python reproduce.py --controls 0 # the observed scores only (a few seconds)
python demo.py DL017 1 2         # what the system says about two nights of one person
python make_figure.py            # redraw figures/results.svg from the reproduction
pip install pytest && python -m pytest -q   # the tests
```

`reproduce.py` exits with status 0 only if every observed score equals the recorded one.

### Reading new recordings

The raw-recording stage takes headband EDF files and a dream diary to a reading of the nights without a report, and rebuilds the shipped inputs exactly from the public LODE files. It needs PyTorch, a GPU and the decoder checkpoints (7.5 GB, distributed separately under the REVE licence). See `PIPELINE.md`.

```
pip install -r requirements-pipeline.txt
python check_lode.py --lode <LODE folder> --weights <decoder folder>   # rebuild and check the shipped inputs
python run_pipeline.py nights.csv --weights <decoder folder>           # read your own nights
```

## What is in this folder

| Path | Content |
|---|---|
| `dreamsystem/core.py` | The frozen reader: similarity kernels between a person's recordings, nine calibration rules, the all-view ensemble. Sees no report. |
| `dreamsystem/evaluate.py` | The endpoints and the reassignment controls |
| `dreamsystem/data.py` | Loader for the shipped inputs |
| `data/headband_v1.npz`, `data/DATA_CARD.md` | Numeric inputs for the 87 recordings: EEG feature bank, metadata, report targets as numbers, blinded annotations. No EEG waveform, no report text. |
| `reproduce.py`, `expected.json` | One-command reproduction and the recorded values |
| `demo.py` | The system's statement for any same-stage pair of nights |
| `make_figure.py`, `figures/results.svg` | The chart above, drawn from `reproduced.json` |
| `reproduced.json` | Output of the last full run: observed scores and 200 + 200 controls |
| `tests/` | Tests of the inputs, the scores, the calibration rule and the controls |
| `TECHNICAL_NOTE.md` | Method, controls, reviews, every number including the negative results, and where each comes from |
| `LICENSE.md`, `CITATION.cff` | Terms of use (source available, citation required) and how to cite |
| `dreamsystem/reading.py` | Reading a new person's nights with the frozen reader (NumPy only) |
| `dreamsystem/pipeline/`, `PIPELINE.md`, `requirements-pipeline.txt` | The raw-recording stage: EDF and reports to the reader's inputs |
| `run_pipeline.py`, `check_lode.py` | Read your own nights; rebuild and check the shipped inputs from the public LODE files |
| `data/pipeline_assets.npz`, `data/reve_config.json`, `data/decoders.json`, `REVE-LICENSE.md` | Fixed filters, text bridge and content map; encoder configuration; SHA-256 of the released decoders; the licence of the decoders' base model |

## Data and attribution

Derived from **LODE: The Language of Dreams**, by Valentina Elce, Damiana Bergamo, Giulia Avvenuti, Michele Bellesi and Giulio Bernardi, distributed through the DREAM database (https://doi.org/10.6084/m9.figshare.22147085.v1), licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Dream System computed EEG features, report representations and annotations from the source material; this package contains those derived numbers only, and the EEG and reports must be obtained from the source. The source authors did not produce or endorse this analysis. The content maps also use reports from three further DREAM datasets (Zhang & Wamsley 2019; Lacaux et al.; Kumral et al. 2023), attributed in `data/DATA_CARD.md`.

Annotations of the reports were made by blinded AI raters (ten content dimensions scored 0–3 under shuffled codes, with no access to EEG, identities or nights). The rubric is in `TECHNICAL_NOTE.md` and can be rerun on the same reports.

## Terms of use and citation

Dream System is **source available under custom terms** (`LICENSE.md`); it is not an OSI-approved open-source licence. Use, modification and redistribution are free, including commercial use, on conditions: keep the copyright notice and the terms, mark modified versions, credit Dream System in products and services, apply it to a person's recordings only with their informed consent, and **cite it in any publication or presentation reporting results materially obtained with it**, using `CITATION.cff` of the version used. The decoder weights also fall under the REVE Responsible Use License (`REVE-LICENSE.md`), and the derived data under the CC BY 4.0 terms of the source datasets (`data/DATA_CARD.md`).

**Cite as:** Geldimuradov, H. (2026). *Dream System: reading broad differences between dreams from home EEG* (version 0.1.1). https://doi.org/[DOI ASSIGNED ON DEPOSIT]

## What would move this forward

- Sleepers with many nights each. Matching improves with more of a person's own nights, and no public headband dataset goes beyond 16.
- Full-band recordings with forehead and back-of-head electrodes, and more than two minutes before each awakening.
- A test on recordings the system has never seen: the reader in this folder is frozen and can be scored once on new nights.
