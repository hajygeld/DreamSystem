# Dream System · Toward dream reconstruction

**Home EEG distinguished dreams even when each night was read separately.**

Hajymyrat (Ata) Geldimuradov · Research bundle for Dream System 0.1.1

[One-page overview](DreamSystem.pdf) · [Explore all 37 pairs offline](Explore-pairs.html) · [Separate readings](morning/README.md) · [Reconstruction tests](reconstruction/README.md) · [Original benchmark](release/README.md)

Given two nights from the same sleeper and two dream reports, can EEG tell which report belongs to which night? Dream System predicts two broad scene coordinates for each recording using a personal diary. The scoring step compares the two possible report assignments. Neither test report enters the predictions.

| Home headband study | Pairs correct | What the reader could use |
|---|---:|---|
| Original benchmark, 13 sleepers | **47/63 (75%)** | Earlier reports, with EEG processing across the full series |
| Original method on the 37 pairs eligible for separate readings | 31/37 (84%) | Same method, restricted for comparison |
| Each night read separately, 7 sleepers | **28/37 (76%)** | One query recording and a shared history of at least three earlier nights |

All 28 successes were among the original 31. The new experiment tests whether the earlier reading can stand without the later EEG. It strengthens that practical claim. The percentages come from overlapping pairs in the same development cohort. Only 37 pairs met the stricter history requirement.

When EEG was reassigned within each sleeper, sleep stage and session, free shuffles averaged 48.8% correct and circular shifts averaged 55.7%. Exact one-sided p values were .0023 and .0167 for the separate readings. The tests condition on the chosen method. They do not account for the full history of model selection.

## Try it locally

Open [Explore-pairs.html](Explore-pairs.html) in a browser to inspect all 28 matches and nine misses. Expand any pair to compare the predicted changes with the blinded report ratings. No installation is required to use the viewer.

To recompute the results and check the viewer, use Python 3.10 or newer and NumPy. The distribution was exercised on Python 3.13. Run these commands from the folder containing this file.

```sh
python -m pip install -r requirements.txt
python run.py
```

The default command verifies the file manifest, recomputes the original observed scores, replays 85 separate readings, masks unavailable inputs and recalculates exact control probabilities from the supplied participant histograms. The code reads numerical inputs only. No GPU, model weights, raw recordings or network connection are needed after installing NumPy.

| Command | Additional check |
|---|---|
| `python run.py --exact` | Regenerate every permitted assignment in the seven-person test. Allow several minutes on CPU. |
| `python run.py --sampled` | Rerun 199 free shuffles and 199 shifts for the morning study, including its secondary endpoints. |
| `python run.py --events` | Reproduce the artificial event tests, the 61 home detail forecasts and the hindsight diagnostic. |
| `python release/demo.py DL017 1 2` | See the original worked comparison. This example uses all three other reports, including later nights. |
| `python release/reproduce.py --out controls.json` | Run the original 200 shuffles and 200 shifts separately, preserving the archived reference file. |
| `python -m pytest -q release/tests tests` | Run both test suites after installing pytest. |

Flags can be combined. The first three commands check the original results as well. Use `--out` with the archived scripts to keep results outside the checksummed files. For the raw EDF rebuild, see the [morning guide](morning/README.md). The five large checkpoints are a separate download.

## What was in the dreams?

In an exploratory test of differences between reports, the overall predicted change agreed in direction with the blinded AI ratings for 62% of pairs across ten dimensions and 67% across six visible dimensions. This test used all other reports. The six were selected after inspecting results. Food and eating accounted for much of the signal. These scores describe the overall direction of the profile. They do not measure the accuracy of individual statements.

The single-night problem remains open. In the separate replay, 26 of 48 individual readings pointed in the correct direction relative to the earlier diary. The reassignment controls could readily produce that result. The experimental detail reader made 26 supported guesses in 61 home attempts, tying the personal diary. A separate blind test on a different recording setup did not confirm the original pairing result. This is retrospective development evidence.

## What is included

- [Original software and documentation](release/README.md) preserved as a versioned snapshot. The two-minute window is up to 118 seconds before the arousal guard. The release ships derived features and report representations. Its raw checker verifies the EEG bank and endpoint counts. It does not rebuild report annotations.
- [Morning replay](morning/README.md) with the independent feature bank, exact controls, protocol, runnable analysis and a [one-page companion](morning/morning-replay.pdf).
- [Reconstruction investigation](reconstruction/README.md) with the home-only numerical inputs, planted cues, timing controls, and a summary of six-study results. The wider six-study data, historical selection analyses and separate research audits are outside this distribution.
- [Source credits](release/data/DATA_CARD.md), [software terms](LICENSE.md), [decoder terms](REVE-LICENSE.md) and [citation](CITATION.cff).

The additional programs in this bundle adapt the research scripts for distribution. The core under `release/` retains its own documentation and release history. This guide describes what can be reproduced from the complete bundle. The automated checks use the archived inputs. Their output is a computational audit, not peer review.

## Credit and collaboration

Dream System is source available under the Dream System Software Use Agreement. Keep the copyright and licence notices. Cite the version used in publications and public presentations reporting results materially obtained with it. Credit Dream System in products and services as described in section 4. The original terms of third-party materials continue to apply. Use other people's recordings only with informed consent and follow the decoder restrictions.

The most useful next test is an independent series of repeated home recordings with immediate dream reports. For collaboration, equipment loans or replication inquiries, contact the author listed in [LICENSE.md](LICENSE.md).
