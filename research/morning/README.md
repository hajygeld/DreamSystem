# Reading each morning separately

[One-page report](morning-replay.pdf) · [All 37 comparisons](../Explore-pairs.html) · [Case sheet](data/cases.csv) · [Exact distributions](data/exact.json) · [Study plan](DREAM-SYSTEM-75-PROTOCOL.md)

Could Dream System make a prediction on the first morning, before the second night’s EEG was available? The original comparison used only earlier diary entries, but EEG from later nights helped set the scale of the signal. In the follow-up analysis, Dream System processed all 87 recordings one at a time.

Run `python trace_pair.py 8` and `python trace_pair.py 10` from the bundle root to compare two readings of night 7 with the same three earlier entries. The [worked example](../TECHNICAL_NOTE.md#3-model-architecture) explains the weights and the signs of both scores.

## What each prediction could use

Both predictions in a pair used the same diary and EEG history, ending just before the earlier night. For each prediction, the reader also received the night’s own recording, its position in the series and its supplied sleep stage. A night can appear in several pairs with different amounts of history.

Each recording supplied its own amplitude scale. The pipeline kept the same five decoders, recalculated the combined features using only the permitted recordings and centered the features within that sleeper. It omitted the time trends estimated from other participants in the original benchmark. These changes were tested together.

The reader needs four recordings. With just one test recording available at a time, that leaves a minimum of three earlier nights. Of the original 63 pairs, 37 met this requirement. They span 38 test nights from seven sleepers. The paired and single-night tests covered 85 distinct combinations of night and history. Masking unavailable inputs left every prediction unchanged, in agreement with the single-person reader.

## Results on the same nights

| Question | Original method | Separate readings | Shuffle *p* | Order shift *p* |
|---|---:|---:|---:|---:|
| Which report belonged to which night? | 31/37 | **28/37** | .005 | .015 |
| Did the predicted change agree with the ten ratings? | 25/37 | 20/37 | .315 | .510 |
| Did it agree with the six selected ratings? | 25/37 | 25/37 | .020 | .120 |
| Did one reading point the right way relative to the diary? | 32/48 | 26/48 | .210 | .200 |

The last two columns refer to the separate readings. They use 199 draws per control, counting the observed result once in the numerator and denominator. Every row uses earlier reports only. The 62% and 67% estimates in the original benchmark allowed later reports as well. The [technical note](../TECHNICAL_NOTE.md) defines the four measures.

## Why the exact probabilities differ

The first test sampled possible reassignments. For report matching, the exact test counted every permitted reassignment. Because pairs can share nights, each reassignment applies to all comparisons for that sleeper. Within each session and sleep stage, the two controls either shuffle the recordings freely or rotate them in their recorded order. Both allow the original ordering. The exact test combines the seven sleepers’ individual score distributions to calculate the distribution of the total score.

| Control | Average correct | Exact probability of 28 or more |
|---|---:|---:|
| Shuffle | 48.8% | .00226 |
| Order shift | 55.7% | .01669 |

The seven sleepers scored 7/8, 4/4, 0/1, 4/4, 7/9, 1/2 and 5/9. Giving each person equal weight yields 67.3%. Counting each pair equally yields 75.7%. Leaving out one person at a time gives 72.4% to 82.1% by pair. The controls hold the chosen model fixed. They do not account for the earlier search over models in this cohort.

## Who was in the report adapter's training pool?

The adapter learned from reports during fine-tuning. It was switched off when scoring the home study. A retrospective check grouped sleepers by whether any of their recordings belonged to the adapter's training pool. Everyone still contributed to development of the personal reader.

| Adapter training pool | Original method | Separate readings | Shuffle *p* | Order shift *p* |
|---|---:|---:|---:|---:|
| Outside | 14/20 (6 people) | 9/10 (3 people) | .0162 | .0244 |
| Inside | 33/43 (7 people) | 19/27 (4 people) | .0309 | .1297 |

For the ten outside pairs, the three sleepers contributed 4/4, 4/4 and 1/2. These overlapping comparisons give a useful check on exposure to the report task. Three sleepers provide too little evidence to estimate performance in new people. The last two columns apply only to the separate readings. They hold the reader and groups fixed and include no adjustment for exploring this split.

**How the split was recovered.** The original loader pooled eligible Lacaux, LODE and Zhang reports. It sorted the identifiers of sleepers with eligible sleep reports by study and participant, held out every third identifier starting with the first, then assigned the first 15% of the total (rounded) from the remaining list to validation. People with only wake reports entered training. The reconstructed list matched all 458 cached report entries in order and the logged counts of 78 training, 11 validation and 24 held-out participants. Training eligibility does not show how often a recording was sampled.

Among the 87 benchmark recordings, 48 belonged to the training pool, 33 to held-out sleepers and six were absent from this report source. The [split table](data/adapter_split.csv) records counts by the same zero-based indices as the [case sheet](data/cases.csv). The [calculation](overlap.py) partitions the recomputed comparisons and combines each group's exact sleeper histograms. The public bundle includes the split and supports checking the scores. Rebuilding the original training pool requires the source reports and training metadata.

## Reproduction

From the bundle root, `python run.py` checks the readings and combines the stored distributions. Use `python run.py --sampled --exact` to repeat the sampled comparisons and regenerate the exact distributions. The [recording guide](../RECORDINGS.md) explains the optional rebuild from EDF files.

The [case sheet](data/cases.csv) uses zero-based row numbers in the original benchmark. A second index of −1 denotes a single night. Empty separate scores mark cases with too little history. The [data card](../DATA_CARD.md) describes the feature bank and credits the LODE study. [Input hashes](data/inputs.json) identify the research inputs. [Package hashes](../SHA256SUMS.txt) cover the distributed files.
