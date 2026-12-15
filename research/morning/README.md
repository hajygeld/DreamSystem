# Reading each morning separately

[One-page report](morning-replay.pdf) · [All 37 comparisons](../Explore-pairs.html) · [Case sheet](data/cases.csv) · [Exact distributions](data/exact.json) · [Study plan](DREAM-SYSTEM-75-PROTOCOL.md)

Could we have made the first reading before the second night happened? In the original analysis, we used only earlier diary entries for the main comparison, but EEG from later nights helped set the scale of the signal. Here we went back to all 87 recordings and processed them one at a time.

Run `python trace_pair.py 8` and `python trace_pair.py 10` from the bundle root to compare two readings of night 7 with the same three earlier entries. The [worked example](../TECHNICAL_NOTE.md#3-model-architecture) explains the weights and the signs of both scores.

## What each prediction could use

For both nights in a pair, we stopped the diary and the EEG history just before the earlier night. We then added only the recording to be read, its position in the series and its supplied sleep stage. A night can appear in several pairs with different amounts of history.

Each recording supplied its own amplitude scale. We kept the five decoders, recalculated the combined features over the permitted recordings and centered the features within that sleeper. We omitted the time trends estimated from other participants in the original benchmark. These changes were tested together.

The reader needs four recordings. With just one test recording available at a time, that leaves a minimum of three earlier nights. Of the original 63 pairs, 37 met this requirement. They span 38 test nights from seven sleepers. Across the paired and single-night tests, we checked all 85 distinct combinations of night and history against the single-person reader. Masking unavailable inputs left the predictions unchanged.

## Results on the same nights

| Question | Original method | Separate readings | Shuffle *p* | Order shift *p* |
|---|---:|---:|---:|---:|
| Which report belonged to which night? | 31/37 | **28/37** | .005 | .015 |
| Did the predicted change agree with the ten ratings? | 25/37 | 20/37 | .315 | .510 |
| Did it agree with the six selected ratings? | 25/37 | 25/37 | .020 | .120 |
| Did one reading point the right way relative to the diary? | 32/48 | 26/48 | .210 | .200 |

The last two columns refer to the separate readings. They use 199 draws per control, counting the observed result once in the numerator and denominator. Every row uses earlier reports only. The 62% and 67% estimates in the original benchmark allowed later reports as well. The [technical note](../TECHNICAL_NOTE.md) defines the four measures.

## Why the exact probabilities differ

We first sampled possible reassignments, then counted all of them for the report assignment test. All comparisons for a given sleeper must move together because they share nights. We permuted recordings within each session and sleep stage, either freely or by rotating the recorded sequence. Both rules allow the original ordering. We counted the scores for each sleeper and combined those distributions to obtain the total across all seven.

| Control | Average correct | Exact probability of 28 or more |
|---|---:|---:|
| Shuffle | 48.8% | .00226 |
| Order shift | 55.7% | .01669 |

The seven sleepers scored 7/8, 4/4, 0/1, 4/4, 7/9, 1/2 and 5/9. Giving each person equal weight yields 67.3%. Counting each pair equally yields 75.7%. Leaving out one person at a time gives 72.4% to 82.1% by pair. The controls hold the chosen model fixed. They do not account for the earlier search over models in this cohort.

## Reproduction

From the bundle root, `python run.py` checks the readings and combines the stored distributions. Use `python run.py --sampled --exact` to repeat the sampled comparisons and regenerate the exact distributions. The [recording guide](../RECORDINGS.md) explains the optional rebuild from EDF files.

The [case sheet](data/cases.csv) uses zero-based row numbers in the original benchmark. A second index of −1 denotes a single night. Empty separate scores mark cases with too little history. The [data card](../DATA_CARD.md) describes the feature bank and credits the LODE study. [Input hashes](data/inputs.json) identify the research inputs. [Package hashes](../SHA256SUMS.txt) cover the distributed files.
