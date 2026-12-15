# Recording conditions and results from other studies

Run `python run.py --experiments` from the directory containing `run.py`. The recording tests start with derived EEG features and compute the pair assignments. Other studies contribute only aggregate statistics. The tables below specify what each calculation starts from.

## How much EEG was available?

The experiment varied how much EEG to include before awakening. For each interval, the pipeline recalculated each sleeper’s typical channel amplitude and ran all five decoders again. The supplied matrices contain the resulting features. The script uses the original reader to calculate each score. “Earlier” restricts the diary to entries before both nights. The EEG processing still uses the sleeper’s full series.

| Interval | All other reports, 140 pairs | Earlier reports, 63 pairs |
|---|---:|---:|
| Last 30 seconds | 83 (59.3%) | 42.5 (67.5%) |
| Last 59 seconds | 86.5 (61.8%) | 43 (68.3%) |
| First 59 seconds of the two-minute interval | 95 (67.9%) | 42.5 (67.5%) |
| Full interval, up to 118 seconds | 100.5 (71.8%) | 47 (74.6%) |

The longer interval did best here. The first half also outscored the last half with all other reports. The comparison leaves open whether the amount of EEG or its timing mattered more. In a separate exploratory test on the 72-night participant, longer intervals beyond two minutes did not improve the score.

**Why 100.5 here and 99.5 in the main benchmark?** The duration and filter experiments used a fresh feature extraction, labeled `AS-IS` in the output. Their unrestricted reference differs by one pair credit from the archived feature bank when later reports are allowed. Both give 47/63 with earlier reports. All comparisons below use a reference from the same extraction and the same eligible recordings. The experiment reruns scoring, not the historical extraction or its 300 shuffles.

## How did filtering the signals affect accuracy?

| Input across 87 recordings | All other reports | Earlier reports |
|---|---:|---:|
| Unrestricted reference | 100.5/140 | 47/63 |
| 1–25 Hz | 83/140 | 37.5/63 |
| Low-pass at 25 Hz | 90/140 | 38/63 |
| Low-pass at 35 Hz | 96/140 | 46/63 |
| High-pass at 1 Hz | 87/140 | 37.5/63 |
| Only 25–45 Hz | 76/140 | 36/63 |
| Only 12–25 Hz | 75/140 | 34/63 |
| Below 12 Hz | 85/140 | 32.5/63 |

Restricting the signal to 1–25 Hz reduced the number of correct assignments in both tests. A 35 Hz low-pass filter retained 46 of 63 credits. These are observations about an existing decoder operating on altered inputs. They cannot isolate which frequencies carry information about the dream.

## Which electrodes were available?

Each comparison required at least four recordings per person with usable signals from the specified electrode pairs. The pipeline recalculated centering and time correction using just the recordings in that subset. “Posterior” below means voltage differences that include an occipital electrode. Some also include a frontal electrode.

| Same recordings for each comparison | All other reports | Earlier reports |
|---|---:|---:|
| Reference for the frontal subset, 80 recordings | 86.5/121 | 40/54 |
| Frontal only | 70/121 | 28/54 |
| Frontal only, 1–25 Hz | 64.5/121 | 25.5/54 |
| Reference for the posterior subset, 74 recordings | 84/118 | 40/53 |
| Posterior only | 76/118 | 28/53 |

Reconstructing the scoring step for the restricted subsets produced slightly different results in three conditions. The original log recorded 69/121 and 27/54 for frontal only, 63.5/121 for frontal with filtering, and 76.5/118 for posterior only. The largest discrepancy is one pair credit. Its cause remains unresolved. The tables show the scores the code reproduces today. The historical significance estimates apply to different scores and are omitted.

Both channel restrictions lost matches on the earlier-report test. This could reflect lost signal, a decoder unfamiliar with the modified inputs, or both. The tests cannot establish a required electrode layout or predict a new device’s accuracy.

## Ranking richness across labs

A separate ridge regression used 20 EEG band-power features. It was trained on report word count in the Turku REM study. For each test sleeper, the model ranked dreams within the same sleep stage. There were no personal calibration reports. This analysis asks which report contains more material. A model can get that ordering right without identifying the subject of either report.

| Test lab | Report length or rated complexity | Blinded element count |
|---|---:|---:|
| DATA1 | 121/194 | No element test |
| Kumral | 9/19 | 9/18 |
| LODE | 84/148 | 85/142 |
| Zhang | 81/121 | 65/95 |
| Pooled | **295/482 (61.2%)** | **159/255 (62.4%)** |

The first test used the study’s complexity rating in DATA1 and word counts elsewhere. The second counted characters, places, objects and actions in three studies. Both use N2, N3 and REM. Tied targets do not contribute a pair. The element test used a different set of pairs. The difference between the two percentages is not a measured improvement.

**Exact checks from aggregate counts.** The package contains the number of concordant pairs in each lab and the frequency of each pattern of tied target values within sleepers and stages. No predicted scores were tied within those groups. Conditional on those scores, arrange the target values in prediction order. Every distinct arrangement is equally likely under exchangeability within that group. The script counts the arrangements yielding each possible number of concordant pairs, then combines the distributions across groups. This preserves the dependence between pairs sharing reports.

The exact one-sided probabilities are **.000504** for the four-lab comparison and **.001762** for element counts. The earlier reports quoted sampled probabilities of .0006 and .0014. Counting all arrangements removes the uncertainty from drawing a random sample of them. It does not adjust for past model selection. This bundle checks the arithmetic and null distributions. Rebuilding the individual predictions would require the original study features, training data and report measures.

## The other sleep recordings

**101 Nights.** One sleeper contributed 72 nights with a morning report, recorded with a 58-site cap. The reader used earlier reports only. The 747 correct assignments came from N1 (19/28), N2 (699/1,176), N3 (24/36) and REM (5/6). The pooled result is 60.0%. These pairs overlap heavily. The 1,246 comparisons describe one person.

Eleven of 500 within-stage shuffles equaled or beat 747, giving a one-sided probability of 12/501. Two of the 71 nonzero shifts of the whole series did so. Including the observed ordering gives 3/72. The files contain stage totals and frequency tables of control scores, with two units per pair credit. The script checks these totals and probabilities without individual predictions. An earlier diagnostic using only amplitude scored about 57%, so the result does not establish which EEG features carried the association.

**SCAN.** Of 18 people, ten had enough reports for the main analysis. The study used two to four frontal and central channels filtered to 1–25 Hz. With all other reports available the model matched 19/42 pairs (45.2%). The reported control means were 46.9% for free shuffles and 44.7% for shifts, with one-sided probabilities of .65 and .53. The blind test did not confirm the result. The summary contains no transcripts, individual features or assignment draws. Its proportion can be checked from the reported count.

## Files

[Scoring code](checks.py) uses [LODE features](data/recordings.npz), [richness totals](data/richness.json) and [external study totals](data/external.json). The [source fingerprints](data/sources.json) identify the three upstream feature caches. They are not required to run the analysis. See the [data card](../DATA_CARD.md) for credits and disclosure limits.
