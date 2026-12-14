# Dream System 0.1.1

## 1. What can home EEG tell us about a dream?

Take two morning reports and two EEG recordings from the same sleeper. Can we assign both reports to the correct nights? With a diary of earlier dreams, Dream System matched **47 of 63 pairs** from 13 people. We then asked whether the first night’s reading depended on having the second recording. When we processed each recording separately, the system matched **28 of 37 eligible pairs** from seven of the same people.

On those same 37 pairs the original method matched 31. Processing the recordings separately cost three matches. Both analyses use one development cohort. A separate blind test on different recordings matched 19 of 42 pairs, consistent with its controls.

Can the system name a detail from one dream before seeing the report? When asked to choose one of five possible details, the diary alone and the diary with EEG each scored 26 out of 61. EEG corrected one answer and turned one correct answer into an error.

This note covers the full research bundle. File paths start in the directory containing `run.py`. The historical benchmark in `release/` remains unchanged. For the current results, scope and corrections, use this note.

## 2. Recordings and eligibility

The [LODE study](https://doi.org/10.6084/m9.figshare.22147085.v1) recorded sleep at home with a five-electrode dry headband. The electrodes were Fp1, F7, F8, O1 and O2. The device recorded seven voltage differences at 250 Hz. Participants dictated reports in Italian after waking.

The benchmark includes 87 recordings from 13 sleepers with at least four usable reports each. The stage before awakening was N2 on 48 nights, REM on 36 and N1 on three. Each recording represents a different morning for that sleeper. The analysis uses up to 118 seconds of EEG ending two seconds before the estimated arousal.

There were 140 pairs from the same sleeper, session and sleep stage. Requiring two reports from before the earlier test night left 63 pairs. Requiring three left 37, drawn from 38 distinct test nights. Five people contributed 50 of the 63 original pairs. A pair of nights counts once even though the assignment determines where both reports go. A night can appear in multiple pairs.

## 3. How a reading is made

Five neural decoders process two-second EEG windows. Their outputs and intermediate features yield 15 representations of each recording. We trained the decoders on picture viewing, imagery and cued sleep tasks. Dream reports also entered training through a separate output adapter. That adapter is disabled for this analysis. Joint gradient clipping during training allowed an indirect influence. The [decoder inventory](release/DECODERS.md) records the checkpoints and their provenance.

For each representation, the reader computes four measures of similarity between nights. It removes the fitted contribution of the gap between nights and whether their sleep stages differ. Nine rules turn those similarities into weights for the known diary entries. The reader normalises and averages the weights, then applies them to the known reports after subtracting their mean. The [reader code](release/dreamsystem/core.py) specifies the kernels, normalization and weights.

Each report is represented by a multilingual text embedding mapped into image space. Two fixed directions derived from picture targets give a pair of numbers for each report. We call them scene coordinates. A prediction gives a direction relative to the sleeper’s diary mean. It cannot by itself identify an object or generate report text.

**Original benchmark.** Earlier-only calibration restricts the reports. The EEG preprocessing uses the sleeper’s full series, including later nights. It also removes a trend in night number and clock time estimated from other people in the study.

**Separate readings.** We rebuilt features for each recording in isolation. Each reading uses the current recording, its order and supplied stage, and the same earlier EEG and diary history as its partner. The second test recording cannot enter the first prediction or vice versa. Each recording supplies its own amplitude scale. The reader centres features over the allowed recordings without using other people’s time trends. These changes were tested together. The reader requires four recordings in total, hence the minimum of three earlier entries.

One night can be read from different amounts of history. Across the paired and single-night tests we checked all 85 distinct combinations of recording and history by masking unavailable inputs and comparing with the single-person reader.

## 4. How we scored the predictions

**Report assignment.** Subtract the two predictions in a fixed order and subtract the two reports’ coordinates in the same order. A positive dot product favours the true assignment. A negative value favours the swap. Absolute margins below 10⁻¹² earn half credit. The two withheld reports enter at scoring.

**Content differences.** A blinded AI annotator scored each report from 0 to 3 on ten dimensions. The annotator received shuffled codes without EEG, names of participants, night numbers or lab labels. A linear map trained on reports from the other 38 people in the wider benchmark translates the two predicted coordinates into ten rating changes. We compare the predicted change with the difference in ratings scaled by their spread in the training data. Equal profiles have no direction and are omitted. A correct overall direction can contain several wrong statements.

The ten ratings cover outdoor, institutional and domestic settings, travel, other people, conversation, emotion, eventfulness, work or study, and food. After inspecting results, we examined a subset covering the three settings, travel, other people and food. The six-field score is exploratory. Both profiles are translations of the same coordinate prediction. Food and eating accounted for much of the agreement.

**Diary size.** Five people had enough recordings to test the same 92 pairs with two, four or six calibration reports. For each size, we drew from all other reports 20 times, allowing later nights. Average accuracy rose from 56.4% to 63.3% to 66.1%. This comparison concerns the number of available reports in those five people. It does not predict the gain from recording another night.

**Single-night direction.** We compare a reading with the report’s displacement from the mean of the known diary entries. A positive dot product means that the reading pointed in the correct general direction. Section 6 describes the separate tests that require a specific assertion.

## 5. What happened when the EEG was reassigned?

| Method | Correct assignment | Proportion |
|---|---:|---:|
| Original, earlier reports | 47/63 | 74.6% |
| Original, restricted to the separate replay’s pairs | 31/37 | 83.8% |
| Each night read separately | 28/37 | 75.7% |
| Original, all other reports including later nights | 99.5/140 | 71.1% |

For the original 47/63 result, an earlier computational audit reported exact one-sided probabilities of about .0003 for shuffling and .004 for shifting. Those values come from the archived analysis. The exact calculation below concerns the 37 pairs read separately.

All 28 successful separate assignments were among the original 31 successes. Giving each of the seven sleepers equal weight yields 67.3%. The 75.7% result weights each pair equally.

For the 37 pairs, we reassigned EEG within each sleeper, stage and session. A free shuffle permits every ordering. A circular shift rotates the recordings in their existing order. Both include unchanged assignments. All comparisons involving the same sleeper are scored together. Combining the seven distributions preserves the dependence between pairs that share nights.

| Control for the separate readings | Average matched | Fraction reaching 28 or more |
|---|---:|---:|
| Free shuffle | 48.8% | 0.00226 |
| Order shift | 55.7% | 0.01669 |

The fractions are exact one-sided probabilities under those two reassignment rules. They condition on a method selected during development. The project explored 121 ensembles in this cohort. These probabilities do not account for that search or establish performance in a new population.

`python run.py` recomputes the observed readings and combines the supplied participant histograms. `python run.py --exact` rebuilds the histograms. `--sampled` separately runs 199 draws of each kind. The original benchmark’s `release/reproduce.py` uses its own draws. Its results can differ from the earlier audit probabilities in the archived note. The archived reviews were AI-assisted computational checks. The work has yet to undergo peer review.

## 6. How much content was recovered?

| Prediction | Diary available | Result |
|---|---|---:|
| Overall change across ten ratings | All other reports | 85.5/138 (62.0%) |
| Overall change across the selected six | All other reports | 91.5/136 (67.3%) |
| Overall change across ten ratings | Earlier reports, original processing | 39/62 (62.9%) |
| Overall change across the selected six | Earlier reports, original processing | 37/61 (60.7%) |
| Single-night direction | Earlier reports, original processing | 40/61 (65.6%) |
| Single-night direction | Earlier reports, separate processing | 26/48 (54.2%) |

With separate readings, the ten- and six-rating comparisons scored 20/37 and 25/37. Neither passed both sampled controls. The earlier audit considered all 210 possible six-rating subsets. Its adjusted probabilities for the 67.3% result were about .03 and .09. The bundle reproduces the observed score. The historical selection analysis is outside the bundle.

**Presence or absence.** We counted a rating of 2 or 3 as clearly present. The diary predicted presence when more than half of its entries met that threshold. The EEG version adjusted the diary’s log odds using the predicted change. On 522 yes/no statements about the selected six dimensions across 87 nights, using all other diary entries, the diary alone scored 74.7% and the diary with EEG scored 64.6%. EEG corrected 21 statements and changed 74 correct ones to errors. With earlier entries only, accuracy went from 73.0% to 67.0% on 330 statements. Version 0.1.1 calculates the EEG scale using only the allowed calibration set.

**One choice per night.** A different reader looked for six- and twelve-second patterns shared with earlier recordings. It chose one of five possible details. A rating of at least two counted as support. Both the diary and the EEG-assisted reader scored 26/61. Always choosing outdoors scored 27/61. Of 22 diary errors with a supported alternative, 14 could not be fixed by changing the weight on that reader’s EEG scores, even with hindsight. The [reconstruction report](reconstruction/README.md) explains this bound and the separate simulations.

## 7. Additional experiments

| Question | Finding | What you can check |
|---|---|---|
| Did a longer interval help? | The last 30, 59 and 118 seconds scored 59.3%, 61.8% and 71.8% using all other reports. | Recompute the assignments from the alternative LODE features. |
| Did the recording setup matter? | Restricting the input to frontal derivations and 1–25 Hz gave 25.5/54 with earlier reports. The matched unrestricted input scored 40/54. | Recompute both on the same 80 recordings. |
| Did the method work for another sleeper? | In one person with 72 full-cap nights, it matched 747/1,246 pairs using earlier reports. A simple amplitude measure scored about 57%. | Sum stage totals and check the stored control distributions. |
| What happened in the blind test? | In SCAN, 10 of 18 participants qualified. Using all other reports, the model matched 19/42 pairs. | Check the reported fraction. The records and transcripts are excluded. |
| Can EEG rank dream richness without a personal diary? | A separate model ranked 295/482 pairs by complexity or report length across four labs. It ranked 159/255 by element count across three labs. | Recompute pooled rates and exact conditional probabilities from aggregate counts. |

Run `python run.py --experiments`. The [experiment report](experiments/README.md) identifies the inputs, which numbers changed in the replay, and which results are available only in aggregate. The recording comparisons show how this reader behaved when inputs changed. They cannot determine the minimum hardware needed. The richness experiment asks which report contains more material. Identifying its subject is a separate problem.

## 8. What remains unresolved

The headband results concern a particular group of people with repeated reports. They do not establish that a model trained on other people can describe a new sleeper’s dream. The blind test did not confirm the pairing result. It also differed in hardware, filtering and diary size, so the cause of the difference remains uncertain.

Other exploratory tests of recurring people, actions and role assignments did not yield reliable descriptions. A fine-tuning study stopped after 14 of 16 planned variants. Its planned selection and averaging steps were never completed. Those studies are background for the research question and are not part of the executable benchmark.

## 9. Files and scope

- [Data card](DATA_CARD.md) lists what is included, the sources and what remains private.
- [Separate readings](morning/README.md) documents the replay, [case sheet](morning/data/cases.csv) and [exact distributions](morning/data/exact.json).
- [Recording guide](RECORDINGS.md) explains the optional raw EEG checks and the separate decoder files.
- [Original expected counts](release/expected.json) and [sampled results](release/reproduced.json) distinguish benchmark observations from control draws.
- [Checksums](SHA256SUMS.txt) cover the distributed files. The original benchmark’s internal ledger references describe its development history. No private ledger is needed for the checks listed here.

The [original note](release/TECHNICAL_NOTE.md) predates the separate replay. Two points need clarification. The 47/63 assignment result used earlier reports only. The 62% and 67% content comparisons also used later reports. The electrode and filter results in the original section 7 describe this model’s sensitivity to those changes. They do not establish a hardware requirement.
