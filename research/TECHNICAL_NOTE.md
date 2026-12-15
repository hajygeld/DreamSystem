# Dream System 0.1.1

Dream System is a multimodal machine learning system for personalized dream decoding. The goal is to reconstruct dream content from sleep EEG. Its current reader predicts how a dream differs from the sleeper’s usual reports along two broad dimensions.

## 1. What can home EEG reveal about a dream?

Given two morning reports and two EEG recordings from the same sleeper, can Dream System assign both reports to the correct nights? With a diary of earlier dreams, the system matched **47 of 63 pairs** from 13 people. Did the system need the second recording to interpret the first? When it read each recording separately, it matched **28 of 37 eligible pairs** from seven of the same people.

On those same 37 pairs the original method matched 31. Both analyses use one development cohort. A blind test on SCAN with different equipment matched 19 of 42 pairs (45.2%), a chance-level result. The home finding did not replicate there.

Can the system name a detail from one dream before seeing the report? When asked to choose one of five possible details, the diary alone and the diary with EEG each scored 26 out of 61. EEG corrected one answer and turned one correct answer into an error.

This note covers the full research bundle. File paths start in the directory containing `run.py`. Section 3 follows a prediction from EEG and diary entries to the final assignment. The historical benchmark in `release/` remains unchanged.

## 2. Recordings and eligibility

The [LODE study](https://doi.org/10.6084/m9.figshare.22147085.v1) recorded sleep at home with a five-electrode dry headband. The electrodes were Fp1, F7, F8, O1 and O2. The device recorded seven voltage differences at 250 Hz. Participants dictated reports in Italian after waking.

The benchmark includes 87 recordings from 13 sleepers with at least four usable reports each. The stage before awakening was N2 on 48 nights, REM on 36 and N1 on three. Each recording represents a different morning for that sleeper. The analysis uses up to 118 seconds of EEG ending two seconds before the estimated arousal.

There were 140 pairs from the same sleeper, session and sleep stage. Requiring two reports from before the earlier test night left 63 pairs. Requiring three left 37, drawn from 38 distinct test nights. Five people contributed 50 of the 63 original pairs. A pair of nights counts once even though the assignment determines where both reports go. A night can appear in multiple pairs.

## 3. Model architecture

Dream System uses EEG to decide how much weight to give each earlier night. The corresponding diary entries supply the meaning. This separation lets the same neural networks serve different sleepers. A new diary entry changes what the reader can draw on without requiring another round of neural network training.

### From scalp voltages to a representation of each night

All five decoders start from IMT Atlantique’s pretrained **REVE-large** EEG transformer. Fine-tuning updated the top eight transformer layers and the query token used for attention pooling in each decoder. The encoder combines an attention-weighted average with a simple average across electrodes and time patches. Concatenating them gives 2,432 numbers per two-second window. A projection head combines a linear layer with a small neural network and normalizes the result to a 768-dimensional vector.

Four checkpoints used different random seeds for the same training procedure. A fifth used a different amplitude scaling procedure. The [decoder inventory](release/DECODERS.md) gives their training history and hashes. The [encoder and projection head](release/dreamsystem/pipeline/_decoder.py) show which parameters could change.

The five runs started from REVE-large after adaptation on UFRN sleep recordings and further training on cued sleep, perception and imagery. The table lists the final fine-tuning sources identified from the training configuration, logs and saved results. It covers the project's training stages. The full inventory of upstream REVE pretraining data is outside this study.

| Task | Sources |
|---|---|
| Picture viewing | THINGS-EEG2, Xie, Stecher |
| Imagery | Xie, Stecher, Gao, Wilson, Rybar |
| Paired perception and imagery | PerceiveImagine |
| Awake images and sounds, cued N2/N3 and REM sleep | Sleep Interpreter |
| Dream and sleep-onset reports | LODE, Lacaux, Zhang, UFRN, Kumral, TWC-USA |
| Waking thoughts | Bruno and hypnosis report datasets (training labels `thought_bruno` and `thought_hypnosis`) |

Dream and waking-thought reports also appeared during training. Their loss updated a separate low-rank adapter. Joint gradient clipping allowed an indirect effect on the size of updates to the shared network. Dream System reads the home recordings with the adapter off and all five sets of neural weights fixed.

The report adapter's training pool included 48 of the 87 LODE recordings from seven of the 13 sleepers. The report task ran with gradients disabled in the shared network. Checkpoint selection excluded report scores. The [overlap analysis](morning/README.md) separates results for those seven sleepers from the other six. Both target reports were withheld from each personal prediction. Some recordings had already been available to the adapter during fine-tuning.

The [recording pipeline](release/dreamsystem/pipeline/recording.py) filters the signal, checks for artifacts and estimates the start of arousal. The study supplies sleep stage. The decoders process overlapping two-second windows spaced one second apart. The [feature extraction code](release/dreamsystem/pipeline/extract.py) retains both the projected outputs and intermediate features from the first decoder.

The [15 representations](release/dreamsystem/pipeline/_views.py) describe different aspects of the same recording. Together they occupy 3,711 columns in the benchmark feature bank.

| Representations | What they preserve |
|---|---|
| Six projections | Alternative projections of the decoder outputs, including different ways to combine the five models and a correction for resampling |
| Three further views | The combined 768-dimensional output, the first decoder’s 2,432 encoder features and similarities computed separately for each decoder |
| Six summaries over time | Mean, median, trimmed mean, recent windows, windows furthest from the recording mean and covariance |

### From diary entries to scene coordinates

The [report encoder](release/dreamsystem/pipeline/text.py) uses **M-CLIP**, a multilingual model based on XLM-RoBERTa, to embed each report in its original language. The encoder averages the segment embeddings, weighting each by its token count. A fixed linear transformation maps the text representation into a 768-dimensional image embedding space. After normalization and centering, the reader projects the report onto two fixed directions derived from picture-viewing targets.

The two resulting numbers are the report’s *scene coordinates*. Neither coordinate has a single label such as “outdoors”. The neural decoders and the report encoder both use visual representations, but the assignment does not depend on directly matching the EEG vector to a sentence. The connection between a sleeper’s EEG and the meaning of the diary comes from their earlier paired recordings and reports.

### How a sleeper’s history changes the prediction

The [reader](release/dreamsystem/core.py) compares recordings within a sleeper. For each EEG representation, it computes four similarities and regresses out the fitted effects of distance between nights and differences in sleep stage. Nine rules convert the adjusted similarities into signed weights on the earlier nights.

| Component | Choices |
|---|---|
| Four similarity measures | Cosine similarity, dot product, Gaussian kernel and a bounded dot product |
| One linear rule | Centered similarity to the earlier recordings |
| Three regularized solutions | Ridge penalties of 0.1, 1 and 10 |
| Three softmax rules | Temperatures of 0.5, 1 and 2 |
| Two nearest-neighbor rules | Use the closest recording or the closest two |

The reader averages **15 × 4 × 9 = 540 combinations**. They share the same five neural decoders. Each rule’s weights are normalized by the sum of their absolute values, with a numerical safeguard for zero. The averaged weights sum to zero. Positive weights add an earlier report’s deviation from the diary mean, and negative weights subtract it.

For each test night, the calculation is

```text
prediction = sum over earlier nights i of
             weight[i] × (report_coordinates[i] − mean_diary_coordinates)
```

For each test night, the reader first computes the EEG weights without access to any report. It then applies those weights to the known diary coordinates. Only the scoring step uses the two withheld reports.

### A worked example from sleeper 4

For pair 8, the reader processed nights 7 and 9 separately. Both predictions used nights 3, 4 and 5 as their common history. Each column below shows the weights that the reader assigned to those earlier reports.

| Earlier diary entry | Weight for night 7 | Weight for night 9 |
|---|---:|---:|
| Night 3 | −0.014591 | −0.132466 |
| Night 4 | +0.155263 | +0.033110 |
| Night 5 | −0.140672 | +0.099356 |

For night 7 the reader gave the strongest positive weight to night 4. Night 5 contributed in the opposite direction. The predicted changes from the diary mean were (−0.02355, +0.05015) for night 7 and (−0.03707, +0.06280) for night 9. The difference between the withheld reports pointed in a similar direction to the difference between the predictions. Their dot product was **+0.002204**, a match.

Pair 10 used the same history and compared night 7 with night 15. The prediction for night 7 was identical. The new comparison gave **−0.000343**, a miss. The sign determines the assignment. The magnitude is specific to the coordinate scale and does not give a probability of success.

Run [trace_pair.py](trace_pair.py) from the bundle root to see the weights, coordinates and final calculation. Pair numbers follow the interactive study.

```sh
python trace_pair.py 8
python trace_pair.py 10
python trace_pair.py 10 --method original
```

### Two ways to process the EEG

**Original benchmark.** Earlier-only calibration restricts the reports. The EEG preprocessing uses the sleeper’s full series, including later nights. It also removes a trend in night number and clock time estimated from other people in the study.

**Separate readings.** The pipeline extracted features from one recording at a time. Each reading uses the current recording, its order and supplied stage, and the same earlier EEG and diary history as its partner. The second test recording cannot enter the first prediction or vice versa. Each recording supplies its own amplitude scale. The reader centers features over the allowed recordings without using other people’s time trends. These changes were tested together. The reader requires four recordings in total, hence the minimum of three earlier entries.

The same night can appear in tests with different amounts of history. The paired and single-night tests covered 85 distinct combinations of recording and history. With unavailable inputs masked, each prediction matched the single-person reader’s output.

## 4. How scoring works

**Report assignment.** Subtract the two predictions in a fixed order and subtract the two reports’ coordinates in the same order. A positive dot product favors the true assignment. A negative value favors the swap. Absolute margins below 10⁻¹² earn half credit. During each evaluation the two withheld reports enter at scoring. Removing the ten content ratings and their mapping preserved every original and separate assignment. The [regression test](tests/test_bundle.py) repeats this check.

**Content differences.** A blinded AI annotator scored each report from 0 to 3 on ten dimensions. The annotator received shuffled codes without EEG, names of participants, night numbers or lab labels. A linear map trained on reports from the other 38 people in the wider benchmark translates the two predicted coordinates into ten rating changes. The score compares the predicted change with the observed rating differences, scaled by their spread in the training data. Equal profiles have no direction and are omitted. A correct overall direction can contain several wrong statements.

The ten ratings cover outdoor, institutional and domestic settings, travel, other people, conversation, emotion, eventfulness, work or study, and food. The six-field analysis covers the three settings, travel, other people and food. The subset was selected after inspecting the results, so its score is exploratory. Both profiles are translations of the same coordinate prediction. Food and eating accounted for much of the agreement.

The archived annotations do not record the annotator’s model name or version. A second AI rating pass on 22 reports agreed within one point on 100% of ratings and agreed on presence (score ≥ 2) in 95% of cases. This measures consistency between rating passes. The study included no human rating comparison.

**Diary size.** Five people had enough recordings to test the same 92 pairs with two, four or six calibration reports. For each diary size, the test used 20 draws from all other reports, including those from later nights. Average accuracy rose from 56.4% to 63.3% to 66.1%. This comparison concerns the number of available reports in those five people. It does not predict the gain from recording another night.

**Single-night direction.** This test compares the reading with the difference between the report’s coordinates and the average coordinates of the known diary entries. A positive dot product means that the reading pointed in the correct general direction. Section 6 describes the separate tests that require a specific assertion.

## 5. What happened when the EEG was reassigned?

| Method | Correct assignment | Proportion |
|---|---:|---:|
| Original, earlier reports | 47/63 | 74.6% |
| Original, restricted to the separate replay’s pairs | 31/37 | 83.8% |
| Each night read separately | 28/37 | 75.7% |
| Original, all other reports including later nights | 99.5/140 | 71.1% |

For the original 47/63 result, an earlier computational audit reported exact one-sided probabilities of about .0003 for shuffling and .004 for shifting. Those values come from the archived analysis. The exact calculation below concerns the 37 pairs read separately.

All 28 successful separate assignments were among the original 31 successes. Giving each of the seven sleepers equal weight yields 67.3%. The 75.7% result weights each pair equally.

For the 37 pairs, both controls reassigned EEG recordings within each sleeper, stage and session. A free shuffle permits every ordering. A circular shift rotates the recordings in their existing order. Both include unchanged assignments. All comparisons involving the same sleeper are scored together. Combining the seven distributions preserves the dependence between pairs that share nights.

| Control for the separate readings | Average matched | Fraction reaching 28 or more |
|---|---:|---:|
| Free shuffle | 48.8% | 0.00226 |
| Order shift | 55.7% | 0.01669 |

The fractions are exact one-sided probabilities under those two reassignment rules. They condition on a method selected during development. The project explored 121 ensembles in this cohort. These probabilities do not account for that search or establish performance in a new population.

The [historical selection checks](release/TECHNICAL_NOTE.md) used different comparisons. For the original 47/63 result with earlier reports, comparing the selected score with the best of 24 ensembles plus a reference in each reassignment gave *p* = .010 for shuffles and .015 for shifts. Using the best of 4,005 individual configurations instead gave .115 and .31. The 121-ensemble comparison used all other reports, including later nights, and gave .010 and .065. None of these calculations adjusts the 28/37 replay for model selection.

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

**Presence or absence.** A rating of 2 or 3 counted as clearly present. The diary predicted presence when more than half of its entries met that threshold. The EEG version adjusted the diary’s log odds using the predicted change. On 522 yes/no statements about the selected six dimensions across 87 nights, using all other diary entries, the diary alone scored 74.7% and the diary with EEG scored 64.6%. EEG corrected 21 statements and changed 74 correct ones to errors. With earlier entries only, accuracy went from 73.0% to 67.0% on 330 statements. Version 0.1.1 calculates the EEG scale using only the allowed calibration set.

**One choice per night.** The experimental reconstruction reader kept the timing of each recording. It compared six- and twelve-second intervals of EEG band power and neural decoder features with intervals from earlier recordings. It used these similarities to adjust the diary’s ranking of five possible details. This experiment ran separately from the 540 combinations in the assignment model. A rating of at least two counted as support. Both the diary and the EEG-assisted reader scored 26/61. Always choosing outdoors scored 27/61. Of 22 diary errors with a supported alternative, 14 could not be fixed by changing the weight on that reader’s EEG scores, even with hindsight. The [reconstruction report](reconstruction/README.md) explains this bound and the separate simulations.

## 7. Additional experiments

| Question | Finding | What you can check |
|---|---|---|
| Did a longer interval help? | The last 30, 59 and 118 seconds scored 59.3%, 61.8% and 71.8% using all other reports. | Recompute the assignments from the alternative LODE features. |
| Did the recording setup matter? | Restricting the input to frontal derivations and 1–25 Hz gave 25.5/54 with earlier reports. The matched unrestricted input scored 40/54. | Recompute both on the same 80 recordings. |
| Did the method work for another sleeper? | In one person with 72 full-cap nights, it matched 747/1,246 pairs using earlier reports. A simple amplitude measure scored about 57%. | Sum stage totals and check the stored control distributions. |
| What happened in the blind test? | In SCAN, 10 of 18 participants qualified. Using all other reports, the model matched 19/42 pairs (45.2%), at chance. | Check the reported fraction. The records and transcripts are excluded. |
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
