# Dream System research preview 0.1 — technical note

16 November 2026. This note gives the method, the controls, every number behind the front page including the negative results, and where each number comes from. "Reviewed" means a separate computational audit - an AI-assisted review session working from the code and data, not scientific peer review - reproduced the number and tried to break it; "verified" means a second such audit reproduced it and recomputed its controls.

## 1. Data

**LODE (DREAM set 3).** Participants wore a five-electrode dry EEG headband (Dreem; Fp1, F7, F8, O1, O2, seven derivations, 250 Hz) at home for about two weeks and dictated their dream each morning. The release contains 140 seconds before each awakening. The benchmark uses the 13 people with at least four reports that include sleep-staged awakenings: 87 recordings, each the single morning awakening of its night (48 N2, 36 REM, 3 N1), reports in Italian with a median of 122 words. Scored pairs are two nights of one person in the same sleep stage and session: 140 pairs.

**Inputs shipped here.** For each recording: the feature bank of the frozen reader (§2), metadata, the report as numbers (§3), and blinded annotations (§4). See `data/DATA_CARD.md`.

## 2. The reader

Two minutes of EEG ending two seconds before the estimated arousal are cut into 2-second windows, scaled by the person's typical per-channel amplitude, and passed through five frozen neural decoders trained on other data (picture viewing, mental imagery and cued sleep, with image-embedding targets). Dream reports were in the training mixture, but their gradients went only into a small output adapter that is switched off here; they reached the parts used only indirectly, through joint gradient clipping (`DECODERS.md`). Their outputs give fifteen "views" of a recording (pooled outputs on fixed filters, window statistics, encoder features). This stage is in `dreamsystem/pipeline/` (see `PIPELINE.md`); from the public LODE EDF files it rebuilds the shipped feature bank to within 9 × 10⁻¹⁶ (`check_lode.py`).

From there everything is in `dreamsystem/core.py` and sees no report:

1. **Nuisance step.** Each feature is centred within person, and a slope on night number and clock time, fitted on the other people of the lab, is removed (`operator`).
2. **Kernels.** For each view and each of four similarity measures (cosine, dot product, Gaussian, bounded), the similarity between every two recordings of a person, with the part explained by their distance in time and by a difference in sleep stage regressed out.
3. **Calibration weights.** For a recording to be read and a set of the person's other recordings with known reports, nine fixed rules (linear, three ridge solutions, three softmax temperatures, nearest one and two) turn each kernel into weights over the calibration recordings. Weights are normalised, averaged over rules, kernels and views, and centred.
4. **Output.** `weights @ (known reports − their mean)`, in whatever numeric report space is supplied.

The reader has no parameters fitted on reports: a person's reports enter only as the known targets that the weights combine, and the scored nights' reports never enter their own calibration set. The content map of §4 is fitted on other people's reports, never the scored person's. The configuration (fifteen views, mean pooling) was fixed on 14 November 2026 as one of 121 ensembles examined on these same people (§6, Selection).

## 3. Report targets

Each report is embedded with a multilingual text encoder (M-CLIP, XLM-RoBERTa large mapped to CLIP ViT-L/14 text space), mapped to the image-embedding space by a fixed linear bridge, and expressed relative to a fixed offset: a 768-dimensional vector (`embedding`). Its projection on two fixed directions, the leading directions of picture-viewing targets, gives the two **scene coordinates** (`coords`). Reports are used in their original language; nothing is translated.

## 4. Blinded annotations

An AI rater read all benchmark reports under shuffled codes, with no access to EEG, identities, nights or labs, and scored ten dimensions from 0 (absent) to 3 (dominant): outdoors / nature; institutional places; home / domestic; travel / vehicles; other people; conversation; emotion; eventfulness; work / study; food / eating. The file was hashed before any EEG output was compared with it. A second rating of 22 reports by a different instance agreed within one point on 100% of scores and on "clearly present" (score ≥ 2) for 95%; "institutional places" was the least consistent dimension (86%).

Within person, the ten ratings predict scene coordinate 1 at r = 0.67 and coordinate 2 at r = 0.61 with a map fitted on other people. The strongest single rating on both is food / eating.

**"What was seen"** is the subset of six visible-content dimensions: outdoors, institutional places, home, travel / vehicles, other people, food. This subset was defined after per-dimension results on these people had been seen; §6 gives the correction.

**Text-only map.** The system's output on the two coordinates is turned into a ten-dimension content profile by a linear map from coordinates to ratings fitted, for each person, on the reports of the other 38 benchmark people (`text_map`). No EEG is involved in the map.

## 5. Endpoints (`dreamsystem/evaluate.py`)

Calibration is either **all the person's other reports** or **earlier reports only** (reports from nights before the scored ones; at least two). The scored nights' reports are never in their own calibration set.

- **Pair matching.** For two nights A and B: is `(output_A − output_B) · (report_A − report_B)` positive on the two coordinates? This is which-report-belongs-to-which-night.
- **Pair content profile.** The same output difference through the text-only map, against the difference between the two reports' annotations: is the dot product over dimensions positive? Reported on the six "seen" dimensions and on all ten. It measures the direction of the overall profile. It is not the share of single statements that are right (that is 55%).
- **Single night.** Is `output · (report − mean of the known reports)` positive on the two coordinates?
- **Calibration curve.** Pair matching with 2, 4 or 6 known reports drawn at random (20 draws) from the other nights, for the five people with at least eight nights.
- **Description-level test.** One statement per dimension and night ("clearly present" or not). The diary alone states "present" when the dimension was clearly present in more than half of the known reports; diary + EEG adds the standardised EEG part to the diary's log-odds. Counted against the night's annotation. Everything used for a night, including the scale that standardises its EEG part, comes from that night's own calibration reports. Release 0.1.0 standardised by other nights' outputs, whose calibration contained the scored night's report; a review found that changing a night's own label could change its own statement (29 of 522 and 3 of 330 perturbations). With the leak removed (0.1.1; a test now checks it) the result moves from 0.623 to 0.646 and from 0.673 to 0.670, and the conclusion is unchanged.

**Controls.** The EEG is reassigned among each person's own nights of the same sleep stage and session, by free shuffle or by circular shift in recorded order (zero shift allowed), and everything is recomputed, including the nuisance step. p is the share of control scores at or above the observed one.

## 6. Results

Observed scores are reproduced exactly by `reproduce.py`. The "Controls" column gives the mean control score (free shuffle / order shift), pooled over pairs or nights, and the p values come from the review runs recorded in the project ledger (§9: AUDIT 7 for earlier-only pair matching, by exact enumeration; AUDIT 10 for the content profile; AUDIT 9 for single nights), each with its own number of control draws. Rows marked "Run" or "Recomputed here" come from this package's 200 + 200 draws (`reproduced.json`). The package regenerates all control statistics with its own draws and without the selection corrections.

| Endpoint | Calibration | Observed | Controls | p (shuffle / shift) | Status |
|---|---|---|---|---|---|
| Pair matching | earlier only | 47 / 63 = 0.746 | 0.50 / 0.57–0.58 | ≈ .0003 / .004 (exact enumeration) | Reviewed |
| Pair matching | all other | 99.5 / 140 = 0.711 | 0.50 / 0.52–0.53 | .003 / .007 | Reviewed |
| Pair content profile, ten (the declared measure) | all other | 85.5 / 138 = 0.620 | 0.49 / 0.52 | .016 / .051 uncorrected; not significant after correction over the lines of that run | Reviewed twice |
| Pair content profile, seen | all other | 91.5 / 136 = 0.673; by people 0.603 | 0.49 / 0.52 | .0008 / .004 if the subset had been fixed in advance; **about .03 / .09** as the best of all 210 six-dimension subsets | Reviewed twice |
| Pair content profile, seen | earlier only | 37 / 61 = 0.607 | 0.50 / 0.54 | .06 / .19 | Not established |
| Pair content profile, ten | earlier only | 39 / 62 = 0.629 | 0.50 / 0.55 | .03 / .13 | Not established |
| Single night | earlier only | 40 / 61 = 0.656; by people 0.672 | 0.48 / 0.49 | .006 / .004 uncorrected; about .02–.08 within its measure family | Reviewed; exploratory |
| Single night | all other | 55 / 87 = 0.632; by people 0.652 | 0.50 / 0.52 | .010 / .035 | Run |
| Calibration curve | 2 / 4 / 6 reports | 0.564 / 0.633 / 0.661 (92 pairs, 5 people) | — | — | Recomputed here; the review obtained 0.564 / 0.645 / 0.685 with its own draws |
| Description-level, seen | all other | diary alone 0.747, diary + EEG 0.646; 21 statements became right, 74 wrong; EEG lowers accuracy in all 13 people | — | — | Negative |
| Description-level, seen | earlier only | 0.730 → 0.670; 23 right, 43 wrong | — | — | Negative |

What the reviews established about the positive rows:

- **No leakage.** The scored report enters only at scoring; scene coordinates and offset come from picture data; calibration excludes the scored nights.
- **Not drift, length or stage.** A time-only kernel in place of the EEG gives 0.49–0.54; drifting surrogate signals 0.47–0.51; report length as the target 0.49–0.51; the effect is present in REM and N2.
- **Who carries it.** Pair matching: five people supply 50 of the 63 earlier-only pairs; without the strongest person it is 0.706. Pair content profile: eight people above 0.5, two at 0.5, three below.
- **Not strictly prospective.** "Earlier reports only" restricts the reports. Person centring, scaling and the time regression inside the kernels use all of the person's recordings. With EEG processing restricted to nights up to the later of a pair, pair matching is 0.746–0.762; for single nights with past-only kernels it is 0.578 (not significant).
- **Not specific to the two coordinates.** The single-night result is equally present on the full report embedding with the two coordinates removed.
- **What the pair content profile is.** It adds nothing beyond pair matching: it is right on 79% of the pairs that matching gets right and 39% of those it gets wrong, and the part of the annotation difference not aligned with the two coordinates is at chance (0.50–0.53). It shows that the coordinate signal survives translation into annotated content (ceiling with the true coordinates: 0.75). The text-only map explains 44% of the food / eating rating and 23% of outdoors / nature, and 1–4% of the other eight; the largest stated change is food in 71% of pairs and outdoors in 29%, never another dimension. Without food: 0.547 / 0.540 (not significant). Food alone 0.679 of 84 pairs (p .012 / .031); institutional places 0.642 (p .046 / .094); outdoors 0.500; conversation 0.449; other people 0.465. N2 pairs 0.719 of 96, REM pairs 0.551 of 39. Four people hold 79 of the 136 pairs and score 0.734; the other nine 0.588; leave-one-person-out 0.633–0.697. Not report length (ratings with length removed 0.649 / 0.673; length as the only rating 0.539), not drift (night number in place of the EEG 0.43–0.48), not the map or the scaling. The direct readout of ratings without the coordinates is 0.580 / 0.559 (not significant).
- **Selection.** The ensemble was chosen among 121 on these people. Pair matching with all other reports, against the largest of the 121 ensembles in every control: p .010 / .065. Pair matching with earlier reports only (AUDIT 7), against the largest of the 24 ensembles plus the reference in every control: p .010 / .015; against the largest of all 4,005 single configurations p .115 / .31, while the observed largest beats every control's largest (p .005 / .005). No result here is a blind test.

## 7. Results from the wider project that are not reproduced here

| Result | Number | Status |
|---|---|---|
| Same frozen reader on a second dataset: one person, 72 nights with a morning report, 58-site cap; pair matching, earlier nights only | 747 / 1,246 = 0.600; p ≈ .02–.04 | Reviewed. In this person a single amplitude number reads 0.57 through the same machinery, so it is not shown that more than coarse EEG state is read there |
| Dream richness across people with no calibration: a model frozen on one lab, scored on four others | 0.612 on 482 pairs (p = .0006); against blind element counts 0.624 (p = .0014) | Declared in advance |
| Amount of EEG used, headband lab: last 30 s / 59 s / 118 s | 0.593 / 0.618 / 0.718 (all other reports) | Run, not reviewed |
| The recording has to include posterior electrodes and roughly 0.5–35 Hz: with frontal derivations only and 1–25 Hz the headband result falls to 0.525 / 0.472 | — | Run, not reviewed |

Negative results, stated because they bound the claims:

- One blind test on an outside dataset (18 people, 2–4 frontal and central channels, 1–25 Hz): 19 of 42 pairs, at chance.
- Individual recurring elements of a person's dreams (people, things, actions from an event parser) are not ranked above chance (0.52), and "who acted" is not recovered.
- A reader trained on other people's dreams does not read a new person with no reports of their own; fine-tuning the decoders on dream reports memorised the training people (14 variants).
- Readouts trained per content dimension on a person's own nights do not beat the diary on the description-level test either.
- More than two minutes of EEG did not help in the 72-night person.

## 8. Limits

Thirteen people; development data throughout; personal calibration required; comparative and directional outputs; annotations by AI raters under a ten-dimension rubric; the strongest comparative result uses later as well as earlier reports. A stand-alone description of a single dream that beats the sleeper's own diary has not been achieved.

## 9. Provenance

Every number above is recorded, with its script and output file, in the project ledger `results/exploration/dream_system_xmem_2026-11-12/RESULT.md` of the research repository. The inputs of this package are written by `scripts/build_release_inputs.py` from the frozen benchmark preparation; the reviews are the rows "AUDIT 7" (pair matching), "AUDIT 9" (single night), "AUDIT 10" (pair content profile) and the verification folders `pair_description_claim_audit_2026-11-15` and `n101_diary_size_claim_audit_2026-11-15`.
