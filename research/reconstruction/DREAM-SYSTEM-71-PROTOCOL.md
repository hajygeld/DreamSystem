# Dream System 71–73 · sustained evidence for individual details

13 December 2026. Exploratory, recorded before scoring. Keep release 0.1.1
frozen and all research local. No new data collection, purchase or upload.

## Question

Can the system say one specific thing about a single report by finding a
short, sustained recurrence associated with that detail in earlier reports?
Module 68 computed one overall similarity between recordings before looking
at fields. This reader instead retains a trajectory of matches to every
earlier recording. It asks whether a particular detail predicts those
matches conditional on the others, and whether the resulting peaks last
longer than the same set of observations in random order.

## Decisions

Use exactly the 276 earlier-diary opportunities from module 68, including
all 61 LODE queries. No query report, gallery or later personal reports.
Choose one of the five established specific fields (outdoors, institutional,
domestic, travel, food) on every query, stable field order. Other people
is a nuisance field because it dominated 257/276 choices last cycle. Count
a success if the blinded annotation is >=2. A missing mention cannot establish
a contradiction. Do not remove queries without supported options. The
six-field test and two-detail co-occurrence from prior work stay on record.

Primary model uses both paths below and earlier ratings. Keep the ordering
of the earlier personal rating means as the prior. Use log odds of
(sum of earlier ratings / 3 + 0.5) / (number earlier + 1). Fit additive
adjustments with module 68's unit-penalty logistic ranker, standardized
only on training data, one total weight per informative recording.
Train on the five specific fields. No learned field intercept or intercept
update. Exclude the entire test study. Also fit a native-only path and a
decoder-only path. Neither can replace the primary after inspection.

Compare against all module 68 non-EEG choices on this task including every
fixed choice, recency, stage, frequency and fitted alternatives. Report gain
over the strongest rule separately overall and at home, with rescues,
losses, a 20,000-draw participant bootstrap reselecting the strongest
rule on every draw, and equal-participant change. Report the integrated
module 68 reference on the same queries. Require positive lower bounds and
both one-sided recording reassignment p values <= .05 in both populations
before a hardware follow-up. Report a temporal mechanism only if scrambling
the order of the query trajectories also damages performance at p <= .05.
No retuning of field sets, durations, chronology, selection or baselines.

## 71 · Two input paths

Use existing, processed 100 Hz EEG with the existing pre-arousal guard,
or the cached 101 Nights mapped segment ending two seconds before the
awakening. Use nonoverlapping two-second intervals backward from the end,
maximum 118 seconds. Maintain masks and gaps. Compute six log powers
(1–4, 4–8, 8–13, 13–16, 16–25, 25–40 Hz), omitting the last for SCAN.
Use within-recording robust normalization for each lead and band. Match
only common sensor derivations or original picks, keeping the stored
reference. Reject a channel interval with >10% artefact flags. The
101 Nights cache lacks a corresponding sample mask. Its source mapping
and prior denoising still apply. In parallel use the existing two-second
decoder bank on the same end-anchored grid, centred per recording. Its
upstream scaling can use unlabelled data from other nights. Neither
path establishes cortical specificity.

For each query interval and earlier recording take a soft maximum of
cosine similarity across its valid intervals (temperature set by the
pair's RMS cosine, log mean exp, clipped at six RMS). Standardize that
recurrence over valid query intervals for that comparison, clipping at
four SD. This gives a time course, not a single inter-night weight.

## 72 · Attribute and integrate

For each prefix regress recurrence jointly on the six earlier rating
fields scaled to 0–1, same stage and log recording-order distance,
all centred across the available history. Use ridge penalty one.
Normalize each field's coefficient vector over references with a
one-half L2 floor. Unidentifiable constant fields produce no evidence.
Require two usable earlier comparisons at each contributing time.
Calculate evidence for sustained activity over three and six consecutive
intervals, integrating over start times. Subtract the log moment expected
for the same marginal values under independent sampling with replacement.
Include both polarities, each path separately and the synchronous average
where both are present. No learned time or supervised peak selection.

## 73 · Falsification

Repeat the inference and supervised fit on the 99 shuffles and 99 order
shifts from module 68. Also rerun with 99 independent temporal permutations
of valid query bins, shared across details and paths and retaining gaps.
Resampling counts are development diagnostics. Audit isolated-prefix
agreement, perturb current and future answers, check a planted cue and a
content-free control. Use a separate sheet for all forced forecasts.
A failed primary leaves the existing release and default prediction unchanged.
