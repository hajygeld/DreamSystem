# Can Dream System name one detail without seeing the report?

[Initial design](DREAM-SYSTEM-71-PROTOCOL.md) · [Revised design](DREAM-SYSTEM-74-PROTOCOL.md) · [Weight diagnostic](DREAM-SYSTEM-74-DIAGNOSTIC.md) · [Expected home results](data/checks.json)

Run `python run.py --events` from the bundle root. The command recomputes the home results from derived similarities and reruns the artificial mechanism checks. These exploratory models leave the original benchmark and its default reader unchanged.

## What was tested

Every query must produce one choice among outdoors, institutional setting, domestic setting, travel and food. A blinded rating of at least two on a zero-to-three scale counts as support. A report may support multiple options or none. An unsupported guess could reflect an unreported detail. The ratings cannot separate omission from contradiction. The broad category of other people enters the adjustment only.

The first reader pooled each earlier recording over time and sought sustained events in the query. The revised model keeps both timelines and scores all valid six- and twelve-second rectangles of similarity. It adjusts for the other rated fields, stage and time distance using the earlier diary. The two EEG inputs are native band powers over shared sensors and decoder features. The evidence weight is fixed. Several modelling choices changed together.

**Artificial checks.** In two simulations with a known strong repeated template the revised reader recovered 60/60 cues, versus medians of 32 and 38 after scrambling time. With no cue it scored 10/60. The initial reader had scored 13/60 on the first planted design. The simulations use artificial feature vectors. No natural dream is scored in those 60 trials.

## Home recordings, reproduced here

| Test | Supported choices out of 61 |
|---|---:|
| Always choose outdoors | 27 |
| Highest earlier personal mean rating | 26 |
| Revised event reader | 26 |

Only 48 of the 61 reports supported any available option. The revised reader changed four choices relative to the personal diary, correcting one and losing one. With 99 controls per type, the recorded one-sided p values were .82 for shuffling EEG records, .65 for shifting them and .64 for scrambling the timelines. Earlier reports are strictly personal. Upstream decoder scaling in this study could use later unlabelled EEG. This is separate from the morning replay.

**Why a larger weight cannot fix most errors.** The diary missed 22 reports where a choice could have been supported. We allowed a different positive multiplier on the entire EEG adjustment for each recording, with knowledge of the answer. We solved the linear inequalities for whether any supported choice could tie or beat all competitors. Even with this advantage, 14 of 22 were unreachable. The bound concerns that specific additive ranking. It does not apply to other representations of EEG. The diagnostic uses hidden answers solely for analysis.

## Wider development results, summary only

The six-study experiment included 276 queries from 50 participants, including the home subset. The first event reader scored 65/276. The revised reader and the strongest diary rule both scored 82/276. A second implementation exposed a choice separated by 5.6 × 10⁻¹⁷. Resolving differences up to 10⁻¹⁰ in field order changed the revised count to 81. The home count stayed at 26.

Of the 107 personal diary errors for which some supported alternative existed, 73 could not be corrected by any such positive weight. The remaining 87 diary misses had no supported alternative among the five choices. Only the home subset is distributed. Neither the full six-study results nor the initial event reader can be recomputed from this bundle.

## Data and provenance

`data/home_events.npz` contains only local LODE pair indices, derived six- and twelve-second comparison scores for the two inputs, 99 time scrambles, and assignment indices for observed, shuffled and shifted comparisons. Missing comparisons remain marked as missing. Individual EEG waveforms and original report text are absent. The same 87 frozen LODE rows supply the order, stage and six ordinal labels. The accompanying scripts start from these numerical similarities. Extraction of the original six-study cache remains outside this bundle.

Derived from [LODE, The Language of Dreams](https://doi.org/10.6084/m9.figshare.22147085.v1), by Valentina Elce, Damiana Bergamo, Giulia Avvenuti, Michele Bellesi and Giulio Bernardi under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Dream System computed similarity scores and ratings. Source authors did not conduct or endorse the analysis.
