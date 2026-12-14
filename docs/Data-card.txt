# Data card — `headband_v1.npz`

Derived numeric inputs for the 13 people / 87 recordings of the home-headband benchmark. Written by `scripts/build_release_inputs.py` of the research repository on 16 November 2026. The file contains **no EEG waveform and no report text**.

## Source and attribution

Derived from **LODE: The Language of Dreams**, by Valentina Elce, Damiana Bergamo, Giulia Avvenuti, Michele Bellesi and Giulio Bernardi (IMT School for Advanced Studies Lucca), distributed through the DREAM database (set 3): https://doi.org/10.6084/m9.figshare.22147085.v1, licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Home recordings with a five-electrode dry EEG headband; one dictated dream report per morning. **Changes made:** Dream System computed EEG features, report representations and content annotations from the source material; no original EEG or report text is included. The source authors did not produce or endorse this analysis.

`text_map` and `rating_sd` (and the all-people map in `pipeline_assets.npz`) were fitted on report representations and annotations of four DREAM datasets, all CC BY 4.0, with the same kind of changes:
- LODE (above);
- Zhang, J. and Wamsley, E. J. (2019), *EEG predictors of dreaming outside of REM sleep*, Psychophysiology 56(7), e13368; DREAM set 1: https://doi.org/10.6084/m9.figshare.22226692;
- Oudiette N1 data (Lacaux et al.), DREAM set 2: https://doi.org/10.6084/m9.figshare.22210684;
- Kumral et al. (2023), DREAM set 19: https://doi.org/10.60493/31mg4-mfq53.

None of their authors were involved in this work.

## Contents

| Array | Shape | Meaning |
|---|---|---|
| `x` | 87 × 3711 | Feature bank of the frozen reader for each recording (fifteen EEG views), before the nuisance step. Derived from the 118 seconds before the awakening. |
| `operator` | 87 × 87 | Nuisance operator: centring within person and removal of a night-number / clock slope fitted on the other people of the lab. |
| `views`, `view_order` | — | For each of the fifteen views, the column blocks of `x` that form its parts. |
| `person`, `person_id` | 87, 13 | Person index of each recording; dataset subject identifiers. |
| `sample_id` | 87 | Dataset recording identifiers. |
| `order` | 87 | Night number within the person's series. |
| `stage`, `state` | 87 | Sleep stage before the awakening; the kernel plane used for it. |
| `cell`, `order_key` | 87 | Person × stage × session cell and recorded order, used by the reassignment controls. |
| `pair_a`, `pair_b` | 140 | The scored pairs: two nights of one person in the same stage and session. |
| `coords` | 87 × 2 | The report on the two fixed scene coordinates. |
| `embedding` | 87 × 768 | The full report target (multilingual text embedding mapped to an image-embedding space, relative to a fixed offset). |
| `ratings`, `rating_dims` | 87 × 10 | Blinded AI annotations of each report, 0–3, and the names of the ten dimensions. |
| `text_map`, `rating_sd` | 13 × 2 × 10, 13 × 10 | For each person, the linear map from scene coordinates to ratings and the rating scale, both fitted on the reports of the other 38 benchmark people (LODE, Zhang, Lacaux and Kumral; the scored person is excluded from their own map). No EEG is involved. |

## Privacy

No original report text or EEG waveform is included. Derived representations retain information about their sources; no anonymisation or irrecoverability guarantee is made. Identifiers are those of the public dataset, so rows can be linked to the source records.

## Not included

The second dataset quoted in the README (one person, 72 nights) and an outside dataset used for one blind test are not redistributed. The outside dataset's reports are confidential by its authors' terms.
