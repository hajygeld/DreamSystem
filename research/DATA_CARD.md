# Data used in the Dream System studies

The home study covers **87 recordings from 13 people**. The same recordings appear in several analyses. You can trace a night from the original benchmark through the separate readings, detail forecasts and recording comparisons using the row numbers in the benchmark bank. The other studies supply summary statistics and fitted coefficients.

## What is in the download?

| File | Contents |
|---|---|
| [Benchmark bank](release/data/headband_v1.npz) | Fifteen EEG representations, report embeddings, two scene coordinates, ten report ratings, calibration maps and the 140 possible comparisons. The [array dictionary](release/data/DATA_CARD.md) gives shapes and units. |
| [Pipeline assets](release/data/pipeline_assets.npz) | Fixed projections and calibration information for the optional recording pipeline. |
| [Separate readings](morning/data/bank.npz) | Features computed from each recording in isolation, including outputs used to recompute the combined prediction for each allowed history. |
| [Case sheet](morning/data/cases.csv) | Original and separate scores for each comparison and each single night. Row indices start at zero. A second index of −1 denotes a single night. |
| [Adapter split](morning/data/adapter_split.csv) | Counts of training, held-out and excluded recordings for each sleeper in the report adapter task. Participant indices start at zero, as in the case sheet. |
| [Detail forecasts](reconstruction/data/home_events.npz) | Similarities between short intervals of the home recordings, indices for recording reassignments and results of scrambling the order of intervals. |
| [Recording comparisons](experiments/data/recordings.npz) | Sixteen feature matrices, three sets of row indices and three matrices for centering and time correction. The full set has 87 recordings. The frontal and posterior subsets have 80 and 74. |
| [Other studies](experiments/README.md) | Counts and distributions for the richness, 101 Nights and SCAN checks. Readers can verify the calculations described there. The individual records needed to refit those studies are absent. |

The interactive viewer displays derived scores, sleep stages, night numbers and ratings. The pair explorer also shows the signed weights for each earlier report, the predicted changes along two scene coordinates, the difference between the two withheld reports’ coordinates and the final score. These quantities are computed from the benchmark and separate-reading banks. Sleeper numbers run from 1 to 13 in both viewers. They correspond to the order of the public study identifiers in the benchmark bank.

## Reports and privacy

The files contain no EEG waveforms or verbatim dream transcripts. Public study identifiers remain in the numerical data, so a row can be linked to a source record. Embeddings and annotations retain information about what someone reported. Treat the data accordingly.

A blinded AI annotator rated the reports from 0 to 3 on ten dimensions. The [annotation section](release/TECHNICAL_NOTE.md#4-blinded-annotations) describes the task. The supplied ratings remain fixed when you run the checks. The mapping from scene coordinates to ratings excludes the person being scored. The optional pipeline uses a separate map for new sleepers.

## Sources and changes

The home recordings and reports come from [LODE, The Language of Dreams](https://doi.org/10.6084/m9.figshare.22147085.v1) by Valentina Elce, Damiana Bergamo, Giulia Avvenuti, Michele Bellesi and Giulio Bernardi. Dream System computed EEG features, report representations, annotations, comparisons and controls from those records.

The maps relating coordinates to content ratings also draw on [Zhang and Wamsley](https://doi.org/10.6084/m9.figshare.22226692), the [Oudiette N1 study by Lacaux and colleagues](https://doi.org/10.6084/m9.figshare.22210684) and [Kumral and colleagues](https://doi.org/10.60493/31mg4-mfq53). The four datasets are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original researchers did not conduct or endorse this analysis.

The [MIT License](LICENSE.md) covers the author's Dream System code and documentation. The [REVE license](REVE-LICENSE.md) governs the decoder weights and model configuration. The data sources above retain their own attribution terms.
