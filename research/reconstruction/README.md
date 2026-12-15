# Can EEG identify one detail from a dream?

[Initial study plan](DREAM-SYSTEM-71-PROTOCOL.md) · [Revised study plan](DREAM-SYSTEM-74-PROTOCOL.md) · [Weight calculation](DREAM-SYSTEM-74-DIAGNOSTIC.md) · [Expected home results](data/checks.json)

The reader chose one detail for each of 61 home recordings. It could choose an outdoor setting, an institutional setting, a domestic setting, travel or food. A choice counted as supported if a blinded annotator rated it at least 2 on a scale of 0 to 3. Several details could be supported at once. An unmentioned detail could have been absent or simply left out of the report.

| Rule | Supported choices |
|---|---:|
| Always choose outdoors | 27/61 |
| Choose the highest average rating in the earlier diary | 26/61 |
| Adjust the diary prediction with EEG | 26/61 |

The EEG changed four answers. It corrected one, spoiled one and made no difference to the score on the other two. Thirteen reports supported none of the five choices. The reader had to choose anyway.

## What the EEG reader looked for

The [main reader](../TECHNICAL_NOTE.md#3-model-architecture) reduces each recording to a set of features for comparing whole nights. Could a similar interval in an earlier recording help the reader recognize a brief event? This experiment compares short stretches of EEG and scores the reader’s choice of a single detail.

The first version averaged over each earlier recording. The revision kept the timing of both recordings and compared short intervals, looking for similar patterns lasting six or twelve seconds. It used band power from shared sensors and features from the neural decoders. The model adjusted for other rated fields, sleep stage and time between recordings. It used the rating for other people only in this adjustment.

Only earlier reports were available to the reader. Later EEG could enter the initial scaling of decoder features. The [separate morning analysis](../morning/README.md) used a different procedure.

The reader treats scores within 10⁻¹⁰ of the maximum as tied. It chooses the first tied field in the order listed above. The diary, EEG reader and controls all use that rule. Of 99 draws per control, 82 shuffles, 64 rotations and 63 scrambled timelines reached at least 26 supported choices. Including the observed result gives one-sided probabilities of .83, .65 and .64.

The original Zenodo code compared floating-point scores directly. Different numerical libraries could rank nearly identical scores differently. In the ninth shuffle, the tie rule changes the archived count from 25 to 26 and the shuffle probability from .82 to .83. The observed score stays at 26/61.

## Would giving EEG more weight help?

The diary missed 35 times. On 22 of those nights, at least one available choice had support. For each of those nights, a hindsight calculation used the true answer to choose the best possible positive multiplier for the reader’s EEG adjustment. A supported choice needed only to tie for first place.

On **14 of those 22 nights**, no multiplier could put a supported detail first. Changing the weight scales all five adjustments together. If a stronger rival benefits more, turning up the EEG contribution cannot reverse their order. This calculation applies to the particular scores used here.

## Tests with known events

In two simulations, artificial feature sequences contained a strong repeating pattern. The revised reader recovered 60/60 cues in each simulation. After scrambling time, the median counts fell to 32 and 38. With no cue, the score was 10/60. The first reader had scored 13/60 on the first design. These simulations test whether the method can find a known pattern when one is present.

## What the download reproduces

Run `python run.py --events` from the bundle root. It uses [derived home comparisons](data/home_events.npz) to check the revised reader, the controls and the calculation above. It also runs the artificial tests. See the [data card](../DATA_CARD.md) for inputs and source credits.

The wider study included 276 predictions from 50 people across six studies, including these home recordings. The first reader scored 65/276. The revised reader and the strongest diary rule both scored 82/276. A second implementation found two choices separated by just 5.6 × 10⁻¹⁷. Treating differences up to 10⁻¹⁰ as ties and choosing in field order changed the revised total to 81. The home score stayed at 26.

Across the six studies, 87 diary misses had no supported alternative. Of the remaining 107, the weighting calculation ruled out a correction for 73. The wider results and the initial reader are historical comparisons. The download contains the home subset and the revised reader.
