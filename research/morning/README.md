# A separate reading for each morning

[Research note](morning-replay.pdf) · [Protocol](DREAM-SYSTEM-75-PROTOCOL.md) · [Case sheet](data/cases.csv) · [Exact distributions](data/exact.json)

The original analysis used earlier reports for the main pair test, while its EEG features could depend on recordings from later nights. Here each night is processed separately from the EDF onward. Two readings can be compared after both have been made.

## Study design

The five original decoders read each of the 87 LODE recordings separately. Channel scales come from that recording alone. Each prediction uses the 15 original views, with the early ensemble recomputed on the allowed history plus the current recording. We use the single-person centring rule, with no other participants' time slopes. Sleep stages were supplied. These changes were evaluated together.

For a pair the same diary and EEG history ends before the first test night. Neither test recording can enter the other reading. A later night may have different predictions when compared against different snapshots of its diary. Across the pair and single-night analyses there are 85 unique combinations of test recording and calibration history. All 85 were checked against the original reader and after masking unavailable inputs.

The original benchmark required at least two earlier reports. The single-person reader requires at least four recordings. One test recording therefore requires at least three earlier ones. The resulting 37 pairs comprise 38 distinct test nights from seven of the original 13 sleepers. The other 26 pairs lack enough history. Crediting each unavailable pair with half gives 41/63. The report assignment is determined by the sign of the dot product between the predicted difference in scene coordinates and the actual difference. Absolute margins under 10⁻¹² earn half credit.

| Endpoint | Original on the same cases | Separate readings | Sampled shuffle / shift p |
|---|---:|---:|---:|
| Assign both reports to nights | 31/37 | **28/37** | .005 / .015 |
| Content direction, ten fields | 25/37 | 20/37 | .315 / .510 |
| Content direction, six fields | 25/37 | 25/37 | .020 / .120 |
| Single-night direction | 32/48 | 26/48 | .210 / .200 |

Profiles use an other-person map and blinded ratings, with ties in the target omitted. The original preview's 62–67% comparison uses all other diary entries. Every row above uses earlier entries only. The controls in this table use 199 draws per type with a plus-one correction.

## Why the exact result matters

The outcome by sleeper was 7/8, 4/4, 0/1, 4/4, 7/9, 1/2 and 5/9. The average across sleepers is 67.3%. Dropping one sleeper at a time gives 72.4% to 82.1% when weighting by pairs. Treating the 37 pairs as independent coin tosses would ignore their shared nights.

For each person we assign their EEG rows within session and stage, including identity assignments. All of that person's pairs are rescored together. We convolve the resulting integer histograms across participants. Exact one-sided p values count assignments at least as successful as observed. Free shuffles yielded .00226 and circular order shifts yielded .01669. The full enumeration followed the sampled analysis. Historical selection and population generalization remain outside these tests.

## Reproduction

From the bundle root, run `python run.py` for the observed readings and recombination of the stored histograms. Use `python run.py --sampled --exact` to refit the relationships for every assignment. Everything needed for these commands is included.

For a fresh extraction, obtain [LODE](https://doi.org/10.6084/m9.figshare.22147085.v1) and place the original `Data.zip` and `Records.csv` together, preserving the original bytes. Follow the [raw prerequisites](../release/PIPELINE.md) for the decoder folder and position bank. Install the raw dependencies before running this optional command.

```sh
python -m pip install -r release/requirements-pipeline.txt
python run.py --lode /path/to/LODE --weights /path/to/decoders
```

This uses CUDA by default. Add `--device cpu` for CPU inference. This step reads EDFs from the ZIP in a temporary directory and checks the new features against the supplied bank before scoring them. Report targets and eligibility are taken from the frozen benchmark. The original `release/run_pipeline.py --condition earlier` restricts report history and still processes EEG jointly. It is a different operation from the isolated benchmark above.

## Inputs

- `data/bank.npz` contains independent numerical features for 87 records, the five decoder outputs per record and the original LODE row keys. Each early view is initially zero and is recomputed on the allowed records.
- `data/cases.csv` gives all attempted comparisons. The a and b columns index rows of the frozen dataset, with −1 for a missing second night. Unavailable rows have no independent score.
- `data/scores.json`, `data/exact.json` and `data/audit.json` contain summary results. `data/inputs.json` records the original input and research-source fingerprints. Package files are identified by the root SHA-256 manifest.
- These derived numerical features and comparisons use LODE, The Language of Dreams, by Valentina Elce, Damiana Bergamo, Giulia Avvenuti, Michele Bellesi and Giulio Bernardi, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [data card](../release/data/DATA_CARD.md) for the additional report sources used in the annotation map. The source authors did not conduct or endorse this analysis.
