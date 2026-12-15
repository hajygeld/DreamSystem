# Working from the EEG recordings

Run commands from the folder containing `run.py`. If you want to check the reported scores, start with `python run.py`. The numerical features in the download are enough for that. The following steps are for researchers who want to extract features again or try the reader with their own recordings.

## Where the neural networks run

The [model architecture](TECHNICAL_NOTE.md#3-model-architecture) describes two paths through the software. Five fine-tuned REVE-large models turn EEG windows into features. M-CLIP encodes the reports you provide. The reader then uses the earlier recordings and reports to personalize its predictions without updating the neural weights.

Both LODE rebuilds below rerun the EEG models and reuse the supplied report targets. The new-sleeper command also encodes the supplied reports. If you only want to inspect the weights for a benchmark pair, `python trace_pair.py 8` uses the stored features and requires only NumPy.

## Files you will need

The raw EEG pipeline uses **five decoder checkpoints**. Download `DreamSystem-decoders-0.1.1.zip` (7.9 GB) from [Dream System on Zenodo](https://doi.org/10.5281/zenodo.25223908). Extract the archive and point `--weights` to the folder that contains the five `run_*` folders. The example below calls that folder `decoders/`. The [decoder inventory](release/DECODERS.md) describes the training and [decoders.json](release/data/decoders.json) lists the expected hashes.

```text
decoders/
  run_e84/best.pt
  run_e127/best.pt
  run_e84s1/best.pt
  run_e84s2/best.pt
  run_e84s3/best.pt
```

Install the extra dependencies with `python -m pip install -r release/requirements-pipeline.txt`. Use a CUDA GPU if available. The commands also accept `--device cpu`. The recording pipeline needs the REVE electrode positions, and encoding new reports needs M-CLIP. The first use can require a network connection to fetch these files. Review the [decoder terms](REVE-LICENSE.md) before working with participant data.

The [MIT License](LICENSE.md) covers the Dream System software. The REVE model terms still apply to the weights and configuration, including their acceptance and use restrictions. Obtain informed consent before interpreting another person's recordings.

## Two ways to check the LODE recordings

Download the original `Records.csv` and `Data.zip` from [LODE](https://doi.org/10.6084/m9.figshare.22147085.v1) into the same directory. Keep the original archive for the separate readings. For the original benchmark, also extract it so that `Data/PSG/` is next to `Records.csv`.

**Original benchmark.** The checker reads the unpacked EDF files, compares each reconstructed feature view with the benchmark bank and verifies the endpoint counts. It uses the stored report targets.

```sh
python release/check_lode.py --lode /path/to/LODE --weights /path/to/decoders --out lode-check.json
```

**Separate morning readings.** This check verifies the source files and reads each recording from `Data.zip` in isolation. It compares the new features with the separate bank before scoring. As in the original benchmark, it uses the supplied sleep stages and report targets.

```sh
python run.py --lode /path/to/LODE --weights /path/to/decoders
```

The [recording experiments](experiments/README.md) start from their own feature matrices. Neither raw check rebuilds those alternative matrices.

## A new sleeper

Use a separate directory for each person. Each EDF file must end at the awakening. Supply the stage before waking and a night number in chronological order. The report column accepts text or a path to a UTF-8 text file. Leave it blank for a night you want the reader to predict. Use `none` for an awakening without a dream, which contributes only to the amplitude estimate.

```csv
edf,night,stage,report
01.edf,1,N2,01.txt
02.edf,2,REM,02.txt
03.edf,3,N2,03.txt
04.edf,4,N2,
```

Save the table as `nights.csv` next to the recordings. This example uses four usable recordings and three earlier reports. At least four usable recordings are required, with at least two eligible reports for each prediction.

```sh
python release/run_pipeline.py nights.csv --weights /path/to/decoders --condition earlier
```

The default is to use all other reports. The `earlier` option restricts the diary, while EEG processing still uses the series together. This runner centers features within the person. The original benchmark also removed time trends estimated from other participants. Centering alone gave 46/63 with earlier reports and 95/140 with all other reports on the benchmark. See the [pipeline reference](release/PIPELINE.md) for channel exclusions, reference and mains frequency settings.

The program writes `reading.json` and caches features in `features.npz` beside the table. Keep both private. Read the output as an estimate of how a dream differed from the person’s usual reports. In the home study, the diary alone did as well as the experimental EEG reader when each had to name one detail.
