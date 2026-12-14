# From a headband recording to a reading

The reproduction in `README.md` starts from the shipped feature bank. This stage starts one step earlier, from the EEG files and the dream reports, so that new recordings can be read and the shipped inputs can be rebuilt from the public data.

## What it needs

- Python 3.10 or later and `pip install -r requirements-pipeline.txt` (PyTorch, braindecode, MNE, SciPy, transformers).
- A CUDA GPU is strongly recommended (the 87 benchmark recordings take about two minutes on one consumer GPU); `--device cpu` works but is slow.
- **The five decoder checkpoints** (about 1.5 GB each, 7.5 GB in all): `DreamSystem-decoders-0.1.1.zip` at https://doi.org/[DOI ASSIGNED ON DEPOSIT] (see `DECODERS.md`). Unpacked, they sit in one folder as `run_e84/best.pt`, `run_e127/best.pt`, `run_e84s1/best.pt`, `run_e84s2/best.pt`, `run_e84s3/best.pt`. They are not in this folder because of their size; their SHA-256 are in `data/decoders.json`, and the pipeline refuses other checkpoints unless `--allow-other-weights` is given (the hashes are computed once and remembered in a small note beside the weights). They are fine-tuned from REVE (IMT Atlantique) and are distributed under the REVE Responsible Use License (`REVE-LICENSE.md`), whose terms travel with them: they are a modified version of REVE-large, not an official REVE release, and §3.2(c) of that licence requires a valid research basis and informed consent before inferring a person's mental state.
- The text encoder M-CLIP (XLM-RoBERTa large mapped to CLIP ViT-L/14), about 2.2 GB, and the REVE electrode-position bank (60 kB, from `brain-bzh/reve-positions`), both fetched from Hugging Face on first use. The position bank is checked against the SHA-256 of the file the results were computed with.

## Steps (identical to the research pipeline up to the feature bank; the nuisance step of the reading differs, see 4)

1. **Recording** (`dreamsystem/pipeline/recording.py`). EDF → microvolts from the header units → listed bad channels dropped → EEG channels with a known electrode position (bipolar derivations sit at the midpoint of their two electrodes) → artefact indicators → mains notch, 100 Hz, 0.5–45 Hz → trimmed to whole seconds ending at the awakening. A recording with fewer than 10 usable seconds in its last 20 s is excluded, as in the research ingestion. The arousal at waking is estimated from the signal, and the segment is up to 118 s ending 2 s before it.
2. **Decoders** (`extract.py`). Each person's signals are divided by that person's typical amplitude per channel (median over all their usable recordings; no report is used), cut into 2-s windows, and read by the five frozen decoders; their outputs give the fifteen views of the feature bank.
3. **Reports** (`text.py`). Each known report is embedded in its original language with M-CLIP, mapped by a fixed bridge into an image-embedding space, and projected on the two fixed scene coordinates. Give the dream account only (the benchmark used dream-only spans of the reports).
4. **Reading** (`dreamsystem/reading.py`, NumPy only). The nuisance step, the frozen kernels and calibration rules, and the outputs below. **The nuisance step is not the benchmark's.** The benchmark centred each person's features and also removed a slope on night number and clock time fitted on the other people of the same lab. A new person read with `run_pipeline.py` has no lab-mates, so the runner applies person centring only (`reading.residualise` can take lab-mates when they exist). On the benchmark itself, centring only gives 46 / 63 pairs with earlier reports (benchmark 47 / 63) and 95 / 140 with all other reports (benchmark 99.5 / 140); single nights 41 / 61 and 55 / 87 (benchmark 40 / 61 and 55 / 87). The published numbers are the benchmark's.

The modules whose names start with an underscore are copied unchanged from the research code by its build script; they are not edited by hand.

## Checking it against the public data

```
python check_lode.py --lode <folder with Records.csv and the unpacked Data.zip of DREAM set 3> --weights <decoder folder>
```

This rebuilds the shipped feature bank from the LODE EDF files and exits with status 1 unless every view is within 10⁻⁴ (relative) of the shipped bank and every endpoint count is identical; a different GPU or library version can move bfloat16 results slightly, and the output says which check failed. On 16 November 2026 the rebuilt bank equalled the shipped one to within 9 × 10⁻¹⁶ in every view (row cosine 1.000000), the same 2 recordings were excluded as in the research ingestion, and every endpoint came out identical (47 / 63, 99.5 / 140, …). The report stage, run on the dream-only spans of the 87 reports, reproduced the shipped report targets to within 1.5 × 10⁻⁸.

## Reading your own nights

Write a table with one row per awakening:

```
edf,night,stage,report,bad_channels
night01.edf,1,REM,"I was walking along a beach with my sister ...",
night02.edf,2,N2,reports/night02.txt,
night03.edf,3,REM,,4 6
...
```

- `edf`: the recording, ending at the awakening (at least 30 s of clean signal before it).
- `night`: night number in recording order. `stage`: N1, N2, N3, REM or W.
- `report`: the dream report, or a `.txt` file with it. **Leave it empty for a night you want read.** Write `none` for an awakening without a dream: it is used only for the person's typical amplitude, which the research pipeline took over all of a person's awakenings.
- `bad_channels`: optional, 1-based positions of EEG channels to drop.

```
python run_pipeline.py nights.csv --weights <decoder folder>
```

At least four usable recordings are needed, and each night to be read needs at least two other nights with a report. Matching improved with more known reports (56% → 63% → 66% with 2 / 4 / 6 in the benchmark).

For every night without a report, the output gives the direction in which that dream departed from the person's other dreams, as the two scene coordinates and as a ten-rating content profile (for example "more food / eating, less outdoors / nature"). It also scores the system on the person's own nights with reports, each read as if its report were unknown: which of two nights a report belongs to, and the direction of single nights. Everything is written to `reading.json`; the decoder features are cached in `features.npz`, keyed on the content of every recording file, the channel and processing settings and the decoders' SHA-256, so a rerun with new or changed reports needs no GPU (about 20 s, mostly loading the text encoder) and any other change recomputes them.

**What the output is.** It is comparative: it says how a dream differed from the person's other dreams. In the benchmark the overall direction of a single night was right about two times in three and matching was right three times in four. Single statements were right 55% of the time and did not beat the person's diary alone. Headband derivations keep their recorded reference; for a scalp cap pass `--average-reference`. Mains frequency is set with `--line-freq` (50 or 60).
