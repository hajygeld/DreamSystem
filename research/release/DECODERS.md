# Dream System decoders (version 0.1.1)

Five decoder checkpoints used by the raw-recording stage (`PIPELINE.md`). Place them as `<folder>/run_e84/best.pt`, `run_e127/best.pt`, `run_e84s1/best.pt`, `run_e84s2/best.pt`, `run_e84s3/best.pt` and pass `--weights <folder>`.

| Checkpoint | SHA-256 | Bytes |
|---|---|---|
| `run_e84/best.pt` | `509ce1f181ece33dda40271cd8c2518cca84b667a27f193b104effe6762bc3b6` | 1,580,696,274 |
| `run_e127/best.pt` | `a666cf29669bbdc23e81f2209fd0a625ac57cd657b39eea61ea390d2157a257d` | 1,581,485,694 |
| `run_e84s1/best.pt` | `9fbc5caf4382079fcf49642cdabe7b5bf241c3ed1c43af285b5235a149bf834a` | 1,581,485,694 |
| `run_e84s2/best.pt` | `52d213749d37a5b6309db0c287b7cbea8a6fab6b33fb7b1f66fd931c8cd8e316` | 1,581,485,694 |
| `run_e84s3/best.pt` | `288067d81b0a76f8414d844d08b7cbea5abc3d0287f7d6a1c082065ca8f59750` | 1,581,485,694 |

## Licence and modification notice

**These checkpoints are Derivative Models of REVE and are subject to the REVE Responsible Use License** (`REVE-LICENSE.md`, IMT Atlantique), including its use restrictions in section 3. They are modified from REVE and are not an official REVE model; the REVE authors have not produced, validated or endorsed them.

- **Original model:** REVE-large (`brain-bzh/reve-large` on Hugging Face; project page https://brain-bzh.github.io/reve/), file `model.safetensors`, SHA-256 `f519428404aab27f7db816722c7fb8c73d08daf10986c9c21b0066be9e93bb31`.
- **Modifications:** the top eight transformer layers and the attention-pooling query token were fine-tuned, and a projection head was added that maps the pooled 2-second EEG representation to a 768-dimensional CLIP ViT-L/14 image-embedding space. Training used EEG recorded during picture viewing, mental imagery (including paired perception and imagination recordings) and cued sleep, with image-embedding targets. Dream and waking-thought reports were in the training mixture but their loss produced gradients only in a small low-rank adapter on the head's output: no report gradient flowed into the shared pathway. Because all gradients were clipped jointly to one norm, report batches could still change the size of shared-pathway updates indirectly. Checkpoint selection ignored reports. Dream System switches the adapter off and uses only the shared pathway. `run_e84` and `run_e84s1`–`s3` are seeds 0–3 of one recipe; `run_e127` is the same recipe trained with each person's signals divided by their typical per-channel amplitude.

Dream System's own terms (`LICENSE.md`) apply in addition to the REVE licence, including the citation requirement (`CITATION.cff`).
