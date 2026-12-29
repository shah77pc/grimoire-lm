# Grimoire

Grimoire compares byte-level next-token model variants in PyTorch. It implements causal attention and a pure-PyTorch diagonal state-space mixer, each as either distinct blocks or a shared block run repeatedly with learned depth embeddings.

## Architecture

| Variant | Mixer | Block parameters |
| --- | --- | --- |
| `dense_attn` | Causal scaled dot-product attention | A distinct block at each depth |
| `dense_ssm` | Selective diagonal state-space recurrence | A distinct block at each depth |
| `looped_attn` | Causal scaled dot-product attention | One block reused across depths |
| `looped_ssm` | Selective diagonal state-space recurrence | One block reused across depths |

The shared-block variants add a learned embedding for each iteration so the reused block receives depth information. Each block has layer normalization, its mixer, an MLP, and residual paths. Input and output token embeddings share weights. Text is encoded as UTF-8 bytes, giving a 256-token vocabulary without an external tokenizer.

The diagonal state-space mixer computes its recurrence with a Python loop over sequence positions, making its state update easy to inspect and usable on CPU.

## Features

- Entry-level corpus deduplication and seeded train/validation split.
- Byte-level batches for next-token prediction.
- Training loop with AdamW, gradient clipping, learning-rate warmup/decay, validation bits per byte, and checkpoint output.
- Sampling with temperature and top-k filtering.
- Smoke tests for forward/backward passes in all four variants and for shared block parameters.

## Run

Python 3.11+ and PyTorch are required. Install `pytest` to run the tests. A CUDA device is optional; the scripts select CUDA when PyTorch reports it available, otherwise CPU. Provide your own UTF-8 text file, with entries separated by blank lines. Each entry is deduplicated before splitting.

```sh
python -m pytest -q -p no:cacheprovider tests
python train.py --data path/to/your_corpus.txt --variant looped_attn --steps 300
python train.py --data path/to/your_corpus.txt --variant dense_attn --steps 300
python gen.py --ckpt runs/dense_attn/best.pt --prompt "Title: "
```

`train.py` accepts the four variants above and writes logs and checkpoints under `runs/` by default. `gen.py` loads dense attention checkpoints; its dimension, layer, head, and context flags must match the checkpoint.

## Tests

The smoke tests check a forward and backward pass with finite loss for each variant and verify that the looped model shares block parameters. Run them with `python -m pytest -q -p no:cacheprovider tests`.

## Contents

| Path | Purpose |
| --- | --- |
| `grimoire/model.py` | Model variants, forward pass, and sampling |
| `grimoire/data.py` | Text entry loading, splitting, and byte encoding |
| `train.py` | Training loop and validation logging |
| `gen.py` | Dense attention checkpoint sampling |
| `tests/test_smoke.py` | Forward/backward and weight-sharing checks |

## Source package

The repository contains implementation source and tests. Supply your own corpus to run training. The validation split is entry based, and the state-space implementation uses a sequential Python scan.
