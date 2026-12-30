# Grimoire

Grimoire is a research experiment I started to compare byte-level next-token model variants in PyTorch. I implemented causal attention and a pure-PyTorch diagonal state-space mixer, each as either distinct blocks or a shared block run repeatedly with learned depth embeddings.

## Architecture

| Variant | Mixer | Block parameters |
| --- | --- | --- |
| `dense_attn` | Causal scaled dot-product attention | A distinct block at each depth |
| `dense_ssm` | Selective diagonal state-space recurrence | A distinct block at each depth |
| `looped_attn` | Causal scaled dot-product attention | One block reused across depths |
| `looped_ssm` | Selective diagonal state-space recurrence | One block reused across depths |

For my shared-block variants, I add a learned embedding at each iteration so the reused block receives depth information. I use layer normalization, a mixer, an MLP, and residual paths in each block, and share weights between the input and output token embeddings. I encode text as UTF-8 bytes, giving a 256-token vocabulary without an external tokenizer.

I compute the diagonal state-space mixer's recurrence with a Python loop over sequence positions, making its state update easy to inspect and usable on CPU.

## Features

- I deduplicate corpus entries and use a seeded train/validation split.
- I form byte-level batches for next-token prediction.
- I use AdamW, gradient clipping, learning-rate warmup/decay, validation bits per byte, and checkpoint output in the training loop.
- I support sampling with temperature and top-k filtering.
- I included smoke tests for forward/backward passes in all four variants and for shared block parameters.

## Run

My experiments require Python 3.11+ and PyTorch. Install `pytest` to run the tests. I made CUDA optional: the scripts select CUDA when PyTorch reports it available, otherwise CPU. Provide your own UTF-8 text file, with entries separated by blank lines. I deduplicate each entry before splitting.

```sh
python -m pytest -q -p no:cacheprovider tests
python train.py --data path/to/your_corpus.txt --variant looped_attn --steps 300
python train.py --data path/to/your_corpus.txt --variant dense_attn --steps 300
python gen.py --ckpt runs/dense_attn/best.pt --prompt "Title: "
```

I use `train.py` to accept the four variants above and write logs and checkpoints under `runs/` by default. My `gen.py` loads dense attention checkpoints; its dimension, layer, head, and context flags must match the checkpoint.

## Tests

My smoke tests check a forward and backward pass with finite loss for each variant and verify that the looped model shares block parameters. Run them with `python -m pytest -q -p no:cacheprovider tests`.

The two smoke tests use synthetic token tensors and do not require a corpus, checkpoint, or GPU. Both passed on CPU with Python 3.12.13, PyTorch 2.8.0+cpu, and pytest 9.2.0 in a clean checkout. These checks exercise implementation behavior, not trained model quality or comparative performance.

## Contents

| Path | Purpose |
| --- | --- |
| `grimoire/model.py` | Model variants, forward pass, and sampling |
| `grimoire/data.py` | Text entry loading, splitting, and byte encoding |
| `train.py` | Training loop and validation logging |
| `gen.py` | Dense attention checkpoint sampling |
| `tests/test_smoke.py` | Forward/backward and weight-sharing checks |

## Source package

I included implementation source and tests in this repository. Supply your own corpus to run training. I use an entry-based validation split and a sequential Python scan in the state-space implementation.
