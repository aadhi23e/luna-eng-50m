# Luna English 50M

An experimental English-language decoder-only Transformer language model, designed and trained from scratch using PyTorch.

## Overview

Luna English 50M is a compact causal language model intended to learn general English language patterns and develop conversational capabilities through supervised fine-tuning.

The project focuses on:

- Training a language model from randomly initialized weights.
- Building a byte-level BPE tokenizer.
- Implementing a decoder-only Transformer.
- Efficient training on two NVIDIA T4 GPUs.
- Building reproducible data preparation and training pipelines.
- Evaluating the pretrained model before and after supervised fine-tuning.

**This is an experimental research and engineering project.** The model's capabilities will depend on the quality, quantity, and diversity of its training data and the training budget.

## Architecture

| Component | Configuration |
|---|---|
| Architecture | Decoder-only Transformer |
| Parameters | 46,150,144 |
| Vocabulary size | 16,384 |
| Tokenizer | Byte-level BPE |
| Context length | 1,024 |
| Transformer layers | 12 |
| Hidden dimension | 512 |
| Attention heads | 8 |
| Head dimension | 64 |
| FFN dimension | 2,048 |
| Attention | PyTorch SDPA |
| Activation | GELU |
| Normalization | Pre-RMSNorm |
| Positional encoding | RoPE |
| Embeddings | Tied |
| Linear biases | Disabled |

## Training Hardware

Target hardware:

- 2 × NVIDIA T4 GPUs
- 16 GB GPU memory per device
- PyTorch
- CUDA
- DistributedDataParallel (DDP)
- FP16 mixed-precision training

The model will be replicated on each GPU using DDP. The two GPU memory spaces are not combined into one 32 GB memory pool.

## Project Structure

```text
luna-eng-50m/
├── configs/
├── docs/
├── notebooks/
├── scripts/
├── src/
│   └── luna_eng_50m/
│       ├── model/
│       ├── tokenizer/
│       ├── data/
│       ├── training/
│       └── evaluation/
├── tests/
├── artifacts/
├── checkpoints/
└── logs/
```

## Development Setup

Requires Python 3.14 or a compatible Python version supported by the selected PyTorch build.

```bash
uv venv --python 3.14
source .venv/bin/activate
uv sync --extra dev
```

## Verify the Model

Calculate the model's parameter count:

```bash
python scripts/count_parameters.py
```

Run unit tests:

```bash
pytest -v
```

Run linting:

```bash
ruff check .
```

## Training Roadmap

- [x] Finalize model architecture.
- [x] Implement initial Transformer components.
- [x] Implement parameter-count verification.
- [ ] Build and validate byte-level BPE tokenizer.
- [ ] Prepare and document pretraining datasets.
- [ ] Implement tokenization and binary dataset shards.
- [ ] Benchmark GPU memory and throughput.
- [ ] Implement DDP pretraining.
- [ ] Train and evaluate the base model.
- [ ] Prepare conversational supervised fine-tuning data.
- [ ] Fine-tune the model for chat.
- [ ] Publish model weights, tokenizer, inference code, and model card.

## License

MIT License. See [LICENSE](LICENSE).