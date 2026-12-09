# gpt2-mini

A from-scratch PyTorch implementation of GPT-2.

The goal is personal learning: implement every component without a high-level
LLM library, and run small experiments on a single machine.

## What's included

| Path | Contents |
|---|---|
| `model/` | GPT-2 architecture: multi-head attention, feed-forward, LayerNorm, transformer blocks |
| `generator.py` | Text generation with temperature / top-k sampling |
| `config.py` | Model configs, device, project paths (`data/`, `logs/`, `parameters/`) |
| `pre_training/` | Pretraining loop, loss/eval helpers, checkpoint saving |
| `data_processing/` | Datasets and dataloaders: pretraining windows, SMS spam data, train/val/test split |
| `post_training/classification_finetuning/` | Fine-tune GPT-2 as a spam classifier; accuracy evaluation |
| `post_training/instruction_finetuning/` | Instruction fine-tuning, response generation, LLM-as-a-judge scoring |
| `post_training/gpt_weights_download.py`, `load_gpt_weights.py` | Download OpenAI GPT-2 TF checkpoints and load them into the PyTorch model |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # or conda
pip install -r requirements.txt
```

Data and pretrained GPT-2 checkpoints are downloaded on demand into `data/` and
`gpt2/` (both git-ignored). The judge used for evaluation needs an
OpenAI-compatible endpoint:

```bash
cp .env.sample .env   # then fill in JUDGE_BASE_URL / JUDGE_API_KEY / JUDGE_MODEL
```

## Running

```bash
# quick sanity check: untrained GPT-2 sampling
python main.py

# instruction fine-tuning (GPT-2 medium, 355M)
python -m post_training.instruction_finetuning.finetune

# generate test responses and score them with an LLM judge
python -m post_training.instruction_finetuning.evaluate

# spam classification fine-tuning
python -m post_training.classification_finetuning.finetune
```

Outputs:

- `parameters/*.pth` — fine-tuned weights (instruction checkpoint includes its model config)
- `logs/` — TensorBoard runs (`tensorboard --logdir logs`)
- `data/*.json` — downloaded instruction data and the saved test split

Evaluation and training are decoupled: `evaluate.py` loads the checkpoint and the
test split produced by `finetune.py`, so scoring never re-runs training.

## Notes

- Developed and tested on CPU plus a single free GPU session; runs are
  deliberately small, and no weights or data are committed.
- `pre_training/pre_training.py` is the original pretraining entry point and
  still imports the old `GPT_CONFIG_124M` config; update it before reuse.
- The judge step requires network access and an API key; training does not.

## Acknowledgements

- Based on [LLMs-from-scratch-CN](https://github.com/skindhu/Build-A-Large-Language-Model-CN/) by
  Sebastian Raschka (Apache-2.0); the GPT-2 checkpoint download code is adapted
  from that repository.
- GPT-2 weights © OpenAI; SMS Spam Collection from the UCI ML Repository;
  instruction data from the book's repository. Check their licences before
  redistributing.
- This repository is for learning purposes.
