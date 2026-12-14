# gpt2-mini

A from-scratch PyTorch implementation of GPT-2: pretraining, spam classification fine-tuning (head + last block and LoRA) and instruction fine-tuning (SFT). For learning purposes.

## Quick start

```bash
pip install -r requirements.txt
```

**Colab:** open [`gpt2_mini.ipynb`](gpt2_mini.ipynb) and run the cells (GPU runtime recommended).

**CLI:**

```bash
python -m pre_training.pre_training                                    # pretraining
python -m post_training.classification_finetuning.finetune             # spam classifier (head + last block)
python -m post_training.classification_finetuning.LoRA.LoRA_finetune   # spam classifier (LoRA)
python -m post_training.instruction_finetuning.finetune                # instruction fine-tuning (SFT)
python -m post_training.instruction_finetuning.evaluate                # LLM-as-a-judge scoring (.env)
```

Each run writes to `logs/<category>/<timestamp>_<run>/` (events + `config.json`).
Plots: `python -m pre_training.plot_metrics`, `...classification_finetuning.plot_metrics_classification`,
`...plot_metrics_lora`, `...instruction_finetuning.plot_metrics`.

## Layout

| Path | Contents |
|---|---|
| `model/` | GPT-2 architecture |
| `generator.py` | Sampling (temperature / top-k) |
| `pre_training/` | Pretraining loop + plots |
| `data_processing/` | Datasets, dataloaders, splits |
| `post_training/classification_finetuning/` | Spam classifier (full + `LoRA/`), plots |
| `post_training/instruction_finetuning/` | SFT, response generation, judge scoring |
| `run_utils.py` | Timestamped run dirs, `config.json`, `SummaryWriter` |

## Results

**1. Pretraining (from scratch)** — GPT-2 small on the English translation of
Hegel's *The Science of Logic* (full main text, ≈406K tokens), 10 epochs.
Train loss 10.76 → 1.66; val bottoms at 4.34 @ step 600 then rises to 4.80.

![pretraining](figures/pretraining/2026-12-14_163349_gpt2-small_ctx256_bs12_lr4e-4_warmup50/pretraining_curves.png)

**2. Spam classification — head + last block** — GPT-2 small (124M), 5 epochs:
85.0% train / 80.0% val accuracy (5-batch subset).

![classification](figures/classification/2026-12-14_122623_gpt2-small-124M-spam-bs8-lr5e-5-epochs5/classification_curves.png)

**3. Spam classification — LoRA** — rank 16, alpha 16, 2.67M trainable params;
baseline 51% / 45% → 95.0% / 92.5% accuracy.

![lora](figures/lora_classification/2026-12-14_123009_gpt2-small-124M-lora-r16-a16-spam-bs8-lr5e-5-epochs5/lora_curves.png)

**4. Instruction fine-tuning (SFT)** — GPT-2 medium (355M), 2 epochs, warmup +
cosine, grad clip 1.0: train loss 2.88 → 0.62, val 2.87 → 0.70 (still falling).

![sft](figures/instruction_finetuning/2026-12-14_181643_gpt2-medium_bs8_lr5e-5_epochs2/instruction_finetuning_curves.png)

## Artifacts

Weights and TensorBoard logs are on Hugging Face:
[**cannonbox/gpt2-mini**](https://huggingface.co/cannonbox/gpt2-mini)
(`parameters/` and `runs/`, matching local `parameters/` and `logs/`).

```bash
hf download cannonbox/gpt2-mini --include "runs/*" --local-dir ./hf_artifacts
```

Data and GPT-2 checkpoints download on demand into `data/` and `gpt2/`
(git-ignored); the pretraining text (`data/hegel_science_of_logic.txt`) is not included.

## Acknowledgements

- Based on [LLMs-from-scratch-CN](https://github.com/skindhu/Build-A-Large-Language-Model-CN/) by Sebastian Raschka (Apache-2.0). GPT-2 weights © OpenAI; SMS Spam Collection(UCI); instruction data from the book repo. 
