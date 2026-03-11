# LLaMA 3.2 Vision SFT for VQA

Fine-tune **Meta LLaMA 3.2-11B Vision** on Visual Question Answering (VQA) datasets using Supervised Fine-Tuning (SFT) with LoRA / QLoRA adapters and optional DeepSpeed ZeRO acceleration.

---

## Features

- **LoRA & QLoRA** — parameter-efficient fine-tuning with `peft`; supports `none` / `8bit` / `4bit` quantization via `bitsandbytes`
- **DeepSpeed ZeRO Stage 1 / 2 / 3** — multi-GPU distributed training with optional CPU/NVMe offloading
- **Flexible data formats** — JSONL, Parquet files, Parquet directories, and wildcard glob patterns
- **Multiple prompt styles** — `qa`, `mcq` (multiple-choice), `ocr`; easily extensible in `src/prompting.py`
- **Evaluation metrics** — exact match and VQA soft accuracy with standard answer normalization
- **YAML-driven configs** — all training and evaluation hyper-parameters live in `configs/`

---

## Project Structure

```
.
├── train.py                  # SFT training entry-point
├── eval.py                   # Distributed evaluation entry-point
├── infer.py                  # Single-image / batch inference
├── visualize_vqa.py          # HTML visualization of Parquet VQA samples
├── configs/
│   ├── sft_lora.yaml                    # LoRA SFT (single GPU / DDP)
│   ├── sft_qlora_4bit.yaml              # QLoRA 4-bit (single GPU)
│   ├── sft_lora_deepspeed_stage1.yaml   # LoRA + DeepSpeed ZeRO-1
│   ├── sft_lora_deepspeed_stage2.yaml   # LoRA + DeepSpeed ZeRO-2
│   ├── sft_lora_deepspeed_stage3.yaml   # LoRA + DeepSpeed ZeRO-3
│   ├── eval.yaml                        # Evaluation config
│   └── TRAINING_MODES.md                # Guide: when to use which config
├── scripts/
│   └── prepare_data.py       # Clean and validate a raw VQA JSONL dataset
└── src/
    ├── data.py               # VQADataset (JSONL / Parquet)
    ├── collator.py           # Data collator for multimodal inputs
    ├── prompting.py          # Chat message builder
    ├── metrics.py            # Exact match & VQA soft accuracy
    └── utils.py              # Seed, directory helpers
```

---

## Requirements

```
torch >= 2.1
transformers >= 4.45
peft >= 0.12
accelerate >= 0.30
deepspeed >= 0.14       # optional, for DeepSpeed configs
bitsandbytes >= 0.43    # optional, for 4-bit / 8-bit QLoRA
datasets
Pillow
tqdm
PyYAML
safetensors
```

Install everything at once:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install transformers peft accelerate deepspeed bitsandbytes \
            datasets Pillow tqdm PyYAML safetensors
```

---

## Data Format

### JSONL (recommended)

Each line is a JSON object with the following fields:

```json
{"image": "path/to/image.jpg", "question": "What color is the car?", "answer": "red"}
```

`image` can be an absolute path or a path relative to `--images_root`.

### Parquet

The dataset should contain columns `image` (bytes dict with key `"bytes"`), `question`, and `multiple_choice_answer` (or `answer`).  
Pass a single `.parquet` file, a directory of `.parquet` files, or a glob pattern.

### Data preparation

Use `scripts/prepare_data.py` to validate and clean a raw JSONL file:

```bash
python scripts/prepare_data.py \
  --input  raw_vqa.jsonl \
  --output clean_vqa.jsonl \
  --images_root /path/to/images \
  --drop_missing
```

---

## Model

This project is designed for **Meta LLaMA 3.2-11B Vision Instruct** (`MllamaForConditionalGeneration`).  
Download the model weights from [Hugging Face](https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct) and set `model_id` in your config to the local directory, e.g.:

```yaml
model_id: /path/to/Llama-3.2-11B-Vision-HF
```

---

## Training

### 1. Edit the config

Copy and edit one of the templates in `configs/`:

```yaml
# configs/sft_lora.yaml (excerpt)
model_id: /path/to/Llama-3.2-11B-Vision-HF
output_dir: outputs/llama32_vqa_lora

lora:
  r: 16
  alpha: 32
  dropout: 0.05
  target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]

train:
  num_train_epochs: 2
  per_device_train_batch_size: 1
  gradient_accumulation_steps: 16
  learning_rate: 2.0e-4
  lr_scheduler_type: cosine
```

### 2. Single GPU — LoRA

```bash
python train.py \
  --config configs/sft_lora.yaml \
  --train_data /path/to/train.jsonl \
  --eval_data  /path/to/val.jsonl \
  --images_root /path/to/images
```

### 3. Single GPU — QLoRA 4-bit

```bash
python train.py \
  --config configs/sft_qlora_4bit.yaml \
  --train_data /path/to/train.jsonl \
  --eval_data  /path/to/val.jsonl \
  --images_root /path/to/images
```

### 4. Multi-GPU — LoRA + DeepSpeed ZeRO-2

```bash
deepspeed --num_gpus 4 train.py \
  --config configs/sft_lora_deepspeed_stage2.yaml \
  --train_data /path/to/train.jsonl \
  --eval_data  /path/to/val.jsonl \
  --images_root /path/to/images
```

> See [configs/TRAINING_MODES.md](configs/TRAINING_MODES.md) for guidance on choosing between QLoRA and DeepSpeed ZeRO stages.

---

## Evaluation

```bash
python eval.py \
  --config   configs/eval.yaml \
  --data     /path/to/test.jsonl \
  --images_root /path/to/images \
  --adapter_dir outputs/llama32_vqa_lora
```

Multi-GPU evaluation:

```bash
torchrun --nproc_per_node 4 eval.py \
  --config   configs/eval.yaml \
  --data     /path/to/test.jsonl \
  --images_root /path/to/images \
  --adapter_dir outputs/llama32_vqa_lora
```

Metrics reported:
- **Exact Match** — strict string equality after normalization
- **VQA Soft Accuracy** — standard VQA evaluation accuracy (majority-vote answer scoring)

---

## Inference

```bash
python infer.py \
  --model_id    /path/to/Llama-3.2-11B-Vision-HF \
  --adapter_dir outputs/llama32_vqa_lora \
  --image       /path/to/image.jpg \
  --question    "What is shown in this image?"
```

The script automatically falls back to the latest non-empty checkpoint if the specified adapter directory contains no weights.

---

## Configuration Reference

| Key | Description |
|-----|-------------|
| `model_id` | Path to the base model weights |
| `output_dir` | Directory where checkpoints and adapters are saved |
| `quantization` | `"none"` \| `"8bit"` \| `"4bit"` |
| `lora.r` | LoRA rank |
| `lora.alpha` | LoRA scaling factor |
| `lora.target_modules` | Modules to apply LoRA to |
| `deepspeed.enabled` | Enable DeepSpeed |
| `deepspeed.zero_stage` | ZeRO stage: `1`, `2`, or `3` |
| `train.*` | Standard HuggingFace `TrainingArguments` fields |
| `prompt.format` | `"qa"` \| `"mcq"` \| `"ocr"` |
| `gen.max_new_tokens` | Max tokens to generate during eval/inference |

---

## Prompt Formats

| Format | Use case |
|--------|----------|
| `qa` | Open-ended VQA |
| `mcq` | Multiple-choice VQA (embed options in the question) |
| `ocr` | Scene text / document reading |

Custom formats can be added in `src/prompting.py`.

---

## License

This project is released under the [MIT License](LICENSE).  
The LLaMA 3.2 model weights are subject to Meta's [LLaMA Community License](https://www.llama.com/llama3_2/license/).
