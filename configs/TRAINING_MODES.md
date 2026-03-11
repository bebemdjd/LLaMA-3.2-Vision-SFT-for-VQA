# Training Modes

This project now keeps QLoRA and DeepSpeed as two explicit configuration families.

## 1) Standalone QLoRA

- Use [sft_qlora_4bit.yaml](sft_qlora_4bit.yaml)
- `quantization: "4bit"`
- `deepspeed.enabled: false`
- Intended for low-memory adapter tuning without ZeRO-3

## 2) LoRA + DeepSpeed ZeRO

- Use [sft_lora_deepspeed_stage1.yaml](sft_lora_deepspeed_stage1.yaml) for ZeRO Stage 1
- Use [sft_lora_deepspeed_stage2.yaml](sft_lora_deepspeed_stage2.yaml) for ZeRO Stage 2
- Use [sft_lora_deepspeed_stage3.yaml](sft_lora_deepspeed_stage3.yaml) for ZeRO Stage 3
- All DeepSpeed templates require `quantization: "none"`

## Notes

- The trainer code accepts `deepspeed.zero_stage: 1 | 2 | 3`
- Stage 3 has extra tuning keys such as `stage3_prefetch_bucket_size`
- In this project, 4bit/8bit QLoRA is intentionally kept separate from the ZeRO-3 path