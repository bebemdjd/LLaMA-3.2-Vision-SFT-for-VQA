import argparse
import os
import math
import yaml
import torch

from transformers import (
    AutoProcessor,
    MllamaForConditionalGeneration,
    TrainingArguments,
    Trainer,
)
from transformers import BitsAndBytesConfig

from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    prepare_model_for_kbit_training,
)

from src.data import VQADataset
from src.collator import VQACollator
from src.utils import set_seed, ensure_dir


def verify_trainable_params(model, strict: bool = True, max_show: int = 20):
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    unexpected = [name for name in trainable if "lora_" not in name]

    if unexpected:
        msg = (
            "[WARN] Found non-LoRA trainable params (showing up to "
            f"{max_show}): {unexpected[:max_show]}"
        )
        if strict:
            raise RuntimeError(msg)
        print(msg)
    else:
        print(f"[OK] Trainable params are LoRA-only. count={len(trainable)}")

def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_deepspeed_config(
    cfg: dict,
    world_size: int,
    per_device_train_batch_size: int,
    gradient_accumulation_steps: int,
    max_grad_norm: float,
    logging_steps: int,
):
    ds_cfg = cfg.get("deepspeed") or {}
    if not ds_cfg.get("enabled", False):
        return None

    zero_stage = int(ds_cfg.get("zero_stage", 3))
    quant = (cfg.get("quantization") or "none").lower()
    if zero_stage == 3 and quant in ("4bit", "8bit"):
        raise ValueError(
            "DeepSpeed ZeRO Stage 3 in this script requires quantization: none. "
            "bitsandbytes 4bit/8bit QLoRA is not supported together with ZeRO-3 here. "
            "Use the standalone QLoRA config with deepspeed.enabled=false, or switch to a LoRA-only DeepSpeed config."
        )

    def _build_offload(device_key: str, pin_key: str):
        device = str(ds_cfg.get(device_key, "none")).lower()
        if device == "none":
            return None
        return {
            "device": device,
            "pin_memory": bool(ds_cfg.get(pin_key, device == "cpu")),
        }

    zero_optimization = {
        "stage": zero_stage,
        "overlap_comm": bool(ds_cfg.get("overlap_comm", True)),
        "contiguous_gradients": bool(ds_cfg.get("contiguous_gradients", True)),
        "reduce_bucket_size": ds_cfg.get("reduce_bucket_size", "auto"),
        "sub_group_size": int(ds_cfg.get("sub_group_size", 1000000000)),
    }

    optimizer_offload = _build_offload(
        "offload_optimizer_device",
        "offload_optimizer_pin_memory",
    )
    if optimizer_offload is not None:
        zero_optimization["offload_optimizer"] = optimizer_offload

    param_offload = _build_offload(
        "offload_param_device",
        "offload_param_pin_memory",
    )
    if param_offload is not None:
        zero_optimization["offload_param"] = param_offload

    if zero_stage == 3:
        zero_optimization.update(
            {
                "stage3_prefetch_bucket_size": ds_cfg.get(
                    "stage3_prefetch_bucket_size",
                    "auto",
                ),
                "stage3_param_persistence_threshold": ds_cfg.get(
                    "stage3_param_persistence_threshold",
                    "auto",
                ),
                "stage3_max_live_parameters": int(
                    ds_cfg.get("stage3_max_live_parameters", 1000000000)
                ),
                "stage3_max_reuse_distance": int(
                    ds_cfg.get("stage3_max_reuse_distance", 1000000000)
                ),
                "stage3_gather_16bit_weights_on_model_save": bool(
                    ds_cfg.get("stage3_gather_16bit_weights_on_model_save", False)
                ),
            }
        )

    train_batch_size = max(
        1,
        world_size * per_device_train_batch_size * gradient_accumulation_steps,
    )
    result = {
        "train_micro_batch_size_per_gpu": per_device_train_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "train_batch_size": train_batch_size,
        "gradient_clipping": max_grad_norm,
        "steps_per_print": logging_steps,
        "zero_optimization": zero_optimization,
    }

    if bool(cfg.get("bf16", True)):
        result["bf16"] = {"enabled": True}
    elif bool(cfg.get("fp16", False)):
        result["fp16"] = {"enabled": True}

    return result


def save_adapter_and_processor(trainer: Trainer, processor, output_dir: str):
    adapter_dir = os.path.join(output_dir, "adapter")
    ensure_dir(adapter_dir)

    unwrapped_model = trainer.accelerator.unwrap_model(trainer.model)
    state_dict = get_peft_model_state_dict(unwrapped_model)

    if trainer.is_world_process_zero():
        unwrapped_model.save_pretrained(adapter_dir, state_dict=state_dict)
        processor.save_pretrained(adapter_dir)
        print(f"[OK] Saved adapter to: {adapter_dir}")

    trainer.accelerator.wait_for_everyone()


def resolve_gradient_checkpointing(cfg: dict, deepspeed_cfg: dict | None):
    train_cfg = cfg.get("train", {})
    enabled = bool(train_cfg.get("gradient_checkpointing", True))
    kwargs = None

    if enabled:
        zero_stage = None
        if deepspeed_cfg is not None:
            zero_stage = deepspeed_cfg.get("zero_optimization", {}).get("stage")

        if zero_stage == 3 and not bool(train_cfg.get("allow_zero3_gradient_checkpointing", False)):
            print(
                "[WARN] Disabled gradient checkpointing for DeepSpeed ZeRO-3. "
                "The current Mllama + PEFT + ZeRO-3 stack is unstable with torch checkpointing "
                "in this environment. Set train.allow_zero3_gradient_checkpointing=true to force it back on."
            )
            return False, None

        use_reentrant = train_cfg.get("gradient_checkpointing_use_reentrant")
        if use_reentrant is None and zero_stage == 3:
            use_reentrant = True
            print(
                "[INFO] Enabled reentrant gradient checkpointing for DeepSpeed ZeRO-3 "
                "to avoid non-reentrant recompute metadata mismatches."
            )

        if use_reentrant is not None:
            kwargs = {"use_reentrant": bool(use_reentrant)}

    return enabled, kwargs

def build_model(cfg: dict, gradient_checkpointing: bool, gradient_checkpointing_kwargs: dict | None):
    model_id = cfg["model_id"]
    quant = (cfg.get("quantization") or "none").lower()
    attn_impl = cfg.get("attn_implementation", "flash_attention_2")

    bnb_config = None
    torch_dtype = torch.bfloat16 if cfg.get("bf16", True) else torch.float16

    if quant in ("4bit", "8bit"):
        if quant == "4bit":
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
        else:
            bnb_config = BitsAndBytesConfig(load_in_8bit=True)

    try:
        model = MllamaForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            quantization_config=bnb_config,
            attn_implementation=attn_impl,
        )
        print(f"[OK] attn_implementation={attn_impl}")
    except Exception as e:
        print(f"[WARN] Failed to use attn_implementation={attn_impl}: {e}")
        print("[WARN] Falling back to default attention implementation")
        model = MllamaForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            quantization_config=bnb_config,
        )

    if gradient_checkpointing:
        model.config.use_cache = False

    if quant in ("4bit", "8bit"):
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=gradient_checkpointing,
            gradient_checkpointing_kwargs=gradient_checkpointing_kwargs,
        )

    # LoRA
    lora_cfg = cfg.get("lora", {})
    target_modules = lora_cfg.get("target_modules") or ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
    peft_cfg = LoraConfig(
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("alpha", 32)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, peft_cfg)
    verify_trainable_params(model, strict=bool(lora_cfg.get("strict_freeze_check", True)))
    model.print_trainable_parameters()
    return model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--train_data", required=True)
    ap.add_argument("--val_data", required=True)
    ap.add_argument("--images_root", default=".")
    ap.add_argument("--limit_train", type=int, default=None)
    ap.add_argument("--limit_val", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))

    out_dir = ensure_dir(cfg.get("output_dir", "outputs/llama32_vqa"))
    processor = AutoProcessor.from_pretrained(cfg["model_id"])
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
        print("[INFO] tokenizer.pad_token was None, set to eos_token")

    data_cfg = cfg.get("data", {})
    image_backend = data_cfg.get("image_backend", "auto")

    train_ds = VQADataset(
        args.train_data,
        images_root=args.images_root,
        limit=args.limit_train,
        image_backend=image_backend,
    )
    val_ds = VQADataset(
        args.val_data,
        images_root=args.images_root,
        limit=args.limit_val,
        image_backend=image_backend,
    )

    data_truncation = bool(data_cfg.get("truncation", True))
    data_max_length = data_cfg.get("max_length")
    collator = VQACollator(
        processor=processor,
        prompt_cfg=cfg.get("prompt", {}),
        add_special_tokens=False,
        truncation=data_truncation,
        max_length=int(data_max_length) if data_max_length is not None else None,
    )

    tcfg = cfg.get("train", {})
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    per_device_train_batch_size = int(tcfg.get("per_device_train_batch_size", 1))
    gradient_accumulation_steps = int(tcfg.get("gradient_accumulation_steps", 16))
    num_train_epochs = float(tcfg.get("num_train_epochs", 2))
    max_grad_norm = float(tcfg.get("max_grad_norm", 1.0))
    logging_steps = int(tcfg.get("logging_steps", 20))
    global_batch_size = max(1, per_device_train_batch_size * world_size * gradient_accumulation_steps)
    steps_per_epoch = math.ceil(len(train_ds) / global_batch_size)
    total_train_steps = max(1, int(steps_per_epoch * num_train_epochs))

    if "warmup_steps" in tcfg:
        warmup_steps = int(tcfg["warmup_steps"])
    else:
        warmup_ratio = float(tcfg.get("warmup_ratio", 0.03))
        warmup_steps = int(total_train_steps * warmup_ratio)

    print(
        f"[INFO] total_train_steps={total_train_steps}, warmup_steps={warmup_steps}, "
        f"world_size={world_size}"
    )

    deepspeed_cfg = build_deepspeed_config(
        cfg=cfg,
        world_size=world_size,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_grad_norm=max_grad_norm,
        logging_steps=logging_steps,
    )
    if deepspeed_cfg is not None:
        print(
            "[INFO] DeepSpeed enabled with ZeRO stage "
            f"{deepspeed_cfg['zero_optimization']['stage']}"
        )

    gradient_checkpointing, gradient_checkpointing_kwargs = resolve_gradient_checkpointing(
        cfg,
        deepspeed_cfg,
    )
    model = build_model(
        cfg,
        gradient_checkpointing=gradient_checkpointing,
        gradient_checkpointing_kwargs=gradient_checkpointing_kwargs,
    )

    train_args = TrainingArguments(
        output_dir=out_dir,
        bf16=bool(cfg.get("bf16", True)),
        fp16=bool(cfg.get("fp16", False)),
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=int(tcfg.get("per_device_eval_batch_size", 1)),
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=float(tcfg.get("learning_rate", 2e-4)),
        weight_decay=float(tcfg.get("weight_decay", 0.0)),
        warmup_steps=warmup_steps,
        lr_scheduler_type=str(tcfg.get("lr_scheduler_type", "cosine")),
        logging_steps=logging_steps,
        save_steps=int(tcfg.get("save_steps", 500)),
        eval_steps=int(tcfg.get("eval_steps", 500)),
        eval_strategy=str(tcfg.get("evaluation_strategy", "steps")),
        save_total_limit=int(tcfg.get("save_total_limit", 2)),
        gradient_checkpointing=gradient_checkpointing,
        gradient_checkpointing_kwargs=gradient_checkpointing_kwargs,
        max_grad_norm=max_grad_norm,
        remove_unused_columns=False,  # IMPORTANT for multimodal
        report_to="none",
        dataloader_num_workers=int(tcfg.get("dataloader_num_workers", 8)),
        dataloader_pin_memory=bool(tcfg.get("dataloader_pin_memory", True)),
        ddp_find_unused_parameters=bool(tcfg.get("ddp_find_unused_parameters", False)),
        deepspeed=deepspeed_cfg,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    trainer.train()
    save_adapter_and_processor(trainer, processor, out_dir)

if __name__ == "__main__":
    main()



"""
torchrun --nproc_per_node=4 train.py \
  --config configs/sft_lora_deepspeed_stage3.yaml \
  --train_data "/path/to/VQAv2/data/train-*.parquet" \
  --val_data "/path/to/VQAv2/data/validation-*.parquet" \
  --images_root "/path/to/images"
"""


