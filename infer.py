import argparse
import os
import re
import sys
from typing import Dict, Any

import torch
from PIL import Image
from safetensors.torch import load_file as load_safetensors_file
from transformers import AutoProcessor, MllamaForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel

from src.prompting import build_messages


def get_adapter_tensor_count(adapter_dir: str) -> int | None:
    adapter_weights_path = os.path.join(adapter_dir, "adapter_model.safetensors")
    if not os.path.isfile(adapter_weights_path):
        return None
    try:
        state_dict = load_safetensors_file(adapter_weights_path)
        return len(state_dict.keys())
    except Exception:
        return 0


def find_latest_nonempty_checkpoint(search_root: str) -> str | None:
    if not os.path.isdir(search_root):
        return None

    checkpoint_dirs = []
    for name in os.listdir(search_root):
        match = re.fullmatch(r"checkpoint-(\d+)", name)
        if not match:
            continue
        checkpoint_dirs.append((int(match.group(1)), os.path.join(search_root, name)))

    checkpoint_dirs.sort(reverse=True)
    for _, checkpoint_dir in checkpoint_dirs:
        tensor_count = get_adapter_tensor_count(checkpoint_dir)
        if tensor_count and tensor_count > 0:
            return checkpoint_dir
    return None


def maybe_resolve_nonempty_adapter(adapter_dir: str) -> str:
    # 0. Handle case where user points to output root (which contains 'adapter' subdir)
    #    but the root itself doesn't have adapter_config.json
    if not os.path.isfile(os.path.join(adapter_dir, "adapter_config.json")):
        sub_adapter = os.path.join(adapter_dir, "adapter")
        if os.path.isdir(sub_adapter) and os.path.isfile(os.path.join(sub_adapter, "adapter_config.json")):
            adapter_dir = sub_adapter

    # 1. Check if the given dir has weights
    tensor_count = get_adapter_tensor_count(adapter_dir)
    if tensor_count is not None and tensor_count > 0:
        return adapter_dir

    # 2. Check if it's an 'adapter' subdir, look one level up for search root
    search_root = os.path.dirname(adapter_dir) if os.path.basename(adapter_dir) == "adapter" else adapter_dir
    
    # 3. Look for checkpoints in the search root
    fallback_dir = find_latest_nonempty_checkpoint(search_root)
    if fallback_dir is not None:
        print(f"[WARN] Adapter at {adapter_dir} is empty/missing. Falling back to latest non-empty checkpoint: {fallback_dir}")
        return fallback_dir

    print(f"[WARN] Adapter at {adapter_dir} is empty and no non-empty checkpoints found. Using base model behavior.")
    return adapter_dir


def resolve_processor_source(model_id: str, adapter_dir: str | None) -> str:
    if adapter_dir:
        # Check standard processor config locations
        if os.path.isfile(os.path.join(adapter_dir, "processor_config.json")):
             return adapter_dir
        # Check if adapter_dir is "adapter" subdir
        parent = os.path.dirname(adapter_dir)
        if os.path.isfile(os.path.join(parent, "processor_config.json")):
             return parent
    return model_id


def load_model(model_id: str, adapter_dir: str | None, bf16: bool = True, quant: str = "none", device: str = None):
    torch_dtype = torch.bfloat16 if bf16 else torch.float16
    bnb_config = None
    quant = (quant or "none").lower()
    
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

    print(f"[INFO] Loading base model: {model_id} (quant={quant}, dtype={torch_dtype})")
    load_kwargs = {
        "torch_dtype": torch_dtype,
        "quantization_config": bnb_config,
        "low_cpu_mem_usage": True,
    }
    
    if device:
        load_kwargs["device_map"] = {"": device}
    else:
        load_kwargs["device_map"] = "auto"

    model = MllamaForConditionalGeneration.from_pretrained(model_id, **load_kwargs)

    resolved_adapter = adapter_dir
    if adapter_dir:
        resolved_adapter = maybe_resolve_nonempty_adapter(adapter_dir)
        print(f"[INFO] Loading adapter from: {resolved_adapter}")
        model = PeftModel.from_pretrained(model, resolved_adapter)
    
    if device and quant == "none" and not load_kwargs.get("device_map"):
        model = model.to(device)
    
    print(f"[INFO] Model device: {next(model.parameters()).device}")
    
    model.eval()
    return model, resolved_adapter


@torch.inference_mode()
def run_inference(model, processor, image_path: str, question: str, prompt_cfg: Dict[str, Any], gen_args: Dict[str, Any]):
    if not os.path.exists(image_path):
        print(f"[ERROR] Image path does not exist: {image_path}")
        return

    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"[ERROR] Failed to open image: {e}")
        return

    messages = build_messages(question, answer=None, prompt_cfg=prompt_cfg)
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    
    inputs = processor(image, text, return_tensors="pt", add_special_tokens=False)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    out = model.generate(
        **inputs, 
        **gen_args
    )
    
    prompt_len = inputs["input_ids"].shape[1]
    gen_ids = out[0][prompt_len:]
    pred = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    
    print(f"\n[Question] {question}")
    print(f"[Result] {pred}\n")
    return pred


def main():
    ap = argparse.ArgumentParser(description="Run inference on a single image.")
    ap.add_argument("--model_id", default="/path/to/Llama-3.2-11B-Vision-HF", help="Path to base model")
    ap.add_argument("--adapter_dir", default=None, help="Path to LoRA adapter (optional)")
    ap.add_argument("--image", default=None, help="Path to input image")
    ap.add_argument("--question", default=None, help="Question to ask")
    ap.add_argument("--instruction", default="Answer briefly.", help="System instruction")
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--bf16", action="store_true", default=True, help="Use bfloat16 (default: True)")
    ap.add_argument("--fp16", action="store_true", help="Use float16 instead of bfloat16")
    ap.add_argument("--quantization", default="none", choices=["none","8bit","4bit"])
    ap.add_argument("--device", default=None, help="Device (e.g., cuda:0). Default: auto")
    ap.add_argument("--interactive", action="store_true", help="Run in interactive loop mode")
    args = ap.parse_args()

    # Handle dtype conflict
    if args.fp16:
        args.bf16 = False

    # Resolve adapter first to get processor config if needed
    # We pass raw adapter args since load_model will resolve it again, but we need processor source
    # We do a quick check to find processor
    temp_adapter = maybe_resolve_nonempty_adapter(args.adapter_dir) if args.adapter_dir else None
    
    processor_source = resolve_processor_source(args.model_id, temp_adapter)
    print(f"[INFO] Using processor from: {processor_source}")
    processor = AutoProcessor.from_pretrained(processor_source)
    
    model, used_adapter_dir = load_model(
        args.model_id, 
        args.adapter_dir, 
        bf16=args.bf16, 
        quant=args.quantization,
        device=args.device
    )

    prompt_cfg = {"system": "", "instruction": args.instruction, "format": "qa"}
    gen_args = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.temperature > 0,
    }
    if args.temperature > 0:
        gen_args["temperature"] = args.temperature
        gen_args["top_p"] = args.top_p

    # Interactive mode check
    start_interactive = args.interactive or (not args.image) or (not args.question)

    if not start_interactive:
        run_inference(model, processor, args.image, args.question, prompt_cfg, gen_args)
    else:
        print("=== Interactive Mode ===")
        print(f"Model: {args.model_id}")
        if used_adapter_dir:
            print(f"Adapter: {used_adapter_dir}")
        print("Type 'exit', 'quit' or Ctrl+C to stop.")
        
        current_image_path = args.image
        
        while True:
            try:
                # Get Image
                if not current_image_path:
                    img_input = input("\nImage Path > ").strip()
                    if img_input.lower() in ("exit", "quit"):
                        break
                    if not img_input: continue
                    if not os.path.exists(img_input):
                        print("File not found.")
                        continue
                    current_image_path = img_input
                    print(f"Image set to: {current_image_path}")
                else:
                    change = input(f"\nCurrent Image: {current_image_path} (Press Enter to keep, type 'new' to change) > ").strip()
                    if change.lower() in ("exit", "quit"):
                        break
                    if change.lower() == "new":
                        current_image_path = None
                        continue
                    if change: # Treat as new path
                         if os.path.exists(change):
                             current_image_path = change
                         else:
                             print("File not found, keeping previous image.")

                if not current_image_path: continue

                # Get Question
                q_input = input("Question > ").strip()
                if q_input.lower() in ("exit", "quit"):
                    break
                if not q_input:
                    continue

                run_inference(model, processor, current_image_path, q_input, prompt_cfg, gen_args)

            except KeyboardInterrupt:
                print("\nExiting...")
                break

if __name__ == "__main__":
    main()



"""
单次推理：
python infer.py \
  --model_id /path/to/Llama-3.2-11B-Vision-HF \
  --image /path/to/image.jpg \
  --question "What is in the image?" \
  --adapter_dir outputs/llama32_vqa_lora_ds3
  
  
交互式模式（不提供图片和问题参数）：
python infer.py --adapter_dir outputs/llama32_vqa_lora_ds3 --interactive



"""
