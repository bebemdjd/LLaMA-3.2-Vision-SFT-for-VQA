import argparse
import json
import os
import re
import yaml
from typing import Dict, Any, List, Iterable

import torch
import torch.distributed as dist
from tqdm import tqdm
from PIL import Image
from safetensors.torch import load_file as load_safetensors_file

from transformers import AutoProcessor, MllamaForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel

from src.metrics import exact_match, vqa_soft_accuracy, parse_answers
from src.prompting import build_messages
from src.data import VQADataset
from src.utils import set_seed, ensure_dir

def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_distributed() -> tuple[int, int, int, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return 0, 0, 1, False

    if not dist.is_available():
        raise RuntimeError("torch.distributed is not available, but WORLD_SIZE > 1")

    if not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)

    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    return rank, local_rank, dist.get_world_size(), True


def cleanup_distributed(enabled: bool):
    if enabled and dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    return rank == 0


def get_inference_device(local_rank: int, distributed: bool) -> str | None:
    if torch.cuda.is_available():
        if distributed:
            return f"cuda:{local_rank}"
        return None
    return "cpu"


def resolve_adapter_dir(cfg: dict, adapter_dir: str | None) -> str | None:
    candidates = []
    if adapter_dir:
        candidates.append(adapter_dir)

    output_dir = cfg.get("output_dir")
    if output_dir:
        candidates.append(output_dir)

    seen = set()
    for candidate in candidates:
        if not candidate:
            continue
        candidate = os.path.abspath(candidate)
        if candidate in seen or not os.path.isdir(candidate):
            continue
        seen.add(candidate)

        adapter_config_path = os.path.join(candidate, "adapter_config.json")
        if os.path.isfile(adapter_config_path):
            return maybe_resolve_nonempty_adapter(candidate)

        adapter_subdir = os.path.join(candidate, "adapter")
        if os.path.isfile(os.path.join(adapter_subdir, "adapter_config.json")):
            return maybe_resolve_nonempty_adapter(adapter_subdir)

    return None


def get_adapter_tensor_count(adapter_dir: str) -> int | None:
    adapter_weights_path = os.path.join(adapter_dir, "adapter_model.safetensors")
    if not os.path.isfile(adapter_weights_path):
        return None
    state_dict = load_safetensors_file(adapter_weights_path)
    return len(state_dict.keys())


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
    tensor_count = get_adapter_tensor_count(adapter_dir)
    if tensor_count is None or tensor_count > 0:
        return adapter_dir

    search_root = os.path.dirname(adapter_dir) if os.path.basename(adapter_dir) == "adapter" else adapter_dir
    fallback_dir = find_latest_nonempty_checkpoint(search_root)
    if fallback_dir is not None:
        print(
            f"[WARN] Adapter at {adapter_dir} is empty. Falling back to latest non-empty checkpoint: {fallback_dir}"
        )
        return fallback_dir

    raise RuntimeError(
        f"Adapter weights are empty at {adapter_dir}. No non-empty checkpoint-* directory was found under {search_root}."
    )


def resolve_processor_source(cfg: dict, adapter_dir: str | None) -> str:
    if adapter_dir and os.path.isfile(os.path.join(adapter_dir, "processor_config.json")):
        return adapter_dir
    return cfg["model_id"]


def extract_answers(example: Dict[str, Any]) -> List[str]:
    if "answers" in example and example["answers"] is not None:
        answers = example["answers"]
        if isinstance(answers, list):
            parsed = []
            for item in answers:
                if isinstance(item, dict) and "answer" in item:
                    parsed.append(str(item["answer"]))
                else:
                    parsed.append(str(item))
            if parsed:
                return parsed
    if "multiple_choice_answer" in example and example["multiple_choice_answer"] is not None:
        return [str(example["multiple_choice_answer"])]
    parsed = parse_answers(example)
    return parsed if parsed else [""]


def iterate_eval_examples(
    data_path: str,
    images_root: str,
    limit: int | None,
    image_backend: str,
    rank: int = 0,
    world_size: int = 1,
) -> Iterable[Dict[str, Any]]:
    dataset = VQADataset(
        data_path,
        images_root=images_root,
        limit=limit,
        image_backend=image_backend,
    )

    if dataset.is_parquet:
        for idx in range(len(dataset)):
            if idx % world_size != rank:
                continue
            row = dataset.ds[idx]
            image = dataset._decode_image_field(row.get("image"))
            image_ref = row.get("image")
            if isinstance(image_ref, dict):
                image_ref = image_ref.get("path") or row.get("image_id") or f"idx_{idx}"
            elif isinstance(image_ref, str):
                image_ref = image_ref
            elif image_ref is None:
                image_ref = row.get("image_id") or f"idx_{idx}"
            else:
                image_ref = row.get("image_id") or f"idx_{idx}"

            yield {
                "sample_idx": idx,
                "image": image,
                "image_ref": str(image_ref),
                "question": str(row.get("question", "")),
                "answers": extract_answers(row),
            }
        return

    with open(data_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if limit is not None and idx >= limit:
                break
            if idx % world_size != rank:
                continue
            ex = json.loads(line)
            image_ref = ex.get("image", f"idx_{idx}")
            image_path = image_ref if os.path.isabs(image_ref) else os.path.join(images_root, image_ref)
            image = Image.open(image_path).convert("RGB")
            yield {
                "sample_idx": idx,
                "image": image,
                "image_ref": str(image_ref),
                "question": str(ex.get("question", "")),
                "answers": extract_answers(ex),
            }

def load_model(cfg: dict, adapter_dir: str | None, device: str | None):
    model_id = cfg["model_id"]
    quant = (cfg.get("quantization") or "none").lower()
    torch_dtype = torch.bfloat16 if cfg.get("bf16", True) else torch.float16

    bnb_config = None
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

    load_kwargs = {
        "torch_dtype": torch_dtype,
        "quantization_config": bnb_config,
        "low_cpu_mem_usage": True,
    }
    if device is None:
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["device_map"] = {"": device}

    base = MllamaForConditionalGeneration.from_pretrained(model_id, **load_kwargs)
    if adapter_dir:
        print(f"[INFO] Loading adapter from: {adapter_dir}")
        base = PeftModel.from_pretrained(base, adapter_dir)
    if device is not None and quant == "none":
        base = base.to(device)
    base.eval()
    return base


def build_eval_prompt(processor, question: str, prompt_cfg: Dict[str, Any]) -> str:
    messages = build_messages(question, answer=None, prompt_cfg=prompt_cfg)
    return processor.apply_chat_template(messages, add_generation_prompt=True)


@torch.inference_mode()
def generate_one(
    model,
    processor,
    image: Image.Image,
    question: str,
    prompt_cfg: Dict[str, Any],
    gen_cfg: Dict[str, Any],
) -> tuple[str, str]:
    text = build_eval_prompt(processor, question, prompt_cfg)
    model_device = next(model.parameters()).device
    inputs = processor(image, text, return_tensors="pt", add_special_tokens=False)
    inputs = {k: v.to(model_device) for k, v in inputs.items()}

    do_sample = bool(gen_cfg.get("do_sample", False))
    generate_kwargs = {
        "max_new_tokens": int(gen_cfg.get("max_new_tokens", 64)),
        "do_sample": do_sample,
    }
    if do_sample:
        generate_kwargs["temperature"] = float(gen_cfg.get("temperature", 0.0))
        generate_kwargs["top_p"] = float(gen_cfg.get("top_p", 1.0))

    out = model.generate(
        **inputs,
        **generate_kwargs,
    )
    # decode only newly generated part
    prompt_len = inputs["input_ids"].shape[1]
    gen_ids = out[0][prompt_len:]
    pred = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return pred, text


def write_prediction_shard(out_predictions: str, rows: List[Dict[str, Any]], rank: int):
    shard_path = f"{out_predictions}.rank{rank}"
    out_dir = os.path.dirname(shard_path)
    if out_dir:
        ensure_dir(out_dir)
    with open(shard_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def merge_prediction_shards(out_predictions: str, world_size: int):
    merged: List[Dict[str, Any]] = []
    for rank in range(world_size):
        shard_path = f"{out_predictions}.rank{rank}"
        if not os.path.isfile(shard_path):
            continue
        with open(shard_path, "r", encoding="utf-8") as f:
            for line in f:
                merged.append(json.loads(line))
        os.remove(shard_path)

    merged.sort(key=lambda item: item.get("sample_idx", 0))
    out_dir = os.path.dirname(out_predictions)
    if out_dir:
        ensure_dir(out_dir)
    with open(out_predictions, "w", encoding="utf-8") as f:
        for row in merged:
            row.pop("sample_idx", None)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    data_group = ap.add_mutually_exclusive_group(required=True)
    data_group.add_argument("--val_json")
    data_group.add_argument("--val_data")
    ap.add_argument("--images_root", default=".")
    ap.add_argument("--adapter_dir", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out_predictions", default=None)
    ap.add_argument(
        "--debug_samples",
        type=int,
        default=0,
        help="Print prompt/question/prediction for the first N samples handled by rank 0.",
    )
    ap.add_argument(
        "--include_prompt_in_predictions",
        action="store_true",
        help="Include the rendered prompt text in the output prediction jsonl.",
    )
    ap.add_argument(
        "--distributed_eval",
        action="store_true",
        help="Use one process per GPU with torchrun and shard the eval set across ranks.",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))

    rank, local_rank, world_size, dist_enabled = setup_distributed()
    distributed_eval = args.distributed_eval or dist_enabled
    use_distributed_sharding = distributed_eval and dist_enabled
    if dist_enabled and not args.distributed_eval and is_main_process(rank):
        print("[INFO] WORLD_SIZE>1 detected, enabling distributed eval automatically.")

    device = get_inference_device(local_rank, distributed_eval)

    adapter_dir = resolve_adapter_dir(cfg, args.adapter_dir)
    processor_source = resolve_processor_source(cfg, adapter_dir)
    if is_main_process(rank):
        print(f"[INFO] Loading processor from: {processor_source}")
        if use_distributed_sharding:
            print(
                "[INFO] Distributed eval enabled. Each rank loads one model replica on its local device; "
                "this requires a single GPU to hold the full model."
            )

    processor = AutoProcessor.from_pretrained(processor_source)
    model = load_model(cfg, adapter_dir, device=device)

    prompt_cfg = cfg.get("prompt", {})
    gen_cfg = cfg.get("gen", {})
    data_cfg = cfg.get("data", {})
    data_path = args.val_data or args.val_json

    ems = []
    vqas = []
    preds_out: List[Dict[str, Any]] = []

    examples = iterate_eval_examples(
        data_path=data_path,
        images_root=args.images_root,
        limit=args.limit,
        image_backend=data_cfg.get("image_backend", "auto"),
        rank=rank if use_distributed_sharding else 0,
        world_size=world_size if use_distributed_sharding else 1,
    )

    local_em_sum = 0.0
    local_vqa_sum = 0.0
    local_count = 0
    progress = tqdm(examples, desc=f"eval-rank{rank}", disable=not is_main_process(rank))
    for ex in progress:
        pred, prompt_text = generate_one(model, processor, ex["image"], ex["question"], prompt_cfg, gen_cfg)

        gts = ex["answers"] or [""]
        em = max(exact_match(pred, gt) for gt in gts)
        vqa = vqa_soft_accuracy(pred, gts)

        ems.append(em)
        vqas.append(vqa)
        local_em_sum += em
        local_vqa_sum += vqa
        local_count += 1

        if is_main_process(rank) and args.debug_samples > 0 and local_count <= args.debug_samples:
            print("[DEBUG] sample_idx=", ex["sample_idx"])
            print("[DEBUG] question=", ex["question"])
            print("[DEBUG] prompt=")
            print(prompt_text)
            print("[DEBUG] prediction=", pred)
            print("[DEBUG] gts=", gts)

        if args.out_predictions:
            row = {
                "sample_idx": ex["sample_idx"],
                "image": ex["image_ref"],
                "question": ex["question"],
                "pred": pred,
                "gts": gts,
                "em": em,
                "vqa": vqa,
            }
            if args.include_prompt_in_predictions:
                row["prompt"] = prompt_text
            preds_out.append(row)

    if use_distributed_sharding:
        metrics = torch.tensor([local_em_sum, local_vqa_sum, float(local_count)], dtype=torch.float64)
        if torch.cuda.is_available():
            metrics = metrics.to(local_rank)
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
        total_em_sum, total_vqa_sum, total_count = metrics.tolist()
        em_mean = total_em_sum / max(total_count, 1.0)
        vqa_mean = total_vqa_sum / max(total_count, 1.0)
    else:
        em_mean = local_em_sum / max(local_count, 1)
        vqa_mean = local_vqa_sum / max(local_count, 1)

    if args.out_predictions:
        if use_distributed_sharding:
            write_prediction_shard(args.out_predictions, preds_out, rank)
            dist.barrier()
            if is_main_process(rank):
                merge_prediction_shards(args.out_predictions, world_size)
                print(f"[OK] Saved predictions: {args.out_predictions}")
        else:
            out_dir = os.path.dirname(args.out_predictions)
            if out_dir:
                ensure_dir(out_dir)
            with open(args.out_predictions, "w", encoding="utf-8") as f:
                for r in preds_out:
                    r.pop("sample_idx", None)
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"[OK] Saved predictions: {args.out_predictions}")

    if is_main_process(rank):
        print(f"ExactMatch: {em_mean:.4f}")
        print(f"VQA Soft Acc: {vqa_mean:.4f}")

    cleanup_distributed(use_distributed_sharding)

if __name__ == "__main__":
    main()








"""
torchrun --nproc_per_node=4 eval.py \
  --config configs/sft_lora_deepspeed_stage3.yaml \
  --val_data "/path/to/VQAv2/data/validation-*.parquet" \
  --images_root /path/to/images \
  --adapter_dir outputs/llama32_vqa_lora_ds3 \
  --distributed_eval \
  --out_predictions outputs/llama32_vqa_lora_ds3/eval_val_full.jsonl

"""



