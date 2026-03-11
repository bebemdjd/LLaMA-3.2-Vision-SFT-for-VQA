from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple

import torch
from transformers import AutoProcessor

from .prompting import build_messages

@dataclass
class VQACollator:
    processor: AutoProcessor
    prompt_cfg: Dict[str, Any]
    add_special_tokens: bool = False
    truncation: bool = True
    max_length: Optional[int] = None

    def _encode_one(self, image, question: str, answer: str) -> Dict[str, Any]:
        # 1) prompt for generation (user + image only)
        messages = build_messages(question, answer=None, prompt_cfg=self.prompt_cfg)
        prompt_text = self.processor.apply_chat_template(messages, add_generation_prompt=True)

        # 2) full text (user+assistant) for supervised labels
        full_messages = build_messages(question, answer=answer, prompt_cfg=self.prompt_cfg)
        full_text = self.processor.apply_chat_template(full_messages, add_generation_prompt=False)

        prompt_inputs = self.processor(
            image,
            prompt_text,
            return_tensors="pt",
            add_special_tokens=self.add_special_tokens,
            truncation=self.truncation,
            max_length=self.max_length,
        )
        full_inputs = self.processor(
            image,
            full_text,
            return_tensors="pt",
            add_special_tokens=self.add_special_tokens,
            truncation=self.truncation,
            max_length=self.max_length,
        )

        # squeeze batch dim
        prompt_ids = prompt_inputs["input_ids"][0]
        full_ids = full_inputs["input_ids"][0]
        full_attn = full_inputs["attention_mask"][0]

        prompt_len = prompt_ids.shape[0]
        labels = full_ids.clone()
        labels[:prompt_len] = -100  # mask prompt part

        out: Dict[str, Any] = {
            "input_ids": full_ids,
            "attention_mask": full_attn,
            "labels": labels,
        }

        # keep all other multimodal fields (pixel_values, aspect_ratio_ids, etc.)
        for k, v in full_inputs.items():
            if k not in out:
                out[k] = v[0]
        return out

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        encoded = [self._encode_one(b["image"], b["question"], b["answer"]) for b in batch]
        keys = encoded[0].keys()
        out: Dict[str, Any] = {}

        # pad 1D sequences; stack others
        for k in keys:
            vals = [e[k] for e in encoded]

            if k in ("input_ids", "attention_mask"):
                pad_value = self.processor.tokenizer.pad_token_id
                out[k] = torch.nn.utils.rnn.pad_sequence(vals, batch_first=True, padding_value=pad_value)
            elif k == "labels":
                out[k] = torch.nn.utils.rnn.pad_sequence(vals, batch_first=True, padding_value=-100)
            elif k == "cross_attention_mask":
                out[k] = torch.nn.utils.rnn.pad_sequence(vals, batch_first=True, padding_value=0)
            else:
                # If it's a 1D tensor with varying length, pad with 0
                if torch.is_tensor(vals[0]) and vals[0].dim() == 1 and any(v.shape[0] != vals[0].shape[0] for v in vals):
                    out[k] = torch.nn.utils.rnn.pad_sequence(vals, batch_first=True, padding_value=0)
                else:
                    try:
                        out[k] = torch.stack(vals, dim=0)
                    except Exception:
                        # fallback: keep as list
                        out[k] = vals
        return out
