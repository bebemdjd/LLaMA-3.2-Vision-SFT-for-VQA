from typing import Dict, List, Any

def build_messages(question: str, answer: str | None, prompt_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Build HF-style chat messages with multimodal content.
    We rely on processor.apply_chat_template so that <|image|> placement is correct.

    prompt_cfg:
      - system: str (optional)
      - instruction: str (e.g., "Answer briefly.")
      - format: "qa" | "mcq" | "ocr" (extend as needed)
    """
    system = (prompt_cfg.get("system") or "").strip()
    instruction = (prompt_cfg.get("instruction") or "Answer briefly.").strip()
    fmt = (prompt_cfg.get("format") or "qa").strip()

    if fmt == "qa":
        user_text = f"{instruction}\nQuestion: {question}\nAnswer:"
    elif fmt == "mcq":
        # For multiple-choice VQA, you can embed options into question.
        user_text = f"{instruction}\n{question}\nAnswer with the option letter only."
    elif fmt == "ocr":
        user_text = f"{instruction}\nRead the text carefully and answer.\nQuestion: {question}\nAnswer:"
    else:
        user_text = f"{instruction}\nQuestion: {question}\nAnswer:"

    messages: List[Dict[str, Any]] = []
    if system:
        messages.append({"role": "system", "content": [{"type": "text", "text": system}]})

    messages.append({
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": user_text}
        ]
    })
    # 在推理的时候是不可能知道答案的，所以这里的answer是None
    if answer is not None:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})

    return messages
