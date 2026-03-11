import json
import os
import io
import glob
from dataclasses import dataclass
from typing import Optional, Dict, Any

from PIL import Image
from torch.utils.data import Dataset
from datasets import load_dataset

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from torchvision.io import read_image as tv_read_image
    from torchvision.io import decode_image as tv_decode_image
except ImportError:
    tv_read_image = None
    tv_decode_image = None

try:
    import numpy as np
except ImportError:
    np = None

try:
    import torch
except ImportError:
    torch = None

@dataclass
class VQASample:
    image_path: str
    question: str
    answer: str

class VQADataset(Dataset):
    """
    Dataset class that supports JSONL, single Parquet file, Parquet directory, or wildcard pattern.
    Parquet is loaded via Hugging Face datasets (Arrow-backed) for faster access than pandas concat.
    """
    def __init__(
        self,
        data_path: str,
        images_root: str = ".",
        limit: Optional[int] = None,
        image_backend: str = "auto",
    ):
        self.data_path = data_path
        self.images_root = images_root
        self.samples = []
        self.is_parquet = False
        self.ds = None
        self.image_backend = self._resolve_image_backend(image_backend)

        # Determine matched files if data_path contains wildcard
        matched_files = []
        if '*' in data_path or '?' in data_path:
            matched_files = sorted(glob.glob(data_path))
            self.is_parquet = True
        elif os.path.isdir(data_path):
            matched_files = sorted(glob.glob(os.path.join(data_path, "*.parquet")))
            self.is_parquet = True
        elif data_path.endswith('.parquet'):
            matched_files = [data_path]
            self.is_parquet = True

        if self.is_parquet:
            if not matched_files:
                raise FileNotFoundError(f"No parquet files found for: {data_path}")

            self.ds = load_dataset(
                "parquet",
                data_files=matched_files,
                split="train",
            )
            if limit is not None:
                self.ds = self.ds.select(range(min(limit, len(self.ds))))

            print(f"Loaded {len(self.ds)} samples from {len(matched_files)} parquet files via datasets.")
        else:
            with open(data_path, "r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if limit is not None and i >= limit:
                        break
                    ex = json.loads(line)
                    img = ex["image"]
                    img_path = img if os.path.isabs(img) else os.path.join(images_root, img)
                    q = str(ex["question"])
                    a = str(ex["answer"])
                    self.samples.append(VQASample(img_path, q, a))
            print(f"Loaded {len(self.samples)} samples from jsonl file. image_backend={self.image_backend}")

    def _resolve_image_backend(self, image_backend: str) -> str:
        backend = (image_backend or "auto").lower()
        if backend in ("torchvision", "cv2", "pil"):
            return backend
        if tv_read_image is not None:
            return "torchvision"
        if cv2 is not None:
            return "cv2"
        return "pil"

    def _decode_from_path(self, image_path: str):
        if self.image_backend == "torchvision" and tv_read_image is not None:
            return tv_read_image(image_path)

        if self.image_backend == "cv2" and cv2 is not None:
            image = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(f"Failed to read image: {image_path}")
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        return Image.open(image_path).convert("RGB")

    def _decode_from_bytes(self, image_bytes: bytes):
        if self.image_backend == "torchvision" and tv_decode_image is not None and torch is not None:
            image_buffer = torch.frombuffer(memoryview(image_bytes), dtype=torch.uint8)
            return tv_decode_image(image_buffer)

        if self.image_backend == "cv2" and cv2 is not None and np is not None:
            image_array = np.frombuffer(image_bytes, dtype=np.uint8)
            image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Failed to decode image bytes with cv2")
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        return Image.open(io.BytesIO(image_bytes)).convert("RGB")

    def _decode_image_field(self, image_field):
        if isinstance(image_field, dict):
            if image_field.get("bytes") is not None:
                return self._decode_from_bytes(image_field["bytes"])
            if image_field.get("path"):
                img_path = image_field["path"]
                img_path = img_path if os.path.isabs(img_path) else os.path.join(self.images_root, img_path)
                return self._decode_from_path(img_path)
        if isinstance(image_field, str):
            img_path = image_field if os.path.isabs(image_field) else os.path.join(self.images_root, image_field)
            return self._decode_from_path(img_path)
        if isinstance(image_field, Image.Image):
            return image_field.convert("RGB")
        if hasattr(image_field, "convert"):
            return image_field.convert("RGB")
        raise ValueError(f"Unsupported image field format in parquet row: {type(image_field)}")

    def _extract_answer(self, row: Dict[str, Any]) -> str:
        if "multiple_choice_answer" in row and row["multiple_choice_answer"] is not None:
            return str(row["multiple_choice_answer"])
        if "answer" in row and row["answer"] is not None:
            return str(row["answer"])
        if "answers" in row and row["answers"] is not None:
            answers = row["answers"]
            if isinstance(answers, list) and answers and isinstance(answers[0], dict) and "answer" in answers[0]:
                return str(answers[0]["answer"])
            return str(answers)
        return ""

    def __len__(self):
        return len(self.ds) if self.is_parquet else len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self.is_parquet:
            row = self.ds[idx]

            image_field = row.get("image")
            image = self._decode_image_field(image_field)

            q = str(row.get("question", ""))
            a = self._extract_answer(row)
            img_id = str(row.get("image_id", f"idx_{idx}"))
            return {"image": image, "question": q, "answer": a, "image_path": img_id}
        else:
            s = self.samples[idx]
            image = self._decode_from_path(s.image_path)
            return {"image": image, "question": s.question, "answer": s.answer, "image_path": s.image_path}
