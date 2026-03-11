import argparse
import json
import os
from PIL import Image
from tqdm import tqdm

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="input jsonl")
    ap.add_argument("--images_root", default=".", help="root for relative image paths")
    ap.add_argument("--output", required=True, help="output cleaned jsonl")
    ap.add_argument("--min_len", type=int, default=1, help="min chars for question/answer")
    ap.add_argument("--drop_missing", action="store_true", help="drop samples with missing/corrupt images")
    args = ap.parse_args()

    n_in = 0
    n_out = 0
    with open(args.input, "r", encoding="utf-8") as fin, open(args.output, "w", encoding="utf-8") as fout:
        for line in tqdm(fin, desc="clean"):
            n_in += 1
            try:
                ex = json.loads(line)
            except Exception:
                continue

            img = ex.get("image")
            q = str(ex.get("question", "")).strip()
            a = str(ex.get("answer", "")).strip()

            if not img or len(q) < args.min_len or len(a) < args.min_len:
                continue

            img_path = img if os.path.isabs(img) else os.path.join(args.images_root, img)
            ok = True
            try:
                with Image.open(img_path) as im:
                    im.verify()
            except Exception:
                ok = False

            if not ok and args.drop_missing:
                continue

            ex["image"] = img  # keep original
            fout.write(json.dumps(ex, ensure_ascii=False) + "\n")
            n_out += 1

    print(f"Done. in={n_in} out={n_out}")

if __name__ == "__main__":
    main()
