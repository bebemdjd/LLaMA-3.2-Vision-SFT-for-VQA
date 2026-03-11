import pandas as pd
import pyarrow.parquet as pq
import io
import os
import base64
from PIL import Image

def get_base64_image(image_bytes):
    return base64.b64encode(image_bytes).decode('utf-8')

parquet_file = '/path/to/VQAv2/data/train-00000-of-00136.parquet'
print(f"Loading {parquet_file}...")
df = pd.read_parquet(parquet_file, engine='pyarrow')

num_visualize = 10
html_content = ["<html><head><title>VQA Dataset Visualization</title><style>body { font-family: sans-serif; } .sample { border: 1px solid #ccc; padding: 10px; margin: 10px; display: inline-block; width: 400px; vertical-align: top; } img { max-width: 100%; height: auto; } p { margin: 5px 0; }</style></head><body><h1>VQA Dataset Visualization</h1>"]

output_dir = "vqa_visualize_output"
os.makedirs(output_dir, exist_ok=True)

for idx in range(min(num_visualize, len(df))):
    row = df.iloc[idx]
    image_data = row['image']['bytes']
    question = row['question']
    answer = row['multiple_choice_answer']
    
    # Save image for verification
    # img = Image.open(io.BytesIO(image_data))
    # img.save(os.path.join(output_dir, f"sample_{idx}.jpg"))
    
    b64_img = get_base64_image(image_data)
    
    html_content.append(f"""
    <div class="sample">
        <img src="data:image/jpeg;base64,{b64_img}" alt="Image {idx}">
        <p><strong>Question ({row['question_type']}):</strong> {question}</p>
        <p><strong>Answer:</strong> {answer}</p>
        <p><em>Image ID: {row['image_id']}</em></p>
    </div>
    """)

html_content.append("</body></html>")

html_path = os.path.join(output_dir, "visualization.html")
with open(html_path, "w", encoding="utf-8") as f:
    f.write("\n".join(html_content))

print(f"Visualization generated at {os.path.abspath(html_path)}")
