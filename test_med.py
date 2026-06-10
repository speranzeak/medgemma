from transformers import pipeline
from PIL import Image
import torch

model_path = "./medgemma-local"
pipe = pipeline(
    "image-text-to-text",
    model=model_path,
    torch_dtype=torch.bfloat16,
    device="cuda" if torch.cuda.is_available() else "cpu"
)

image_path = r"E:\PythonProject9\data\processed_images\test\cataract\image_246.png"
image = Image.open(image_path).convert("RGB")

messages = [{
    "role": "user",
    "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": "请描述这张眼睛图像，判断是否存在白内障。"}
    ]
}]

out = pipe(messages, max_new_tokens=200)
print("诊断结果：", out[0]["generated_text"][-1]["content"])