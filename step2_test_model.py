import os
import torch
from transformers import AutoProcessor, Gemma3ForConditionalGeneration
from PIL import Image
import json

# 路径配置
MEDGEMMA_PATH = "E:/AI_models/medgemma-local"       # 你的MedGemma路径
LABEL_FILE = "./step1_output/labels.json"            # 第一步生成的标签文件
CATARACT_DIR = "E:/cataractdata/processed_images/train/cataract"
NORMAL_DIR = "E:/cataractdata/processed_images/train/normal"

# 加载模型
model = Gemma3ForConditionalGeneration.from_pretrained(
    MEDGEMMA_PATH,
    torch_dtype=torch.float16,
    device_map="auto"
)
processor = AutoProcessor.from_pretrained(MEDGEMMA_PATH)

# 加载标签并取第一个样本
with open(LABEL_FILE, 'r') as f:
    labels = json.load(f)
first_key = list(labels.keys())[0]   # 例如 "cataract\\001.jpg"
text = labels[first_key]

# 使用 os.path.split 分割路径和文件名
dir_name, img_name = os.path.split(first_key)
print(f"目录: {dir_name}, 文件名: {img_name}")

# 根据目录名确定实际路径
if dir_name == "cataract":
    img_path = os.path.join(CATARACT_DIR, img_name)
else:
    img_path = os.path.join(NORMAL_DIR, img_name)

print(f"测试图片: {img_path}")
print(f"对应文本: {text}")

# 加载真实图片
try:
    image = Image.open(img_path).convert('RGB')
    print("图片加载成功，尺寸:", image.size)
except Exception as e:
    print("图片加载失败:", e)
    exit()

# 构造对话消息
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": text}
        ]
    }
]
# 应用模板生成 prompt
prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print("生成的 prompt:", prompt)

# 用 processor 处理图片和 prompt
inputs = processor(text=prompt, images=image, return_tensors="pt", padding=True, truncation=True)
inputs = {k: v.to(model.device) for k, v in inputs.items()}

print("input_ids shape:", inputs["input_ids"].shape)
print("pixel_values shape:", inputs["pixel_values"].shape)

# 尝试一次前向传播
with torch.no_grad():
    outputs = model(**inputs)
    print("前向传播成功！loss (should be None):", outputs.loss)

print("测试完成，如果没有报错，说明真实图片也能正常处理。")