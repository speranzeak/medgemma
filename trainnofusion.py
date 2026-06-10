"""
最终简化版训练脚本：图像增强 + 分割提示 + LoRA微调（无自定义融合模块）
手动循环，确保兼容性
"""
import os
os.environ['TORCH_HOME'] = 'E:/torch_cache'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoProcessor, Gemma3ForConditionalGeneration
from peft import LoraConfig, get_peft_model, TaskType
from PIL import Image
import cv2
import numpy as np
import json
import segmentation_models_pytorch as smp

# 导入增强模块
try:
    from verify_enhance import enhance_image
    USE_ENHANCE = True
    ENHANCE_PARAMS = {
        'clip_limit': 1.5,
        'gamma': 1.0,
        'brightness_scale': 1.0,
        'mix_ratio': 0.9
    }
except ImportError:
    print("未找到 verify_enhance.py，将不使用图像增强")
    USE_ENHANCE = False
    ENHANCE_PARAMS = None

# ==================== 路径配置（请修改）====================
CATARACT_DIR = "E:/cataractdata/processed_images/train/cataract"
NORMAL_DIR   = "E:/cataractdata/processed_images/train/normal"
LABEL_FILE = "./step1_output/labels.json"
SEG_MODEL_PATH = "models/dual_b_final.pth"
MEDGEMMA_PATH = "E:/AI_models/medgemma-local"
OUTPUT_DIR = "./medgemma-baseline"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================== 训练参数 ====================
BATCH_SIZE = 1
GRAD_ACCUM = 4
EPOCHS = 50         # 可以增加，比如5
LR = 1e-4
LORA_R = 8
LORA_ALPHA = 16
MAX_LENGTH = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==================== 加载分割模型 ====================
print("加载分割模型...")
seg_model = smp.Unet('resnet50', classes=1).to(DEVICE)
seg_model.load_state_dict(torch.load(SEG_MODEL_PATH, map_location=DEVICE))
seg_model.eval()

def apply_segmentation(image):
    from torchvision import transforms
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # 【改动1】添加归一化
    ])
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        pred = torch.sigmoid(seg_model(input_tensor)).cpu().numpy()[0, 0]
    mask = (pred > 0.5).astype(np.uint8)
    mask = cv2.resize(mask, (image.width, image.height), interpolation=cv2.INTER_NEAREST)
    img_np = np.array(image)
    overlay = img_np.copy()
    overlay[mask == 1] = [255, 0, 0]
    blended = cv2.addWeighted(img_np, 0.7, overlay, 0.3, 0)
    blended = np.clip(blended, 0, 255).astype(np.uint8)  # 【改动2】裁剪数值范围
    return Image.fromarray(blended)

# ==================== 数据集 ====================
class CataractDataset(Dataset):
    def __init__(self, label_file):
        with open(label_file, 'r') as f:
            self.labels = json.load(f)
        self.image_keys = list(self.labels.keys())[:1]  # 先用100张测试，可改为全部
        self.cataract_dir = CATARACT_DIR
        self.normal_dir = NORMAL_DIR

    def __len__(self):
        return len(self.image_keys)

    def __getitem__(self, idx):
        key = self.image_keys[idx]
        text = self.labels[key]
        dir_name, img_name = os.path.split(key)
        if dir_name == "cataract":
            img_path = os.path.join(self.cataract_dir, img_name)
        else:
            img_path = os.path.join(self.normal_dir, img_name)

        image = Image.open(img_path).convert('RGB')
        if USE_ENHANCE and ENHANCE_PARAMS:
            image = enhance_image(image, **ENHANCE_PARAMS)
        image = apply_segmentation(image)
        return {"image": image, "text": text}

dataset = CataractDataset(LABEL_FILE)

# ==================== 加载 MedGemma ====================
print("加载 MedGemma 模型...")
model = Gemma3ForConditionalGeneration.from_pretrained(
    MEDGEMMA_PATH,
    torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32,  # 【改动3】BF16或FP32，不用FP16
    device_map=None
).to(DEVICE)
processor = AutoProcessor.from_pretrained(MEDGEMMA_PATH)

# ==================== LoRA ====================
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ==================== collate_fn ====================
def collate_fn(batch):
    images = [item["image"] for item in batch]
    texts = [item["text"] for item in batch]
    prompts = []
    for text in texts:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(prompt)
    inputs = processor(text=prompts, images=images, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LENGTH)
    # 添加labels字段，与input_ids相同（模型会自动处理移位）
    inputs["labels"] = inputs["input_ids"].clone()
    return inputs

dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

# ==================== 手动训练循环 ====================
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
model.train()
global_step = 0
for epoch in range(EPOCHS):
    for batch in dataloader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss
        if loss is None:
            print("警告：loss 为 None，跳过")
            continue
        loss = loss / GRAD_ACCUM
        loss.backward()

        if (global_step + 1) % GRAD_ACCUM == 0:
            optimizer.step()
            optimizer.zero_grad()

        if global_step % 10 == 0:
            print(f"Epoch {epoch+1}, Step {global_step}, Loss: {loss.item() * GRAD_ACCUM:.4f}")

        global_step += 1
        if global_step >= 500:  # 设置一个上限，避免太长
            break
    if global_step >= 500:
        break

# 保存
model.save_pretrained(OUTPUT_DIR)
processor.save_pretrained(OUTPUT_DIR)
print(f"训练完成，模型已保存至 {OUTPUT_DIR}")