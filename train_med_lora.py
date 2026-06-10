# ================================
# 安装依赖（Colab 中运行）
# ================================


import os
import torch
import torch.nn as nn
from transformers import (
    AutoProcessor,
    Gemma3ForConditionalGeneration,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset
from PIL import Image
import cv2
import numpy as np
from scipy import interpolate
from scipy.signal import argrelextrema
import matplotlib.pyplot as plt

# ================================
# 算法1：NLEMD+Retinex 图像增强（基本实现）
# ================================
class NLEMD:
    """邻域限制经验模态分解 - 一维信号实现，用于二维图像"""
    def __init__(self, max_sift=10, tol=1e-4):
        self.max_sift = max_sift
        self.tol = tol

    def find_extrema(self, signal):
        maxima = argrelextrema(signal, np.greater)[0]
        minima = argrelextrema(signal, np.less)[0]
        return maxima, minima

    def interpolate_envelope(self, points, values, x_range):
        if len(points) < 4:
            return np.ones_like(x_range) * np.mean(values)
        tck = interpolate.splrep(points, values, s=0)
        return interpolate.splev(x_range, tck)

    def sift(self, signal):
        prev = signal.copy()
        for _ in range(self.max_sift):
            max_idx, min_idx = self.find_extrema(prev)
            if len(max_idx) < 2 or len(min_idx) < 2:
                break
            x = np.arange(len(prev))
            upper = self.interpolate_envelope(max_idx, prev[max_idx], x)
            lower = self.interpolate_envelope(min_idx, prev[min_idx], x)
            mean = (upper + lower) / 2
            imf = prev - mean
            sd = np.sum(((prev - imf) / (imf + 1e-6))**2)
            if sd < self.tol:
                return imf
            prev = imf
        return prev

    def decompose_2d(self, image, max_imf=1):
        h, w = image.shape
        imfs = []
        residual = image.astype(np.float32).copy()
        for _ in range(max_imf):
            row_imfs = np.zeros_like(residual)
            for i in range(h):
                row_imfs[i] = self.sift(residual[i, :])
            imf = np.zeros_like(residual)
            for j in range(w):
                col = row_imfs[:, j]
                imf_col = self.sift(col)
                imf[:, j] = imf_col
            imfs.append(imf)
            residual -= imf
        return imfs, residual

def retinex_enhance(image):
    img = np.array(image).astype(np.float32) / 255.0
    img_log = np.log(img + 1e-6)
    sigmas = [15, 80, 250]
    result = np.zeros_like(img)
    for sigma in sigmas:
        blur = cv2.GaussianBlur(img, (0, 0), sigma)
        blur_log = np.log(blur + 1e-6)
        result += (img_log - blur_log)
    result = np.exp(result / len(sigmas))
    # 简单色彩恢复
    for c in range(3):
        result[:,:,c] = result[:,:,c] * (img[:,:,c] / (img.sum(axis=2) + 1e-6) + 0.5)
    result = np.clip(result * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(result)

def nlemd_retinex_fusion(image):
    """对输入PIL图像应用 NLEMD+Retinex 增强"""
    gray = np.array(image.convert('L')).astype(np.float32)
    nlemd = NLEMD(max_sift=5)
    imfs, illumination = nlemd.decompose_2d(gray, max_imf=1)
    # 增强光照
    illum_img = Image.fromarray(illumination.astype(np.uint8)).convert('RGB')
    enhanced_illum = retinex_enhance(illum_img)
    # 融合细节
    detail = imfs[0]
    detail_3c = np.stack([detail]*3, axis=-1)
    enhanced = np.array(enhanced_illum).astype(np.float32) + detail_3c * 0.3
    enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)
    return Image.fromarray(enhanced)

# ================================
# 配置参数（根据你的路径修改）
# ================================
MODEL_PATH = "./medgemma-local"          # 如果你把模型上传到Colab，就填对应路径；否则填HuggingFace模型ID，如 "google/medgemma-1.5-4b-it"
DATA_ROOT = "E:/PythonProject9/data/processed_images/train"
OUTPUT_DIR = "./medgemma-finetuned-step1"
BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 4
EPOCHS = 1                               # 先跑1个epoch测试
LR = 2e-4
LORA_R = 8
LORA_ALPHA = 16
MAX_LENGTH = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ================================
# 加载模型和处理器
# ================================
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

model = Gemma3ForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.float16
)
processor = AutoProcessor.from_pretrained(MODEL_PATH)

# LoRA配置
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

# ================================
# 准备数据集（带增强）
# ================================
def prepare_dataset():
    data = []
    class_text = {
        "cataract": "这张眼睛图像显示晶状体混浊，符合白内障特征。建议进一步检查。",
        "normal": "这张眼睛图像显示晶状体透明，未见明显白内障征象。"
    }
    for cls in ["cataract", "normal"]:
        cls_dir = os.path.join(DATA_ROOT, cls)
        if not os.path.isdir(cls_dir):
            continue
        for fname in os.listdir(cls_dir):
            if not fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            img_path = os.path.join(cls_dir, fname)
            data.append({
                "image_path": img_path,
                "text": class_text[cls]
            })
    print(f"数据集大小：{len(data)} 条")
    return Dataset.from_list(data)

dataset = prepare_dataset()

def preprocess_function(examples):
    batch_images = []
    batch_texts = []
    for i in range(len(examples["image_path"])):
        # 读取图像
        image = Image.open(examples["image_path"][i]).convert("RGB")
        # 应用图像增强（算法1）
        image = nlemd_retinex_fusion(image)
        batch_images.append(image)

        messages = [
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": "请描述这张眼睛图像，判断是否存在白内障。"}
            ]},
            {"role": "assistant", "content": [
                {"type": "text", "text": examples["text"][i]}
            ]}
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        batch_texts.append(text)

    inputs = processor(
        images=batch_images,
        text=batch_texts,
        padding="max_length",
        max_length=MAX_LENGTH,
        truncation=True,
        return_tensors="pt"
    )
    return inputs

# ================================
# 训练
# ================================
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    num_train_epochs=EPOCHS,
    learning_rate=LR,
    fp16=True,
    save_steps=500,
    logging_steps=10,
    remove_unused_columns=False,
    dataloader_num_workers=0,
    save_total_limit=2,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=preprocess_function,
    tokenizer=processor.tokenizer,
)

print("开始微调（集成图像增强）...")
trainer.train()

model.save_pretrained(OUTPUT_DIR)
processor.save_pretrained(OUTPUT_DIR)
print(f"模型已保存至 {OUTPUT_DIR}")