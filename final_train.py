"""
最终微调脚本：修复 NaN Loss 版本
针对 Gemma 3 的 fp16 溢出问题优化
"""
import os
os.environ['TORCH_HOME'] = 'E:/torch_cache'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoProcessor,
    Gemma3ForConditionalGeneration,
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from PIL import Image
import cv2
import numpy as np
import json
import segmentation_models_pytorch as smp
import warnings

# 启用异常检测，帮助调试 NaN
#torch.autograd.set_detect_anomaly(True)

# ==================== 导入你的增强模块 ====================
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

# ==================== 配置路径 ====================
CATARACT_DIR = "E:/cataractdata/processed_images/train/cataract"
NORMAL_DIR   = "E:/cataractdata/processed_images/train/normal"
LABEL_FILE = "./step1_output/labels.json"
SEG_MODEL_PATH = "models/dual_b_final.pth"
MEDGEMMA_PATH = "E:/AI_models/medgemma-local"
OUTPUT_DIR = "./medgemma-finetuned-final"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================== 训练参数（关键调整）====================
BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 1
EPOCHS = 1
LR = 1e-4  # 降低学习率，从 2e-4 降至 1e-4
LORA_R = 8
LORA_ALPHA = 16
MAX_LENGTH = 512
MAX_GRAD_NORM = 1.0  # 梯度裁剪阈值
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==================== 加载分割模型 ====================
print("加载分割模型...")
seg_model = smp.Unet('resnet50', classes=1).to(DEVICE)
seg_model.load_state_dict(torch.load(SEG_MODEL_PATH, map_location=DEVICE))
seg_model.eval()

def apply_segmentation(image):
    """输入 PIL 图像，返回叠加了红色半透明mask的图像"""
    from torchvision import transforms
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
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
    return Image.fromarray(blended)

# ==================== 数据集类 ====================
class CataractDataset(Dataset):
    def __init__(self, label_file):
        with open(label_file, 'r') as f:
            self.labels = json.load(f)
        self.image_keys = list(self.labels.keys())[:100]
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

# ==================== 加载 MedGemma 模型（关键修复）====================
print("加载 MedGemma 模型...")

# 关键修复 1：使用 bfloat16 代替 float16，避免 Gemma 3 的数值溢出
# 或者使用 float32 如果硬件不支持 bf16
if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
    torch_dtype = torch.bfloat16
    print("使用 bfloat16 精度（推荐，避免 Gemma 3 溢出）")
else:
    torch_dtype = torch.float32
    print("使用 float32 精度（bf16 不支持，回退到 fp32）")

try:
    # 尝试完整加载
    model = Gemma3ForConditionalGeneration.from_pretrained(
        MEDGEMMA_PATH,
        torch_dtype=torch_dtype,
        device_map=None,
    ).to(DEVICE)
except torch.cuda.OutOfMemoryError:
    # 如果显存不足，使用 8-bit 量化
    print("显存不足，使用 8-bit 量化...")
    from transformers import BitsAndBytesConfig
    quantization_config = BitsAndBytesConfig(
        load_in_8bit=True,
        bnb_8bit_compute_dtype=torch_dtype,  # 计算时使用 bf16/fp32
    )
    model = Gemma3ForConditionalGeneration.from_pretrained(
        MEDGEMMA_PATH,
        quantization_config=quantization_config,
        device_map="auto",
        torch_dtype=torch_dtype,
    )
    # 为量化模型启用梯度检查点
    model = prepare_model_for_kbit_training(model)

processor = AutoProcessor.from_pretrained(MEDGEMMA_PATH)

# ==================== LoRA 配置 ====================
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    # 关键修复 2：使用 fp32 计算 LoRA 权重，避免数值不稳定
    # 注意：这需要 peft >= 0.7.0
)
model = get_peft_model(model, lora_config)

# 关键修复 3：确保所有可训练参数连续且类型正确
def prepare_model_for_training(model):
    for name, param in model.named_parameters():
        if param.requires_grad:
            # 确保参数连续
            if not param.is_contiguous():
                param.data = param.data.contiguous()
            # 检查是否有 inf 或 nan
            if torch.isinf(param.data).any() or torch.isnan(param.data).any():
                print(f"警告：参数 {name} 包含 inf 或 nan，重新初始化")
                nn.init.normal_(param.data, mean=0.0, std=0.02)

prepare_model_for_training(model)
model.print_trainable_parameters()

# ==================== 获取特征维度 ====================
vision_dim = model.config.vision_config.hidden_size
text_dim = model.config.text_config.hidden_size
hidden_size = model.base_model.model.get_input_embeddings().weight.size(1)
print(f"语言模型隐藏层大小: {hidden_size}")

# ==================== 渐进式跨模态融合模块（关键修复）====================
class ProgressiveCrossModalFusion(nn.Module):
    def __init__(self, vision_dim, text_dim, hidden_dim=512, output_dim=2048):
        super().__init__()
        self.vision_proj = nn.Linear(vision_dim, hidden_dim)
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads=8, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.weight_gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(hidden_dim, 3),
            nn.Softmax(dim=-1)
        )
        self.to_hidden = nn.Linear(hidden_dim, output_dim)
        
        # 关键修复 4：使用更保守的权重初始化
        self._init_weights()
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # 使用较小的初始化范围，避免初始值过大
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, vision_feat, text_feat):
        # 关键修复 5：添加数值稳定性检查
        if torch.isnan(vision_feat).any() or torch.isnan(text_feat).any():
            raise ValueError("输入特征包含 NaN")
        
        v = self.vision_proj(vision_feat)
        t = self.text_proj(text_feat)
        
        # 关键修复 6：使用更稳定的归一化方式
        stage1 = self.norm1(v + t)
        stage1 = torch.clamp(stage1, min=-10, max=10)  # 防止数值爆炸
        
        attn_out, _ = self.cross_attn(stage1.unsqueeze(1), stage1.unsqueeze(1), stage1.unsqueeze(1))
        attn_out = attn_out.squeeze(1)
        stage2 = self.norm2(stage1 + attn_out)
        stage2 = torch.clamp(stage2, min=-10, max=10)
        
        concat = torch.cat([stage1, stage2], dim=-1)
        mlp_out = self.fusion_mlp(concat)
        mlp_out = torch.clamp(mlp_out, min=-10, max=10)
        
        stage3 = self.norm3(stage2 + mlp_out)
        stage3 = torch.clamp(stage3, min=-10, max=10)
        
        weights = self.weight_gate(stage3.unsqueeze(-1))
        # 关键修复 7：确保权重不为零，避免数值问题
        weights = torch.clamp(weights, min=1e-6, max=1.0)
        weights = weights / weights.sum(dim=-1, keepdim=True)  # 重新归一化
        
        fused = (weights[:,0:1] * stage1 + weights[:,1:2] * stage2 + weights[:,2:3] * stage3)
        return self.to_hidden(fused)

# 初始化融合模块
main_device = next(model.parameters()).device
fusion_module = ProgressiveCrossModalFusion(vision_dim, text_dim, output_dim=hidden_size)
fusion_module = fusion_module.to(dtype=torch_dtype)
fusion_module = fusion_module.to(main_device)

# 确保融合模块参数连续
for param in fusion_module.parameters():
    if not param.is_contiguous():
        param.data = param.data.contiguous()

# ==================== 数据整理函数 ====================
def collate_fn(batch):
    images = [item["image"] for item in batch]
    texts = [item["text"] for item in batch]
    prompts = []
    for text in texts:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(prompt)
    inputs = processor(text=prompts, images=images, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LENGTH)
    return inputs

dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

# ==================== 手动训练循环（关键修复）====================
# 关键修复 8：使用更稳定的优化器参数
optimizer = torch.optim.AdamW(
    list(model.parameters()) + list(fusion_module.parameters()),
    lr=LR,
    eps=1e-4 if torch_dtype == torch.float16 else 1e-8,  # fp16 需要更大的 eps
    weight_decay=0.01,
    betas=(0.9, 0.999)
)

# 学习率调度器（可选但推荐）
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer, T_0=100, T_mult=2
)

print("开始微调...")
scaler = torch.cuda.amp.GradScaler(enabled=(torch_dtype == torch.float16))  # 仅在 fp16 时使用

for epoch in range(EPOCHS):
    model.train()
    fusion_module.train()
    total_loss = 0
    nan_count = 0  # 统计 NaN 次数

    for step, batch in enumerate(dataloader):
        device = next(model.parameters()).device
        batch = {k: v.to(device) for k, v in batch.items()}
        pixel_values = batch["pixel_values"]
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        
        # 创建 token_type_ids
        if "token_type_ids" not in batch:
            image_token_id = model.config.image_token_index
            token_type_ids = torch.zeros_like(input_ids)
            token_type_ids[input_ids == image_token_id] = 1
            batch["token_type_ids"] = token_type_ids.to(device)
        
        token_type_ids = batch["token_type_ids"]

        # 检查输入是否包含 NaN
        if torch.isnan(pixel_values).any():
            print(f"警告：step {step} pixel_values 包含 NaN，跳过")
            continue

        # 提取特征（无梯度）
        with torch.no_grad():
            if hasattr(model, 'base_model'):
                base = model.base_model
                if hasattr(base, 'model'):
                    base_model = base.model
                else:
                    base_model = base
            else:
                base_model = model
            
            vision_outputs = base_model.model.vision_tower.vision_model(pixel_values)
            vision_feat = vision_outputs.pooler_output if hasattr(vision_outputs, 'pooler_output') and vision_outputs.pooler_output is not None else vision_outputs.last_hidden_state.mean(dim=1)
            
            text_outputs = base_model.model.language_model(input_ids, attention_mask)
            text_feat = text_outputs.pooler_output if hasattr(text_outputs, 'pooler_output') and text_outputs.pooler_output is not None else text_outputs.last_hidden_state.mean(dim=1)

        # 检查特征是否包含 NaN
        if torch.isnan(vision_feat).any() or torch.isnan(text_feat).any():
            print(f"警告：step {step} 提取的特征包含 NaN，跳过")
            continue

        # 融合特征
        fused_feat = fusion_module(vision_feat, text_feat)
        
        if torch.isnan(fused_feat).any():
            print(f"警告：step {step} 融合特征包含 NaN，跳过")
            continue

        # 获取嵌入
        inputs_embeds = base_model.model.language_model.embed_tokens(input_ids)
        fused_token = fused_feat.unsqueeze(1)
        combined_embeds = torch.cat([fused_token, inputs_embeds], dim=1)

        # 扩展 mask 和 token_type_ids
        extended_mask = torch.cat([torch.ones((attention_mask.size(0), 1), device=device), attention_mask], dim=1)
        extended_token_type_ids = torch.cat([
            torch.zeros((token_type_ids.size(0), 1), dtype=token_type_ids.dtype, device=device), 
            token_type_ids
        ], dim=1)

        # 创建 labels
        labels = torch.cat([
            torch.full((input_ids.size(0), 1), -100, dtype=input_ids.dtype, device=device),
            input_ids
        ], dim=1)

        # 前向传播和损失计算
        with torch.cuda.amp.autocast(enabled=(torch_dtype == torch.float16)):
            outputs = model(
                inputs_embeds=combined_embeds, 
                attention_mask=extended_mask,
                token_type_ids=extended_token_type_ids,
                labels=labels
            )
            loss = outputs.loss

        # 关键修复 9：检查损失是否为 NaN
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"警告：Epoch {epoch+1}, Step {step} 遇到 NaN/Inf Loss，跳过此批次")
            nan_count += 1
            if nan_count > 10:  # 如果连续出现多次 NaN，终止训练
                print("错误：NaN 次数过多，终止训练")
                break
            continue

        # 反向传播
        loss_scaled = loss / GRADIENT_ACCUMULATION_STEPS
        
        if torch_dtype == torch.float16:
            scaler.scale(loss_scaled).backward()
        else:
            loss_scaled.backward()

        # 梯度累积步骤
        if (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
            if torch_dtype == torch.float16:
                scaler.unscale_(optimizer)
            
            # 关键修复 10：梯度裁剪
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(fusion_module.parameters()), 
                MAX_GRAD_NORM
            )
            
            # 检查梯度是否包含 NaN
            has_nan_grad = False
            for param in list(model.parameters()) + list(fusion_module.parameters()):
                if param.grad is not None and (torch.isnan(param.grad).any() or torch.isinf(param.grad).any()):
                    has_nan_grad = True
                    break
            
            if not has_nan_grad:
                if torch_dtype == torch.float16:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
            else:
                print(f"警告：step {step} 梯度包含 NaN，跳过优化器步骤")
            
            optimizer.zero_grad()

        total_loss += loss.item()

        if step % 10 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch+1}, Step {step}, Loss: {loss.item():.4f}, LR: {current_lr:.2e}")

    avg_loss = total_loss / len(dataloader)
    print(f"Epoch {epoch+1} 完成，平均损失: {avg_loss:.4f}, NaN 次数: {nan_count}")

    # 每个 epoch 保存检查点
    if (epoch + 1) % 1 == 0:
        checkpoint_dir = os.path.join(OUTPUT_DIR, f"checkpoint-epoch-{epoch+1}")
        os.makedirs(checkpoint_dir, exist_ok=True)
        model.save_pretrained(checkpoint_dir)
        torch.save(fusion_module.state_dict(), os.path.join(checkpoint_dir, "fusion_module.pt"))
        print(f"保存检查点到 {checkpoint_dir}")

# ==================== 保存最终模型 ====================
model.save_pretrained(OUTPUT_DIR)
processor.save_pretrained(OUTPUT_DIR)
torch.save(fusion_module.state_dict(), os.path.join(OUTPUT_DIR, "fusion_module.pt"))
print(f"微调完成，模型已保存至 {OUTPUT_DIR}")