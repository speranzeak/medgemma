import os
os.environ['TORCH_HOME'] = 'E:/torch_cache'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm

# 导入你的图像增强模块（如果训练时用了增强）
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
    print("未找到增强模块，将不使用图像增强")
    USE_ENHANCE = False
    ENHANCE_PARAMS = None

# ==================== 配置 ====================
# 标注数据路径（20张）
LABELED_IMG_DIR = "E:/clipdata/cataract"
LABELED_MASK_DIR = "E:/clipdata/clipmask_fixed"

# 未标注图片路径（471张）
UNLABELED_IMG_DIR = "E:/cataractdata/processed_images/train/cataract"

# 已训练好的模型权重路径（根据你的实际文件名调整）
MODEL_A_PATH = "models/best_model_a.pth"   # ResNet34
MODEL_B_PATH = "models/best_model_b.pth"   # ResNet50

# 训练参数
BATCH_SIZE = 2
EPOCHS = 50
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 交互参数
CONF_THRESHOLD = 0.8      # 置信度阈值（稳定像素门槛）
PSEUDO_WEIGHT = 0.5       # 交互损失权重

# 数据增强（训练时使用）
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ==================== 数据集 ====================
class DualDataset(Dataset):
    def __init__(self, labeled_img_dir, labeled_mask_dir, unlabeled_img_dir):
        self.data = []
        # 标注数据
        for f in os.listdir(labeled_img_dir):
            if f.lower().endswith(('.png','.jpg','.jpeg')):
                img_path = os.path.join(labeled_img_dir, f)
                mask_name = f.replace('.jpg','.png').replace('.jpeg','.png')
                mask_path = os.path.join(labeled_mask_dir, mask_name)
                if os.path.exists(mask_path):
                    self.data.append(('labeled', img_path, mask_path))
        # 未标注数据
        for f in os.listdir(unlabeled_img_dir):
            if f.lower().endswith(('.png','.jpg','.jpeg')):
                img_path = os.path.join(unlabeled_img_dir, f)
                self.data.append(('unlabeled', img_path, None))
        print(f"数据集：标注 {sum(1 for d in self.data if d[0]=='labeled')}，未标注 {sum(1 for d in self.data if d[0]=='unlabeled')}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        typ, img_path, mask_path = self.data[idx]
        image = Image.open(img_path).convert('RGB')
        # 应用增强（如果启用）
        if USE_ENHANCE and ENHANCE_PARAMS:
            image = enhance_image(image, **ENHANCE_PARAMS)
        image = train_transform(image)

        if typ == 'labeled':
            mask = Image.open(mask_path).convert('L')
            mask = np.array(mask) / 255.0
            mask = torch.from_numpy(mask).float().unsqueeze(0)
            mask = F.interpolate(mask.unsqueeze(0), size=(256,256), mode='nearest').squeeze(0)
            return image, mask, torch.tensor(1)  # 1表示有真值
        else:
            return image, torch.zeros((1,256,256)), torch.tensor(0)  # 占位

# 创建数据加载器
dataset = DualDataset(LABELED_IMG_DIR, LABELED_MASK_DIR, UNLABELED_IMG_DIR)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

# ==================== 加载已有模型 ====================
print("加载已训练好的模型...")
model_a = smp.Unet('resnet34', encoder_weights=None, classes=1).to(DEVICE)
model_b = smp.Unet('resnet50', encoder_weights=None, classes=1).to(DEVICE)

model_a.load_state_dict(torch.load(MODEL_A_PATH, map_location=DEVICE))
model_b.load_state_dict(torch.load(MODEL_B_PATH, map_location=DEVICE))
print("模型加载成功！")

optimizer_a = torch.optim.Adam(model_a.parameters(), lr=LR)
optimizer_b = torch.optim.Adam(model_b.parameters(), lr=LR)
criterion = nn.BCEWithLogitsLoss()

# ==================== 交互训练 ====================
os.makedirs("models", exist_ok=True)

for epoch in range(EPOCHS):
    model_a.train()
    model_b.train()
    total_loss_a = 0
    total_loss_b = 0
    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}")
    for images, masks, has_gt in pbar:
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)
        has_gt = has_gt.to(DEVICE).bool()

        pred_a = model_a(images)
        pred_b = model_b(images)

        # ---------- 有监督损失（标注数据）----------
        loss_sup_a = criterion(pred_a[has_gt], masks[has_gt]) if has_gt.any() else torch.tensor(0.0).to(DEVICE)
        loss_sup_b = criterion(pred_b[has_gt], masks[has_gt]) if has_gt.any() else torch.tensor(0.0).to(DEVICE)

        # ---------- 像素稳定性判断与交互监督（未标注数据）----------
        unlabeled = ~has_gt
        loss_unsup_a = torch.tensor(0.0).to(DEVICE)
        loss_unsup_b = torch.tensor(0.0).to(DEVICE)
        if unlabeled.any():
            prob_a = torch.sigmoid(pred_a[unlabeled])
            prob_b = torch.sigmoid(pred_b[unlabeled])

            # 计算每个像素的置信度
            conf_a = torch.max(prob_a, 1 - prob_a)
            conf_b = torch.max(prob_b, 1 - prob_b)

            # 找出稳定像素：置信度高于阈值
            stable_a = (conf_a > CONF_THRESHOLD)
            stable_b = (conf_b > CONF_THRESHOLD)

            # 用模型A的稳定像素监督模型B
            if stable_a.any():
                pseudo_a = prob_a.detach()          # 停止A的梯度
                loss_unsup_a = F.mse_loss(prob_b[stable_a], pseudo_a[stable_a])

            # 用模型B的稳定像素监督模型A
            if stable_b.any():
                pseudo_b = prob_b.detach()
                loss_unsup_b = F.mse_loss(prob_a[stable_b], pseudo_b[stable_b])

        # 总损失
        loss_a = loss_sup_a + PSEUDO_WEIGHT * loss_unsup_a
        loss_b = loss_sup_b + PSEUDO_WEIGHT * loss_unsup_b

        # 反向传播
        optimizer_a.zero_grad()
        optimizer_b.zero_grad()
        loss_a.backward(retain_graph=True)
        loss_b.backward()
        torch.nn.utils.clip_grad_norm_(model_a.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(model_b.parameters(), max_norm=1.0)
        optimizer_a.step()
        optimizer_b.step()

        total_loss_a += loss_a.item()
        total_loss_b += loss_b.item()
        pbar.set_postfix({'loss_a': f'{loss_a.item():.4f}', 'loss_b': f'{loss_b.item():.4f}'})

    print(f"Epoch {epoch+1}: avg loss A = {total_loss_a/len(dataloader):.4f}, B = {total_loss_b/len(dataloader):.4f}")

    # 每10个epoch保存一次
    if (epoch+1) % 10 == 0:
        torch.save(model_a.state_dict(), f"models/dual_a_epoch{epoch+1}.pth")
        torch.save(model_b.state_dict(), f"models/dual_b_epoch{epoch+1}.pth")

# 保存最终模型
torch.save(model_a.state_dict(), "models/dual_a_final.pth")
torch.save(model_b.state_dict(), "models/dual_b_final.pth")
print("训练完成！最终模型已保存。")