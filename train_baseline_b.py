import os
os.environ['TORCH_HOME'] = 'E:/torch_cache'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 加这行
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

# 导入你的增强模块
from verify_enhance import enhance_image

# ==================== 配置 ====================
IMG_DIR = "E:/clipdata/cataract"
MASK_DIR = "E:/clipdata/clipmask_fixed"
BATCH_SIZE = 4
EPOCHS = 100
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 增强参数
ENHANCE_PARAMS = {
    'clip_limit': 1.5,
    'gamma': 1.0,
    'brightness_scale': 1.0,
    'mix_ratio': 0.9
}

# ==================== 数据集 ====================
class CataractDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transform=None, enhance=True):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.enhance = enhance
        
        self.img_files = [f for f in os.listdir(img_dir) 
                         if f.endswith(('.png', '.jpg', '.jpeg'))]
        print(f"找到 {len(self.img_files)} 张图片")
    
    def __len__(self):
        return len(self.img_files)
    
    def __getitem__(self, idx):
        img_name = self.img_files[idx]
        img_path = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name.replace('.jpg', '.png'))
        
        # 加载
        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')
        
        # 应用你的增强
        if self.enhance:
            image = enhance_image(image, **ENHANCE_PARAMS)
        
        # 数据增强
        if self.transform:
            image = self.transform(image)
        
        # mask处理：resize + 归一化
        mask = np.array(mask)
        mask = (mask > 0).astype(np.float32)  # 0或1
        mask = torch.from_numpy(mask).unsqueeze(0)
        # resize到256x256
        mask = F.interpolate(mask.unsqueeze(0), size=(256, 256), 
                            mode='nearest').squeeze(0)
        
        return image, mask, img_name

# 数据增强
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                        std=[0.229, 0.224, 0.225])
])

# 创建数据集
dataset = CataractDataset(IMG_DIR, MASK_DIR, transform=train_transform, enhance=True)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

# ==================== 模型 ====================
model = smp.Unet(
    encoder_name='resnet50',
    encoder_weights='imagenet',
    in_channels=3,
    classes=1
).to(DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# ==================== 损失函数（关键：处理类别不平衡） ====================
class DiceBCELoss(nn.Module):
    def __init__(self, pos_weight=10.0):
        super().__init__()
        self.pos_weight = pos_weight
        
    def forward(self, pred, target):
        # BCE with pos_weight
        bce = F.binary_cross_entropy_with_logits(
            pred, target, 
            pos_weight=torch.tensor(self.pos_weight).to(pred.device)
        )
        
        # Dice
        pred_prob = torch.sigmoid(pred)
        smooth = 1e-6
        intersection = (pred_prob * target).sum()
        dice = (2. * intersection + smooth) / (pred_prob.sum() + target.sum() + smooth)
        
        return bce + (1 - dice)

criterion = DiceBCELoss(pos_weight=10.0)  # 前景权重10倍

# ==================== 训练 ====================
os.makedirs("models", exist_ok=True)
os.makedirs("vis", exist_ok=True)

def visualize_prediction(model, sample_img_path, epoch):
    """可视化预测结果"""
    model.eval()
    with torch.no_grad():
        img = Image.open(sample_img_path).convert('RGB')
        img_enhanced = enhance_image(img, **ENHANCE_PARAMS)
        
        input_tensor = train_transform(img_enhanced).unsqueeze(0).to(DEVICE)
        pred = torch.sigmoid(model(input_tensor))
        pred = pred.cpu().numpy()[0, 0]
        
        # 二值化
        pred_binary = (pred > 0.5).astype(np.uint8) * 255
        
        # 保存
        plt.figure(figsize=(12, 4))
        plt.subplot(131)
        plt.imshow(img)
        plt.title('Original')
        plt.axis('off')
        
        plt.subplot(132)
        plt.imshow(pred, cmap='gray')
        plt.title(f'Prediction (Epoch {epoch})')
        plt.axis('off')
        
        plt.subplot(133)
        plt.imshow(pred_binary, cmap='gray')
        plt.title('Binary')
        plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(f"vis1/epoch_{epoch:03d}.png")
        plt.close()
    
    model.train()

# 训练循环
best_loss = float('inf')

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}")
    for images, masks, _ in pbar:
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)
        
        # 前向
        pred = model(images)
        loss = criterion(pred, masks)
        
        # 反向
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / len(dataloader)
    print(f"Epoch {epoch+1}: Loss = {avg_loss:.4f}")
    
    # 保存最佳模型
    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(model.state_dict(), "models/best_model_b.pth")
        print(f"  -> 保存最佳模型 (loss={avg_loss:.4f})")
    
    # 每10个epoch可视化
    if epoch % 10 == 0:
        sample = os.path.join(IMG_DIR, dataset.img_files[0])
        visualize_prediction(model, sample, epoch)

print(f"\n训练完成！最佳损失: {best_loss:.4f}")