# 第五步修改版：仅使用标注数据训练双模型（无交互），保存为原文件名
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
from torchvision import transforms
from PIL import Image
import numpy as np
import os

try:
    from verify_enhance import enhance_image
except ImportError:
    raise ImportError("请确保 verify_enhance.py 存在且包含 enhance_image 函数")

os.environ['TORCH_HOME'] = 'E:/torch_cache'
device = "cuda" if torch.cuda.is_available() else "cpu"

# 数据路径（仅使用标注数据）
LABELED_IMG_DIR = "E:/clipdata/cataract"
LABELED_MASK_DIR = "E:/clipdata/clipmask"
# 注释掉未标注数据路径
# UNLABELED_IMG_DIR = "E:/cataractdata/processed_images/train/cataract"

ENHANCE_PARAMS = {
    'clip_limit': 1.5,
    'gamma': 1.0,
    'brightness_scale': 1.0,
    'mix_ratio': 0.9
}

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])

# 数据集类（仅加载标注数据）
class LabeledDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transform, enhance_params=None):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.enhance_params = enhance_params
        self.images = [f for f in os.listdir(img_dir) if f.lower().endswith(('.png','.jpg','.jpeg'))]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name.replace('.jpg','.png').replace('.jpeg','.png'))

        image = Image.open(img_path).convert('RGB')
        if self.enhance_params:
            image = enhance_image(image, **self.enhance_params)
        image = self.transform(image)

        mask = Image.open(mask_path).convert('L')
        mask = np.array(mask) / 255.0
        mask = torch.from_numpy(mask).float().unsqueeze(0)
        from torchvision.transforms import functional as F_tv
        mask = F_tv.resize(mask, (256,256), interpolation=F_tv.InterpolationMode.NEAREST)
        return image, mask

# 创建数据集和加载器
dataset = LabeledDataset(LABELED_IMG_DIR, LABELED_MASK_DIR, transform, ENHANCE_PARAMS)
loader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0)

# 构建两个模型
model_a = smp.Unet('resnet34', encoder_weights='imagenet', classes=1).to(device)
model_b = smp.Unet('resnet50', encoder_weights='imagenet', classes=1).to(device)

optimizer_a = torch.optim.Adam(model_a.parameters(), lr=1e-5)
optimizer_b = torch.optim.Adam(model_b.parameters(), lr=1e-5)
criterion = nn.BCEWithLogitsLoss()

# 训练循环（仅监督学习）
for epoch in range(5):
    model_a.train()
    model_b.train()
    total_loss_a = 0
    total_loss_b = 0

    for i, (images, masks) in enumerate(loader):
        images, masks = images.to(device), masks.to(device)

        pred_a = model_a(images)
        pred_b = model_b(images)

        loss_a = criterion(pred_a, masks)
        loss_b = criterion(pred_b, masks)

        optimizer_a.zero_grad()
        loss_a.backward()
        torch.nn.utils.clip_grad_norm_(model_a.parameters(), max_norm=1.0)
        optimizer_a.step()

        optimizer_b.zero_grad()
        loss_b.backward()
        torch.nn.utils.clip_grad_norm_(model_b.parameters(), max_norm=1.0)
        optimizer_b.step()

        total_loss_a += loss_a.item()
        total_loss_b += loss_b.item()

        print(f"Epoch {epoch}, batch {i}, loss_a: {loss_a.item():.4f}, loss_b: {loss_b.item():.4f}")

    print(f"Epoch {epoch} 平均损失 - A: {total_loss_a/len(loader):.4f}, B: {total_loss_b/len(loader):.4f}")

# 保存模型，使用原文件名以便测试脚本直接加载
os.makedirs("models", exist_ok=True)
torch.save(model_a.state_dict(), "models/model_a_final.pth")
torch.save(model_b.state_dict(), "models/model_b_final.pth")
print("基线模型已保存至 models/ 文件夹，文件名与原交互模型相同")