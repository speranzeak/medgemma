# 极简版：无增强，单模型，50个epoch
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
from torchvision import transforms
from PIL import Image
import numpy as np

os.environ['TORCH_HOME'] = 'E:/torch_cache'
device = "cuda" if torch.cuda.is_available() else "cpu"

# 数据路径（你的20张标注图）
LABELED_IMG_DIR = "E:/clipdata/cataract"
LABELED_MASK_DIR = "E:/clipdata/clipmask"

# 预处理：只Resize和ToTensor，无增强
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])

class SimpleDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transform):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = [f for f in os.listdir(img_dir) if f.lower().endswith(('.png','.jpg','.jpeg'))]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name.replace('.jpg','.png').replace('.jpeg','.png'))

        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')

        image = self.transform(image)
        mask = np.array(mask) / 255.0
        mask = torch.from_numpy(mask).float().unsqueeze(0)
        from torchvision.transforms import functional as F_tv
        mask = F_tv.resize(mask, (256,256), interpolation=F_tv.InterpolationMode.NEAREST)
        return image, mask

dataset = SimpleDataset(LABELED_IMG_DIR, LABELED_MASK_DIR, transform)
loader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0)

# 单模型
model = smp.Unet('resnet34', encoder_weights='imagenet', classes=1).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.BCEWithLogitsLoss()

print("开始训练...")
for epoch in range(50):
    model.train()
    total_loss = 0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        pred = model(images)
        loss = criterion(pred, masks)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
    avg_loss = total_loss / len(loader)
    print(f"Epoch {epoch+1}/50, Loss: {avg_loss:.4f}")

os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/simple_unet_50epoch.pth")
print("模型已保存")