import os
import json
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import torch
import segmentation_models_pytorch as smp

# ==================== 配置路径（请修改为你的实际路径）====================
CATARACT_DIR = "E:/cataractdata/processed_images/train/cataract"
NORMAL_DIR = "E:/cataractdata/processed_images/train/normal"
OUTPUT_DIR = "./step1_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 导入你的增强模块（确保 verify_enhance.py 存在）
try:
    from verify_enhance import enhance_image
    ENHANCE_PARAMS = {
        'clip_limit': 1.5,
        'gamma': 1.0,
        'brightness_scale': 1.0,
        'mix_ratio': 0.9
    }
    USE_ENHANCE = True
except ImportError:
    print("警告：未找到 verify_enhance.py，将不使用增强")
    USE_ENHANCE = False

# 加载分割模型（请修改为你的最佳模型路径）
device = "cuda" if torch.cuda.is_available() else "cpu"
seg_model_path = "models/dual_b_final.pth"  # 修改为你的实际路径
if not os.path.exists(seg_model_path):
    raise FileNotFoundError(f"分割模型未找到：{seg_model_path}")
seg_model = smp.Unet('resnet50', classes=1).to(device)
seg_model.load_state_dict(torch.load(seg_model_path, map_location=device))
seg_model.eval()

def apply_segmentation(image):
    from torchvision import transforms
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])
    input_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = torch.sigmoid(seg_model(input_tensor)).cpu().numpy()[0, 0]
    mask = (pred > 0.5).astype(np.uint8)
    mask = cv2.resize(mask, (image.width, image.height), interpolation=cv2.INTER_NEAREST)
    img_np = np.array(image)
    overlay = img_np.copy()
    overlay[mask == 1] = [255, 0, 0]
    blended = cv2.addWeighted(img_np, 0.7, overlay, 0.3, 0)
    return Image.fromarray(blended), mask

# ==================== 生成标签（使用唯一键）====================
labels = {}
# 白内障图片：键为 "cataract/文件名"
for f in os.listdir(CATARACT_DIR):
    if f.lower().endswith(('.jpg', '.jpeg', '.png')):
        labels[os.path.join("cataract", f)] = "an eye with cataract"
# 正常图片：键为 "normal/文件名"
for f in os.listdir(NORMAL_DIR):
    if f.lower().endswith(('.jpg', '.jpeg', '.png')):
        labels[os.path.join("normal", f)] = "a normal healthy eye"

print(f"白内障图片数量: {len([k for k in labels.keys() if k.startswith('cataract/')])}")
print(f"正常图片数量: {len([k for k in labels.keys() if k.startswith('normal/')])}")
print(f"标签总数: {len(labels)}")

# 保存标签文件
label_file = os.path.join(OUTPUT_DIR, "labels.json")
with open(label_file, "w") as f:
    json.dump(labels, f, indent=2)
print(f"标签文件已保存至 {label_file}")

# ==================== 可视化前几对图片 ====================
sample_keys = list(labels.keys())[:5]  # 取前5个，可能混合白内障和正常
for i, key in enumerate(sample_keys):
    dir_name, img_name = os.path.split(key)
    if dir_name == "cataract":
        img_path = os.path.join(CATARACT_DIR, img_name)
    else:
        img_path = os.path.join(NORMAL_DIR, img_name)

    original = Image.open(img_path).convert('RGB')
    if USE_ENHANCE:
        enhanced = enhance_image(original, **ENHANCE_PARAMS)
    else:
        enhanced = original
    segmented, mask = apply_segmentation(enhanced)

    plt.figure(figsize=(15, 5))
    plt.subplot(1, 4, 1); plt.imshow(original); plt.title("原图"); plt.axis('off')
    plt.subplot(1, 4, 2); plt.imshow(enhanced); plt.title("增强后"); plt.axis('off')
    plt.subplot(1, 4, 3); plt.imshow(mask, cmap='gray'); plt.title("分割mask"); plt.axis('off')
    plt.subplot(1, 4, 4); plt.imshow(segmented); plt.title("叠加后"); plt.axis('off')
    plt.savefig(os.path.join(OUTPUT_DIR, f"sample_{i}.png"))
    plt.close()
print(f"预览图已保存至 {OUTPUT_DIR}，请检查。")