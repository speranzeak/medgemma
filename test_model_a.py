import torch
from PIL import Image
from torchvision import transforms
import segmentation_models_pytorch as smp
import numpy as np
import matplotlib.pyplot as plt
import os
import cv2  # 用于更灵活的叠加

# 导入增强函数
try:
    from verify_enhance import enhance_image
    ENHANCE_PARAMS = {
        'clip_limit': 1.5,
        'gamma': 1.0,
        'brightness_scale': 1.0,
        'mix_ratio': 0.9
    }
    use_enhance = True
except ImportError:
    print("未找到增强函数，将不使用图像增强")
    use_enhance = False

device = "cuda" if torch.cuda.is_available() else "cpu"

# 模型路径（根据你的保存位置修改）
model_path = "models/simple_unet_50epoch.pth"  # 或 E:/AI_models/model_a_final.pth
if not os.path.exists(model_path):
    print(f"模型文件 {model_path} 不存在，请检查路径")
    exit()

# 创建模型时不下载预训练权重
model = smp.Unet('resnet34', encoder_weights=None, classes=1).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()
print("模型加载成功")

# 预处理
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])

# 测试图片路径（修改为你的图片）
test_img_path = "E:/cataractdata/processed_images/test/cataract/image_246.png"
if not os.path.exists(test_img_path):
    print(f"图片 {test_img_path} 不存在")
    exit()

# 加载并增强图片
original = Image.open(test_img_path).convert('RGB')
if use_enhance:
    image = enhance_image(original, **ENHANCE_PARAMS)
else:
    image = original

# 准备模型输入（resize到256x256）
input_tensor = transform(image).unsqueeze(0).to(device)

# 推理
with torch.no_grad():
    pred = torch.sigmoid(model(input_tensor)).cpu().numpy()[0, 0]

print(f"预测概率范围: min={pred.min():.4f}, max={pred.max():.4f}")

# 二值化（阈值可调）
threshold = 0.5
mask = (pred > threshold).astype(np.uint8) * 255

# 为了叠加，将原图resize到256x256（与mask同尺寸）
display_img = image.resize((256, 256))
img_np = np.array(display_img)

# 创建彩色叠加（红色半透明）
overlay = img_np.copy()
overlay[mask == 255] = [255, 0, 0]  # 红色
alpha = 0.4  # 透明度，数值越小越透明
blended = cv2.addWeighted(img_np, 1 - alpha, overlay, alpha, 0)

# 显示结果
print(f"预测概率范围: min={pred.min():.4f}, max={pred.max():.4f}, mean={pred.mean():.4f}")
plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
plt.imshow(display_img)
plt.title("输入图像 (256x256)")
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(mask, cmap='gray')
plt.title(f"预测 mask (阈值={threshold})")
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(blended)
plt.title(f"叠加 (alpha={alpha})")
plt.axis('off')

plt.tight_layout()
plt.savefig("test_result_overlay.png", dpi=150)
plt.show()
print("结果已保存为 test_result_overlay.png")