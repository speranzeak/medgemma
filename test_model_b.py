import torch
from PIL import Image
from torchvision import transforms
import segmentation_models_pytorch as smp
import numpy as np
import matplotlib.pyplot as plt
import os

# 导入增强函数（如果训练时用了）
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

# 模型路径
model_a_path = "models/model_a_final.pth"
model_b_path = "models/model_b_final.pth"

if not os.path.exists(model_a_path):
    print(f"模型文件 {model_a_path} 不存在")
    exit()
if not os.path.exists(model_b_path):
    print(f"模型文件 {model_b_path} 不存在")
    exit()

# 加载模型A (resnet34)
model_a = smp.Unet('resnet34', classes=1).to(device)
model_a.load_state_dict(torch.load(model_a_path, map_location=device))
model_a.eval()

# 加载模型B (resnet50)
model_b = smp.Unet('resnet50', classes=1).to(device)
model_b.load_state_dict(torch.load(model_b_path, map_location=device))
model_b.eval()

print("两个模型加载成功")

# 预处理
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])

# 请修改为你要测试的图片路径
test_img_path = "E:/clipdata/cataract/你的图片文件名.jpg"  # 替换为实际图片
if not os.path.exists(test_img_path):
    print(f"图片 {test_img_path} 不存在")
    exit()

# 处理图片
image = Image.open(test_img_path).convert('RGB')
if use_enhance:
    image = enhance_image(image, **ENHANCE_PARAMS)
input_tensor = transform(image).unsqueeze(0).to(device)

# 推理
with torch.no_grad():
    pred_a = torch.sigmoid(model_a(input_tensor)).cpu().numpy()[0, 0]
    pred_b = torch.sigmoid(model_b(input_tensor)).cpu().numpy()[0, 0]

# 二值化
mask_a = (pred_a > 0.5).astype(np.uint8) * 255
mask_b = (pred_b > 0.5).astype(np.uint8) * 255

# 融合：取两个模型概率的平均值，再二值化
pred_fused = (pred_a + pred_b) / 2
mask_fused = (pred_fused > 0.5).astype(np.uint8) * 255

# 可视化
plt.figure(figsize=(16, 8))

plt.subplot(2, 4, 1)
plt.imshow(image)
plt.title("原图")
plt.axis('off')

plt.subplot(2, 4, 2)
plt.imshow(mask_a, cmap='gray')
plt.title("模型A预测")
plt.axis('off')

plt.subplot(2, 4, 3)
plt.imshow(mask_b, cmap='gray')
plt.title("模型B预测")
plt.axis('off')

plt.subplot(2, 4, 4)
plt.imshow(mask_fused, cmap='gray')
plt.title("融合预测 (平均)")
plt.axis('off')

# 叠加显示
overlay_a = np.array(image).copy()
overlay_a[mask_a==255] = [255,0,0]
plt.subplot(2, 4, 6)
plt.imshow(overlay_a)
plt.title("模型A叠加")
plt.axis('off')

overlay_b = np.array(image).copy()
overlay_b[mask_b==255] = [0,255,0]  # 绿色，便于区分
plt.subplot(2, 4, 7)
plt.imshow(overlay_b)
plt.title("模型B叠加")
plt.axis('off')

overlay_fused = np.array(image).copy()
overlay_fused[mask_fused==255] = [255,255,0]  # 黄色
plt.subplot(2, 4, 8)
plt.imshow(overlay_fused)
plt.title("融合叠加")
plt.axis('off')

plt.tight_layout()
plt.savefig("fusion_comparison.png", dpi=150)
plt.show()
print("对比结果已保存为 fusion_comparison.png")