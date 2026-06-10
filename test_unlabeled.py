
import os
os.environ['TORCH_HOME'] = 'E:/torch_cache'
os.environ['HF_HOME'] = 'E:/huggingface_cache'

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp

from verify_enhance import enhance_image

# ==================== 配置 ====================
MODEL_PATH = "models/best_model_a.pth"  # 训练好的模型
UNLABELED_DIR = "E:/cataractdata/processed_images/train/cataract"  # 未标注图片
OUTPUT_DIR = "test_results_a"  # 测试结果保存位置
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 增强参数（和训练时一致）
ENHANCE_PARAMS = {
    'clip_limit': 1.5,
    'gamma': 1.0,
    'brightness_scale': 1.0,
    'mix_ratio': 0.9
}

# ==================== 加载模型 ====================
print("加载模型...")
model = smp.Unet(
    encoder_name='resnet34',
    encoder_weights=None,  # 不加载预训练，加载我们自己的权重
    in_channels=3,
    classes=1
).to(DEVICE)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()
print(f"模型加载完成，来自: {MODEL_PATH}")

# ==================== 预处理 ====================
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                        std=[0.229, 0.224, 0.225])
])

# ==================== 测试函数 ====================
def predict_single(image_path):
    """单张图片预测"""
    # 加载原图
    img = Image.open(image_path).convert('RGB')
    
    # 增强
    img_enhanced = enhance_image(img, **ENHANCE_PARAMS)
    
    # 预测
    input_tensor = transform(img_enhanced).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        pred = torch.sigmoid(model(input_tensor))
    
    # 转numpy
    pred = pred.cpu().numpy()[0, 0]  # [256, 256]
    pred_binary = (pred > 0.3).astype(np.uint8) * 255
    
    return img, pred, pred_binary

def visualize_and_save(img, pred, pred_binary, save_path):
    """可视化并保存 - 修改为叠加显示"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 原图
    axes[0].imshow(img)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # 概率图
    axes[1].imshow(pred, cmap='jet', vmin=0, vmax=1)
    axes[1].set_title('Prediction (Probability)')
    axes[1].axis('off')
    
    # 叠加显示：原图 + 二值化掩码（红色半透明）
    # 将原图转换为numpy数组
    img_np = np.array(img)
    if img_np.shape[:2] != pred_binary.shape:
        img_np = np.array(img.resize((256, 256)))
    
    # 创建叠加图像
    overlay = img_np.copy()
    
    # 创建红色掩码（RGBA格式）
    mask_red = np.zeros((*pred_binary.shape, 4), dtype=np.uint8)
    mask_red[..., 0] = 255  # 红色通道
    mask_red[..., 3] = (pred_binary > 0).astype(np.uint8) * 128  # 透明度50%
    
    # 将红色掩码叠加到原图上
    for i in range(3):
        overlay[..., i] = np.where(
            mask_red[..., 3] > 0,
            np.clip(overlay[..., i] * 0.7 + mask_red[..., i] * 0.3, 0, 255),
            overlay[..., i]
        )
    
    axes[2].imshow(overlay)
    axes[2].set_title('Overlay: Original + Mask (Red)')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

# ==================== 批量测试 ====================
print(f"\n开始测试未标注图片: {UNLABELED_DIR}")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 获取图片列表
img_files = [f for f in os.listdir(UNLABELED_DIR) 
             if f.endswith(('.png', '.jpg', '.jpeg'))]
print(f"找到 {len(img_files)} 张图片，测试前20张")

# 测试前20张
for i, img_name in enumerate(img_files[:50]):
    img_path = os.path.join(UNLABELED_DIR, img_name)
    
    try:
        # 预测
        img, pred, pred_binary = predict_single(img_path)
        
        # 保存结果 - 路径保持不变
        save_path = os.path.join(OUTPUT_DIR, f"result_{i:03d}_{img_name}")
        visualize_and_save(img, pred, pred_binary, save_path)
        
        # 打印信息
        foreground_ratio = (pred > 0.5).sum() / pred.size * 100
        print(f"[{i+1}/20] {img_name}: 前景占比 {foreground_ratio:.1f}%")
        
    except Exception as e:
        print(f"[{i+1}/20] {img_name}: 错误 - {e}")

print(f"\n完成！结果保存在: {OUTPUT_DIR}/")
print("去文件夹里看 result_000_xxx.png 这些图片")

