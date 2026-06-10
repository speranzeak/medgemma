import os
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# ================================
# 设置中文字体
# ================================
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ================================
# 图像质量评估函数
# ================================
def assess_image_quality(image, bright_target=140, dark_threshold=0.6):
    """
    返回质量评分（0-1）和是否需要增强的判断
    bright_target: 理想平均亮度（0-255）
    dark_threshold: 评分低于此值则需要增强
    """
    gray = np.array(image.convert('L')).astype(np.uint8)
    brightness = gray.mean()
    brightness_score = 1.0 - min(1.0, abs(brightness - bright_target) / 80)
    contrast = gray.std()
    contrast_score = min(1.0, contrast / 60) if contrast < 60 else 1.0
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    sharpness_score = min(1.0, laplacian_var / 500)
    quality = 0.4 * brightness_score + 0.3 * contrast_score + 0.3 * sharpness_score
    need_enhance = quality < dark_threshold
    return quality, need_enhance

# ================================
# 增强函数（YUV+CLAHE，已验证有效）
# ================================
def enhance_image(image, clip_limit=2.0, gamma=0.9, brightness_scale=1.1, mix_ratio=0.5):
    """
    对 PIL Image 进行 YUV+CLAHE 增强，返回增强后的 PIL Image
    """
    # 转为 numpy 并转换到 YUV
    img_rgb = np.array(image)
    img_yuv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YUV).astype(np.float32)
    y, u, v = cv2.split(img_yuv)

    # CLAHE 增强亮度
    y_uint8 = np.clip(y, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    y_enhanced = clahe.apply(y_uint8).astype(np.float32)

    # 混合原始与增强亮度
    y_mixed = mix_ratio * y + (1 - mix_ratio) * y_enhanced
    y_scaled = y_mixed * brightness_scale
    y_scaled = np.clip(y_scaled, 0, 255).astype(np.uint8)

    # 重建
    img_yuv_enhanced = cv2.merge([y_scaled, u.astype(np.uint8), v.astype(np.uint8)])
    img_enhanced = cv2.cvtColor(img_yuv_enhanced, cv2.COLOR_YUV2RGB)

    # 伽马校正
    img_enhanced = (img_enhanced.astype(np.float32) / 255.0) ** gamma * 255
    img_enhanced = np.clip(img_enhanced, 0, 255).astype(np.uint8)

    return Image.fromarray(img_enhanced)

# ================================
# 批量处理函数（自适应）
# ================================
def batch_adaptive_enhance(input_folder, output_folder,
                           num_images=20,               # 处理的图片数量
                           quality_threshold=0.6,       # 质量阈值
                           enhance_params=None):        # 增强参数
    os.makedirs(output_folder, exist_ok=True)

    # 获取所有图片文件，按名称排序
    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    image_files.sort()
    total = len(image_files)
    print(f"共找到 {total} 张图片，将处理前 {num_images} 张")

    for idx, filename in enumerate(image_files[:num_images]):
        print(f"\n处理第 {idx+1} 张: {filename}")
        img_path = os.path.join(input_folder, filename)

        try:
            original = Image.open(img_path).convert("RGB")
            quality, need = assess_image_quality(original, dark_threshold=quality_threshold)
            print(f"  质量评分: {quality:.3f}, 需要增强: {need}")

            if need:
                if enhance_params is None:
                    enhance_params = {}
                enhanced = enhance_image(original, **enhance_params)
                title = "Enhanced"
            else:
                enhanced = original
                title = "Original (kept)"

            # 创建对比图
            fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            axes[0].imshow(original)
            axes[0].set_title("Original")
            axes[0].axis("off")
            axes[1].imshow(enhanced)
            axes[1].set_title(title)
            axes[1].axis("off")

            save_path = os.path.join(output_folder, f"compare_{idx+1:03d}_{filename}")
            plt.tight_layout()
            plt.savefig(save_path, dpi=150)
            plt.close()
            print(f"  对比图已保存至 {save_path}")

        except Exception as e:
            print(f"  处理失败: {e}")

# ================================
# 主程序
# ================================
if __name__ == "__main__":
    # 请修改为你的实际路径
    INPUT_FOLDER = "E:/cataractdata/processed_images/train/cataract"
    OUTPUT_FOLDER = "E:/adaptive_enhance_results_20"

    # 增强参数（可调整）
    params = {
        'clip_limit': 1.5,
        'gamma': 1.0,
        'brightness_scale': 1.0,
        'mix_ratio': 0.9
    }

    # 质量阈值（低于此值才增强）
    quality_threshold = 0.4

    batch_adaptive_enhance(
        input_folder=INPUT_FOLDER,
        output_folder=OUTPUT_FOLDER,
        num_images=100,
        quality_threshold=quality_threshold,
        enhance_params=params
    )