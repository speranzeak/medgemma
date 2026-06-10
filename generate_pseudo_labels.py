import os
import sys
import subprocess

# ========== 第一步：设置所有缓存/临时目录到 E 盘 ==========
os.environ['TORCH_HOME'] = 'E:/torch_cache'
os.environ['HF_HOME'] = 'E:/huggingface_cache'
os.environ['TMP'] = 'E:/temp'
os.environ['TEMP'] = 'E:/temp'
os.environ['XDG_CACHE_HOME'] = 'E:/cache'  # 某些库也认这个

# 确保临时目录存在
os.makedirs('E:/temp', exist_ok=True)
os.makedirs('E:/torch_cache', exist_ok=True)
os.makedirs('E:/huggingface_cache', exist_ok=True)

# ========== 第二步：检查并安装缺失的库 ==========
required_packages = [
    'opencv-python',
    'pycocotools',
    'matplotlib',
    'tqdm',
    'git+https://github.com/facebookresearch/segment-anything.git'
]

def install_package(pkg):
    """调用 pip 安装指定的包"""
    print(f"正在安装 {pkg} ...")
    # 注意：git 安装需要单独处理
    if pkg.startswith('git+'):
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', pkg])
    else:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', pkg])

# 先尝试导入 segment_anything
try:
    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
    print("segment_anything 已安装")
except ImportError:
    print("segment_anything 未安装，正在自动安装...")
    for pkg in required_packages:
        install_package(pkg)
    # 安装后再次导入
    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

# ========== 第三步：继续原有的伪标签生成代码 ==========
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
import json
from tqdm import tqdm

# 配置（请根据你的实际路径修改）
SAM_CHECKPOINT = "E:/AI_models/sam/sam_vit_h_4b8939.pth"
MODEL_TYPE = "vit_h"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

UNLABELED_IMG_DIR = "E:/cataractdata/processed_images/train/cataract"
PSEUDO_LABEL_DIR = "E:/cataractdata/pseudo_labels"
os.makedirs(PSEUDO_LABEL_DIR, exist_ok=True)

# 加载 SAM
print("加载 SAM 模型...")
sam = sam_model_registry[MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
sam.to(DEVICE)
mask_generator = SamAutomaticMaskGenerator(sam)

# 获取所有未标注图片
image_files = [f for f in os.listdir(UNLABELED_IMG_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

for img_file in tqdm(image_files, desc="生成伪标签"):
    img_path = os.path.join(UNLABELED_IMG_DIR, img_file)
    image = cv2.imread(img_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 生成 masks
    masks = mask_generator.generate(image)
    if len(masks) == 0:
        continue

    # 为每个 mask 保存为单独的 PNG 文件，并记录信息
    base_name = os.path.splitext(img_file)[0]
    img_masks_dir = os.path.join(PSEUDO_LABEL_DIR, base_name)
    os.makedirs(img_masks_dir, exist_ok=True)

    info_list = []
    for i, ann in enumerate(masks):
        mask = ann['segmentation'].astype(np.uint8) * 255
        mask_filename = f"mask_{i:04d}.png"
        mask_path = os.path.join(img_masks_dir, mask_filename)
        cv2.imwrite(mask_path, mask)

        info_list.append({
            "mask_file": mask_filename,
            "area": ann['area'],
            "bbox": ann['bbox'],
            "predicted_iou": ann['predicted_iou'],
            "stability_score": ann['stability_score'],
        })

    # 保存该图片的所有 mask 信息
    with open(os.path.join(img_masks_dir, "info.json"), "w") as f:
        json.dump(info_list, f, indent=2)

print("伪标签生成完成！")