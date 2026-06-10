import os
import cv2
import numpy as np
import json
from tqdm import tqdm

# ================================
# 配置参数（请根据你的图像分辨率调整）
# ================================
PSEUDO_LABEL_DIR = "E:/cataractdata/pseudo_labels"          # 生成的伪标签根目录
PUPIL_OUTPUT_DIR = "E:/cataractdata/pupil_candidates"       # 筛选出的瞳孔候选保存目录
os.makedirs(PUPIL_OUTPUT_DIR, exist_ok=True)

# 筛选规则（根据实际图像调整）
MIN_AREA = 500               # 瞳孔最小面积（像素）
MAX_AREA = 10000             # 瞳孔最大面积（根据你的图像分辨率设定）
MIN_CIRCULARITY = 0.7        # 最小圆度（1为完美圆）
MAX_MEAN_GRAY = 120          # 瞳孔区域平均灰度最大值（超过此值可能是高光点，排除）
USE_CENTER = True            # 是否要求中心在图像中央区域
CENTER_RATIO = 0.6           # 中央区域比例
MIN_IOU = 0.8                # SAM置信度阈值（可选）
MIN_STABILITY = 0.8          # SAM稳定性阈值（可选）

def circularity(mask):
    """计算二值mask的圆度"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0
    cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True)
    if perimeter == 0:
        return 0
    return 4 * np.pi * area / (perimeter * perimeter)

# ================================
# 遍历每个子文件夹
# ================================
for sub in tqdm(os.listdir(PSEUDO_LABEL_DIR)):
    sub_path = os.path.join(PSEUDO_LABEL_DIR, sub)
    if not os.path.isdir(sub_path):
        continue

    info_path = os.path.join(sub_path, "info.json")
    if not os.path.exists(info_path):
        continue

    with open(info_path, 'r') as f:
        infos = json.load(f)

    if not infos:
        continue

    # 读取任意一个mask获取图像尺寸（假设所有mask同尺寸）
    first_mask_path = os.path.join(sub_path, infos[0]['mask_file'])
    first_mask = cv2.imread(first_mask_path, cv2.IMREAD_GRAYSCALE)
    if first_mask is None:
        continue
    H, W = first_mask.shape

    # 我们需要原图来计算灰度值，原图路径需根据命名规则推测
    # 假设原图在 E:/cataractdata/processed_images/train/cataract/ 下，且与子文件夹同名（扩展名可能为 .jpg 或 .png）
    img_path_jpg = f"E:/cataractdata/processed_images/train/cataract/{sub}.jpg"
    img_path_png = f"E:/cataractdata/processed_images/train/cataract/{sub}.png"
    if os.path.exists(img_path_jpg):
        img = cv2.imread(img_path_jpg)
    elif os.path.exists(img_path_png):
        img = cv2.imread(img_path_png)
    else:
        print(f"找不到原图: {sub}")
        continue
    if img is None:
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    best_mask = None
    best_score = -1  # 综合得分（圆度 * 灰度得分）

    for ann in infos:
        # 基础过滤：面积
        area = ann['area']
        if area < MIN_AREA or area > MAX_AREA:
            continue
        # 置信度和稳定性（可选）
        if ann['predicted_iou'] < MIN_IOU or ann['stability_score'] < MIN_STABILITY:
            continue
        # 位置条件
        if USE_CENTER:
            bbox = ann['bbox']
            cx = bbox[0] + bbox[2]/2
            cy = bbox[1] + bbox[3]/2
            if cx < W*(1-CENTER_RATIO)/2 or cx > W*(1+CENTER_RATIO)/2 or \
               cy < H*(1-CENTER_RATIO)/2 or cy > H*(1+CENTER_RATIO)/2:
                continue
        # 读取mask
        mask_path = os.path.join(sub_path, ann['mask_file'])
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        # 计算圆度
        circ = circularity(mask)
        if circ < MIN_CIRCULARITY:
            continue
        # 计算mask区域的平均灰度
        mean_gray = cv2.mean(gray, mask=mask)[0]
        if mean_gray > MAX_MEAN_GRAY:
            continue
        # 计算灰度得分：灰度越低越好，1 - 归一化灰度（假设灰度范围0-255）
        gray_score = 1 - mean_gray / 255.0
        # 综合得分：圆度和灰度得分的乘积（可根据需要调整权重）
        score = circ * gray_score
        if score > best_score:
            best_score = score
            best_mask = mask

    if best_mask is not None:
        out_path = os.path.join(PUPIL_OUTPUT_DIR, sub + '.png')
        cv2.imwrite(out_path, best_mask)
        print(f"已保存 {sub}.png，综合得分={best_score:.2f}")
    else:
        print(f"{sub} 未找到符合条件的瞳孔mask")