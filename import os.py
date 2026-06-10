import os
import cv2
import numpy as np
import json
from tqdm import tqdm

# ================================
# 配置参数（请根据你的实际情况调整）
# ================================
PSEUDO_LABEL_DIR = "E:/cataractdata/pseudo_labels"      # 生成的伪标签根目录
FILTERED_DIR = "E:/cataractdata/pseudo_labels_filtered"  # 筛选后保存的目录
os.makedirs(FILTERED_DIR, exist_ok=True)

# 筛选规则阈值
MIN_AREA = 500               # 最小面积（像素）
MAX_AREA_RATIO = 0.3         # 最大面积占图像比例
MIN_IOU = 0.85                # 预测IoU阈值
MIN_STABILITY = 0.85          # 稳定性阈值
USE_CENTER = True             # 是否限制mask中心在图像中央区域
CENTER_RATIO = 0.6            # 中心区域占图像的比例（0.6表示中央60%的区域）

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

    # 读取第一张mask以获取图像尺寸（假设所有mask尺寸相同）
    first_mask_path = os.path.join(sub_path, infos[0]['mask_file'])
    first_mask = cv2.imread(first_mask_path, cv2.IMREAD_GRAYSCALE)
    if first_mask is None:
        continue
    H, W = first_mask.shape
    total_pixels = H * W

    # 收集符合条件的mask
    valid_masks = []
    for ann in infos:
        # 面积条件
        area = ann['area']
        if area < MIN_AREA or area > MAX_AREA_RATIO * total_pixels:
            continue
        # 置信度和稳定性
        if ann['predicted_iou'] < MIN_IOU or ann['stability_score'] < MIN_STABILITY:
            continue
        # 位置条件（中心点是否在图像中央区域）
        if USE_CENTER:
            bbox = ann['bbox']  # [x, y, w, h]
            cx = bbox[0] + bbox[2]/2
            cy = bbox[1] + bbox[3]/2
            if cx < W*(1-CENTER_RATIO)/2 or cx > W*(1+CENTER_RATIO)/2 or \
               cy < H*(1-CENTER_RATIO)/2 or cy > H*(1+CENTER_RATIO)/2:
                continue
        # 通过所有条件
        mask_path = os.path.join(sub_path, ann['mask_file'])
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        valid_masks.append(mask)

    if valid_masks:
        # 合并所有有效的mask（取并集）
        combined = np.zeros((H, W), dtype=np.uint8)
        for m in valid_masks:
            combined = np.maximum(combined, m)
        # 保存合并后的伪标签
        out_path = os.path.join(FILTERED_DIR, sub + '.png')
        cv2.imwrite(out_path, combined)
        print(f"已保存 {sub}.png，共合并 {len(valid_masks)} 个mask")
    else:
        print(f"{sub} 没有符合筛选条件的mask")