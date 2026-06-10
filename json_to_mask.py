import os
import json
import cv2
import numpy as np
from PIL import Image

def json_to_mask(json_path, output_path, img_shape):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 创建空白mask（0-255格式）
    mask = np.zeros(img_shape[:2], dtype=np.uint8)
    
    for shape in data['shapes']:
        points = np.array(shape['points'], dtype=np.float32)  # 用float计算距离
        
        if shape['shape_type'] == 'circle':
            # circle格式：points[0]是圆心，points[1]是边缘点
            center = points[0]
            edge = points[1]
            # 计算半径
            radius = int(np.linalg.norm(center - edge))
            center = tuple(center.astype(int))
            # 画白色圆（255）
            cv2.circle(mask, center, radius, 255, -1)  # -1表示填充
            
        elif shape['shape_type'] == 'polygon':
            # 多边形格式
            points_int = points.astype(np.int32)
            cv2.fillPoly(mask, [points_int], 255)
            
        elif shape['shape_type'] == 'rectangle':
            # 矩形格式
            x1, y1 = points[0].astype(int)
            x2, y2 = points[1].astype(int)
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
    
    # 保存
    mask_img = Image.fromarray(mask)
    mask_img.save(output_path)
    
    # 验证
    unique = np.unique(mask)
    foreground_ratio = (mask > 0).sum() / mask.size * 100
    print(f"✅ 已生成 mask: {output_path}, 唯一值: {unique}, 前景占比: {foreground_ratio:.2f}%")

def batch_convert(json_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    json_files = [f for f in os.listdir(json_dir) if f.endswith('.json')]
    
    print(f"找到 {len(json_files)} 个JSON文件")
    
    for json_file in json_files:
        base = json_file.replace('.json', '')
        
        # 找同名图片（先 .png 后 .jpg）
        img_path = os.path.join(json_dir, base + '.png')
        if not os.path.exists(img_path):
            img_path = os.path.join(json_dir, base + '.jpg')
        if not os.path.exists(img_path):
            print(f"⚠️ 找不到图片 {base}，跳过")
            continue
            
        # 读取图片获取尺寸
        img = cv2.imread(img_path)
        if img is None:
            print(f"⚠️ 无法读取 {img_path}，跳过")
            continue
            
        # 转换
        json_path = os.path.join(json_dir, json_file)
        out_path = os.path.join(output_dir, base + '.png')
        json_to_mask(json_path, out_path, img.shape)

if __name__ == "__main__":
    JSON_DIR = "E:/clipdata/cataract"          # 图片和JSON所在文件夹
    OUTPUT_DIR = "E:/clipdata/clipmask_fixed"  # 新的正确mask文件夹（别覆盖旧的）
    batch_convert(JSON_DIR, OUTPUT_DIR)