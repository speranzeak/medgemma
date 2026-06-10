import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# =================== 修改这里为你的实际路径 ===================
LABELED_IMG_DIR = "E:/clipdata/cataract"          # 图片文件夹
LABELED_MASK_DIR = "E:/clipdata/clipmask"         # mask文件夹
# ============================================================

def check_data():
    # 获取文件列表
    img_files = [f for f in os.listdir(LABELED_IMG_DIR) 
                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    print(f"找到 {len(img_files)} 张图片")
    print(f"前5个文件名: {img_files[:5]}")
    
    # 检查对应的mask是否存在
    missing_masks = []
    for img_name in img_files:
        mask_name = img_name.replace('.jpg', '.png').replace('.jpeg', '.png')
        mask_path = os.path.join(LABELED_MASK_DIR, mask_name)
        if not os.path.exists(mask_path):
            missing_masks.append(img_name)
    
    if missing_masks:
        print(f"\n⚠️ 警告: {len(missing_masks)} 张图片缺少对应的mask")
        print(f"例如: {missing_masks[:3]}")
    else:
        print(f"\n✅ 所有图片都有对应的mask")
    
    # 详细检查第一张图
    print("\n" + "="*50)
    print("详细检查第一张图片:")
    print("="*50)
    
    img_name = img_files[0]
    img_path = os.path.join(LABELED_IMG_DIR, img_name)
    mask_name = img_name.replace('.jpg', '.png').replace('.jpeg', '.png')
    mask_path = os.path.join(LABELED_MASK_DIR, mask_name)
    
    # 加载
    img = Image.open(img_path).convert('RGB')
    mask = Image.open(mask_path).convert('L')
    
    img_arr = np.array(img)
    mask_arr = np.array(mask)
    
    print(f"图片文件名: {img_name}")
    print(f"图片尺寸: {img.size} (宽x高)")
    print(f"图片数组形状: {img_arr.shape} (高x宽x通道)")
    print(f"图片像素范围: [{img_arr.min()}, {img_arr.max()}]")
    
    print(f"\nMask文件名: {mask_name}")
    print(f"Mask尺寸: {mask.size}")
    print(f"Mask数组形状: {mask_arr.shape}")
    print(f"Mask唯一值: {np.unique(mask_arr)}")
    print(f"Mask像素范围: [{mask_arr.min()}, {mask_arr.max()}]")
    
    # 计算前景占比
    foreground = (mask_arr > 0).sum()
    total = mask_arr.size
    ratio = foreground / total * 100
    print(f"\n前景像素数: {foreground} / {total}")
    print(f"前景占比: {ratio:.2f}%")
    
    # 可视化
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(img)
    axes[0].set_title(f'Original Image\n{img.size}')
    axes[0].axis('off')
    
    axes[1].imshow(mask, cmap='gray', vmin=0, vmax=255)
    axes[1].set_title(f'Mask (0-255)\nUnique: {np.unique(mask_arr)}')
    axes[1].axis('off')
    
    # 叠加显示
    axes[2].imshow(img)
    axes[2].imshow(mask, cmap='Reds', alpha=0.5, vmin=0, vmax=255)
    axes[2].set_title(f'Overlay\nForeground: {ratio:.1f}%')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig('data_check.png', dpi=150, bbox_inches='tight')
    print(f"\n✅ 可视化结果已保存到 data_check.png")
    plt.show()
    
    # 统计所有图片的前景占比
    print("\n" + "="*50)
    print("统计所有图片的前景占比:")
    print("="*50)
    
    ratios = []
    for img_name in img_files:
        mask_name = img_name.replace('.jpg', '.png').replace('.jpeg', '.png')
        mask_path = os.path.join(LABELED_MASK_DIR, mask_name)
        if os.path.exists(mask_path):
            mask = Image.open(mask_path).convert('L')
            mask_arr = np.array(mask)
            ratio = (mask_arr > 0).sum() / mask_arr.size * 100
            ratios.append(ratio)
    
    ratios = np.array(ratios)
    print(f"平均前景占比: {ratios.mean():.2f}%")
    print(f"最小前景占比: {ratios.min():.2f}%")
    print(f"最大前景占比: {ratios.max():.2f}%")
    print(f"标准差: {ratios.std():.2f}%")

if __name__ == "__main__":
    check_data()