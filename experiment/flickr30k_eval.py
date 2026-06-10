# flickr30k_eval.py
import torch
import clip
from PIL import Image
from datasets import load_dataset
from tqdm import tqdm
import numpy as np
import pandas as pd

# 加载模型
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)
model.eval()

# 下载 Flickr30k 数据集（首次运行会自动下载，约 13GB）
print("正在加载 Flickr30k 数据集...")
dataset = load_dataset("nlphuji/flickr30k", trust_remote_code=True)
test_df = dataset["test"]  # 1000 张图，每张 5 个标题

print(f"测试集大小: {len(test_df)} 张图片")

# 提取所有图片特征
image_features_list = []
image_ids = []
print("提取图片特征...")
for i, example in enumerate(tqdm(test_df)):
    image = preprocess(example["image"]).unsqueeze(0).to(device)
    with torch.no_grad():
        img_feat = model.encode_image(image)
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
    image_features_list.append(img_feat.cpu().numpy())
    image_ids.append(i)

image_features = np.vstack(image_features_list)

# 提取所有标题特征（每条标题独立处理）
all_captions = []
all_caption_ids = []
for i, example in enumerate(tqdm(test_df)):
    for caption in example["captions"]:
        text = clip.tokenize([caption]).to(device)
        with torch.no_grad():
            txt_feat = model.encode_text(text)
            txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
        all_captions.append((i, caption, txt_feat.cpu().numpy()))

print(f"共处理 {len(all_captions)} 条标题")

# 计算召回率 (R@1, R@5, R@10)
def compute_recall(image_features, caption_list):
    # caption_list: list of (image_id, caption_text, caption_feature)
    cap_feats = np.vstack([c[2] for c in caption_list])
    cap_img_ids = [c[0] for c in caption_list]
    num_images = len(image_features)
    
    recalls_at_k = {1: 0, 5: 0, 10: 0}
    total = 0
    
    for i in tqdm(range(num_images)):
        img_feat = image_features[i:i+1]
        # 计算与所有标题的相似度
        sim = img_feat @ cap_feats.T
        sim = sim.squeeze()
        # 找到匹配当前图片的标题位置
        correct_indices = [idx for idx, img_id in enumerate(cap_img_ids) if img_id == i]
        # 排序
        sorted_indices = torch.argsort(torch.tensor(sim), descending=True).numpy()
        
        for k in [1, 5, 10]:
            top_k = set(sorted_indices[:k])
            if any(c in top_k for c in correct_indices):
                recalls_at_k[k] += 1
        total += 1
    
    for k in [1, 5, 10]:
        recalls_at_k[k] = 100.0 * recalls_at_k[k] / total
    return recalls_at_k

# 运行评估
print("计算召回率...")
results = compute_recall(image_features, all_captions)

print("\n========== CLIP on Flickr30k ==========")
print(f"R@1:  {results[1]:.2f}%")
print(f"R@5:  {results[5]:.2f}%")
print(f"R@10: {results[10]:.2f}%")

# 保存结果
df = pd.DataFrame([results])
df.to_csv("clip_flickr30k_results.csv", index=False)
print("\n结果已保存到 clip_flickr30k_results.csv")