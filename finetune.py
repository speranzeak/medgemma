import os
import torch
import numpy as np
from PIL import Image
from torchvision import transforms, models
from sklearn import svm
import joblib

# 1. 加载预训练模型（作为特征提取器）
device = 'cuda' if torch.cuda.is_available() else 'cpu'
feature_extractor = models.resnet18(pretrained=True).to(device)
feature_extractor.fc = torch.nn.Identity()  # 去掉最后一层，输出特征向量
feature_extractor.eval()

# 2. 图像预处理
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 3. 遍历图像，提取特征
X = []
y = []
image_dir = "preprocessed_images"
for fname in os.listdir(image_dir):
    if not fname.lower().endswith(('.png', '.jpg', '.jpeg')):
        continue
    path = os.path.join(image_dir, fname)
    img = Image.open(path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = feature_extractor(img_tensor).cpu().numpy().flatten()
    X.append(feat)
    y.append(0 if 'normal' in fname.lower() else 1)

X = np.array(X)
y = np.array(y)
print(f"特征矩阵形状: {X.shape}")

# 4. 训练 SVM（超快）
clf = svm.SVC(kernel='linear', probability=True)
clf.fit(X, y)
print("训练完成")

# 5. 保存模型
joblib.dump(clf, 'svm_classifier.pkl')