import json

# 读取原始 JSON
with open("train_small.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# 分别提取 normal 和 cataract 数据
normal = [d for d in data if "normal" in d["image"].lower()]
cataract = [d for d in data if "cataract" in d["image"].lower()]

# 取前 3 条 normal 和前 2 条 cataract（确保类别平衡）
tiny_data = normal[:3] + cataract[:2]

# 保存为 tiny_train.json
with open("tiny_train.json", "w", encoding="utf-8") as f:
    json.dump(tiny_data, f, ensure_ascii=False, indent=2)

print(f"已生成 tiny_train.json，包含 {len(tiny_data)} 条数据")
print("类别分布：", [d["conversations"][1]["value"] for d in tiny_data])