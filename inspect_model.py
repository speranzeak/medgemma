import torch
from transformers import Gemma3ForConditionalGeneration
from peft import LoraConfig, get_peft_model
import os

MEDGEMMA_PATH = "E:/AI_models/medgemma-local"

model = Gemma3ForConditionalGeneration.from_pretrained(MEDGEMMA_PATH, torch_dtype=torch.float16, device_map="auto")
lora_config = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules=["q_proj","v_proj","k_proj","o_proj"])
model = get_peft_model(model, lora_config)

def search_module(obj, path, target_keywords, max_depth=5):
    if max_depth <= 0:
        return
    for name in dir(obj):
        if name.startswith('_'):
            continue
        try:
            attr = getattr(obj, name)
            full_path = f"{path}.{name}" if path else name
            # 如果属性是 nn.Module 或具有 forward 方法，检查关键字
            if isinstance(attr, torch.nn.Module):
                # 检查名称是否包含关键词
                if any(kw in name.lower() for kw in target_keywords):
                    print(f"🔍 可能目标: {full_path} (类型: {type(attr).__name__})")
                # 递归
                search_module(attr, full_path, target_keywords, max_depth-1)
        except Exception:
            pass

print("搜索 text 相关模块...")
search_module(model.base_model.model, "model.base_model.model", ["text", "language", "embed_tokens", "embedding"])

print("搜索 vision 相关模块...")
search_module(model.base_model.model, "model.base_model.model", ["vision", "image"])