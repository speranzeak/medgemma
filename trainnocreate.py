import os
os.environ['TORCH_HOME'] = 'E:/torch_cache'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
from transformers import AutoProcessor, Gemma3ForConditionalGeneration, BitsAndBytesConfig
from PIL import Image

MEDGEMMA_PATH = "E:/AI_models/medgemma-local"
DEVICE = "cuda"

# 加载模型
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16
)

print("加载模型...")
model = Gemma3ForConditionalGeneration.from_pretrained(
    MEDGEMMA_PATH,
    quantization_config=bnb_config,
    device_map=None,
).to(DEVICE)

processor = AutoProcessor.from_pretrained(MEDGEMMA_PATH)

# 测试图片
print("加载测试图片...")
test_image = Image.open("E:/cataractdata/processed_images/train/cataract/image_1.png").convert('RGB')

# 构造问题
QUESTION = "请描述这张图片"

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": QUESTION}
        ]
    }
]

prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print(f"Prompt: {repr(prompt[:80])}...")

inputs = processor(text=prompt, images=test_image, return_tensors="pt")
inputs = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

print("\n=== 生成回答 ===")

with torch.no_grad():
    # 生成！
    generated_ids = model.generate(
        **inputs,
        max_new_tokens=50,  # 生成50个token
        do_sample=False,     # greedy decoding
    )
    
    print(f"生成 token ids: {generated_ids.shape}")
    
    # 解码
    response = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    print(f"\n完整输出:\n{response}")

print("\n成功！模型能生成回答")