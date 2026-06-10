import io
import os
import cv2
import torch
import joblib
import numpy as np
from flask import Flask, request, send_file, jsonify
from PIL import Image
from torchvision import transforms, models
import torch.nn as nn
import segmentation_models_pytorch as smp
from transformers import AutoProcessor, Gemma3ForConditionalGeneration, BitsAndBytesConfig
from flask_cors import CORS
import re  # 添加到其他 import 语句中
# ==================== 配置 ====================
# 分割模型路径
SEG_MODEL_PATH = "models/dual_b_final.pth"  # 修改为你的实际路径
# 分类器路径
CLASSIFIER_PATH = "svm_classifier.pkl"
# MedGemma 路径
GEMMA_PATH = "E:/AI_models/medgemma-local"
# 设备：分类器和分割用 CPU，MedGemma 用 GPU
CLASSIFIER_DEVICE = "cpu"
GEMMA_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# 增强参数
ENHANCE_PARAMS = {
    'clip_limit': 1.5,
    'gamma': 1.0,
    'brightness_scale': 1.0,
    'mix_ratio': 0.9
}
# ==============================================

# ---------- 图像增强模块 ----------
try:
    from verify_enhance import enhance_image
    ENHANCE_AVAILABLE = True
    print("图像增强模块已加载")
except ImportError:
    print("警告：未找到 verify_enhance.py，增强功能不可用")
    ENHANCE_AVAILABLE = False
    def enhance_image(img, **kwargs):
        return img

# ---------- 图像分割模块 ----------
def load_seg_model():
    if not os.path.exists(SEG_MODEL_PATH):
        raise FileNotFoundError(f"分割模型未找到：{SEG_MODEL_PATH}")
    model = smp.Unet('resnet50', classes=1).to(CLASSIFIER_DEVICE)
    model.load_state_dict(torch.load(SEG_MODEL_PATH, map_location=CLASSIFIER_DEVICE))
    model.eval()
    return model

try:
    seg_model = load_seg_model()
    SEG_AVAILABLE = True
    print("图像分割模型已加载")
except Exception as e:
    print(f"分割模型加载失败: {e}")
    SEG_AVAILABLE = False
    seg_model = None

def apply_segmentation(image: Image.Image) -> Image.Image:
    if not SEG_AVAILABLE:
        return image
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])
    input_tensor = transform(image).unsqueeze(0).to(CLASSIFIER_DEVICE)
    with torch.no_grad():
        pred = torch.sigmoid(seg_model(input_tensor)).cpu().numpy()[0, 0]
    mask = (pred > 0.5).astype(np.uint8)
    mask = cv2.resize(mask, (image.width, image.height), interpolation=cv2.INTER_NEAREST)
    img_np = np.array(image)
    overlay = img_np.copy()
    overlay[mask == 1] = [255, 0, 0]
    blended = cv2.addWeighted(img_np, 0.7, overlay, 0.3, 0)
    return Image.fromarray(blended)

# ---------- 分类器模块 ----------
# 特征提取器
feature_extractor = models.resnet18(pretrained=True).to(CLASSIFIER_DEVICE)
feature_extractor.fc = nn.Identity()
feature_extractor.eval()

# 加载 SVM 分类器
clf = joblib.load(CLASSIFIER_PATH)

# 分类器预处理
classifier_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ---------- MedGemma 模块（图像问答）----------
print("加载 MedGemma 用于报告生成...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16
)
gemma_model = Gemma3ForConditionalGeneration.from_pretrained(
    GEMMA_PATH,
    quantization_config=bnb_config,
    device_map=None,
).to(GEMMA_DEVICE)
gemma_processor = AutoProcessor.from_pretrained(GEMMA_PATH)
print("MedGemma 加载完成")

# ---------- Flask 应用 ----------
app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

@app.route('/enhance', methods=['POST'])
def enhance_only():
    """仅增强，返回图片"""
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    file = request.files['file']
    try:
        image = Image.open(file.stream).convert('RGB')
    except Exception as e:
        return jsonify({"error": f"Invalid image: {str(e)}"}), 400
    if not ENHANCE_AVAILABLE:
        return jsonify({"error": "Enhance module not available"}), 500
    try:
        enhanced = enhance_image(image, **ENHANCE_PARAMS)
    except Exception as e:
        return jsonify({"error": f"Enhancement failed: {str(e)}"}), 500
    img_bytes = io.BytesIO()
    enhanced.save(img_bytes, format='PNG')
    img_bytes.seek(0)
    return send_file(img_bytes, mimetype='image/png')

@app.route('/preprocess', methods=['POST'])
def preprocess_full():
    """增强 + 分割，返回图片"""
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    file = request.files['file']
    try:
        image = Image.open(file.stream).convert('RGB')
    except Exception as e:
        return jsonify({"error": f"Invalid image: {str(e)}"}), 400
    # 增强
    if ENHANCE_AVAILABLE:
        try:
            enhanced = enhance_image(image, **ENHANCE_PARAMS)
        except Exception as e:
            return jsonify({"error": f"Enhancement failed: {str(e)}"}), 500
    else:
        enhanced = image
    # 分割
    try:
        final_image = apply_segmentation(enhanced)
    except Exception as e:
        return jsonify({"error": f"Segmentation failed: {str(e)}"}), 500
    img_bytes = io.BytesIO()
    final_image.save(img_bytes, format='PNG')
    img_bytes.seek(0)
    return send_file(img_bytes, mimetype='image/png')
def clean_gemma_response(response):
    # 1. 移除可能存在的 "model" 标记及其之前的内容
    if 'model' in response:
        response = response.split('model', 1)[-1]
    # 2. 移除特殊标记
    response = re.sub(r'<\|.*?\|>', '', response)
    # 3. 去除开头多余的自我介绍句子
    response = remove_opening_greeting(response)
    return response.strip()

@app.route('/predict', methods=['POST'])
def predict():
    """
    完整流程：增强 -> 分割 -> 分类 -> 将原始图片 + 用户输入文本 + 分类结果送入 MedGemma 生成报告
    """
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    file = request.files['file']
    # 获取用户输入的文本（可能为空）
    user_text = request.form.get('text', '').strip()
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    try:
        image = Image.open(file.stream).convert('RGB')
    except Exception as e:
        return jsonify({"error": f"Invalid image: {str(e)}"}), 400

    # 保存原始图片用于 MedGemma
    original_image = image.copy()

    # 1. 增强（用于分类）
    if ENHANCE_AVAILABLE:
        try:
            enhanced = enhance_image(image, **ENHANCE_PARAMS)
        except Exception as e:
            return jsonify({"error": f"Enhancement failed: {str(e)}"}), 500
    else:
        enhanced = image

    # 2. 分割（用于分类）
    try:
        segmented = apply_segmentation(enhanced)
    except Exception as e:
        return jsonify({"error": f"Segmentation failed: {str(e)}"}), 500

    # 3. 分类
    try:
        img_tensor = classifier_transform(segmented).unsqueeze(0).to(CLASSIFIER_DEVICE)
        with torch.no_grad():
            feat = feature_extractor(img_tensor).cpu().numpy().flatten().reshape(1, -1)
        pred = clf.predict(feat)[0]
        prob = clf.predict_proba(feat)[0][pred]
        label = "normal" if pred == 0 else "cataract"
    except Exception as e:
        return jsonify({"error": f"Classification failed: {str(e)}"}), 500

    # 4. 用 MedGemma 生成报告（输入原始图片 + 用户文本 + 分类结果）
    try:
        # 构建更自然的提示，包含用户输入
        if label == "cataract":
            result_desc = "可能患有白内障"
        else:
            result_desc = "未见明显异常"
        
        # 如果用户提供了文本，则加入对话
        if user_text:
            user_context = f"用户描述：{user_text}\n"
        else:
            user_context = ""
        
        question = (
            f"你是一位经验丰富的眼科医生。请根据这张眼底照片和自动分析结果（{result_desc}，置信度 {prob:.2f}），"
            f"结合患者的描述，为患者提供详细的诊断解释、可能的病因、日常注意事项以及建议下一步行动。"
            f"用通俗易懂的语言，语气亲切，避免使用过多专业术语。\n\n"
            f"{user_context}"
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": question}
                ]
            }
        ]
        prompt = gemma_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = gemma_processor(text=prompt, images=original_image, return_tensors="pt")
        inputs = {k: v.to(GEMMA_DEVICE) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

        with torch.no_grad():
            generated_ids = gemma_model.generate(
                **inputs,
                max_new_tokens=300,
                do_sample=False,
            )
        raw_report = gemma_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        cleaned_report = clean_gemma_response(raw_report)   # 清理
        
    except Exception as e:
        report = f"报告生成失败: {str(e)}"

    return jsonify({
        "result": label,
        "confidence": float(prob),
        "report": cleaned_report   # 使用清理后的报告
    })

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "ok",
        "enhance_available": ENHANCE_AVAILABLE,
        "segmentation_available": SEG_AVAILABLE
    })
@app.route('/chat', methods=['POST'])
def chat():
    """
    纯文本对话：不依赖图片，直接调用 MedGemma 进行医疗咨询
    """
    data = request.get_json()
    
    if not data or 'text' not in data:
        return jsonify({"error": "请提供文本输入"}), 400
    
    user_text = data.get('text', '').strip()
    if not user_text:
        return jsonify({"error": "文本内容不能为空"}), 400
    
    # 获取参数（可选）
    params = data.get('params', {})
    try:
        detail_level = int(params.get('detail', 50))
    except (ValueError, TypeError):
        detail_level = 50  # 转换失败时使用默认值
    
    try:
        # 构建系统提示词
        system_prompt = system_prompt = "你是一位经验丰富的眼科医生。请直接回答用户的问题，不要自我介绍，不要重复你的身份。"
        
        # 根据细节级别调整回答长度
        if detail_level > 70:
            length_hint = "请提供详细、全面的回答，包括病因、症状、治疗建议和预防措施。"
        elif detail_level > 30:
            length_hint = "请提供清晰、实用的回答，包含关键信息和建议。"
        else:
            length_hint = "请简要回答，突出重点。"
        
        # 构建对话
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": system_prompt}]
            },
            {
                "role": "user",
                "content": [{"type": "text", "text": f"{user_text}\n\n{length_hint}"}]
            }
        ]
        
        prompt = gemma_processor.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        
        inputs = gemma_processor(text=prompt, return_tensors="pt")
        inputs = {k: v.to(GEMMA_DEVICE) if isinstance(v, torch.Tensor) else v 
                  for k, v in inputs.items()}
        
        # 根据细节级别调整生成长度
        max_tokens = 512 if detail_level > 70 else (256 if detail_level > 30 else 150)
        
        with torch.no_grad():
            generated_ids = gemma_model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9
            )
        
        response = gemma_processor.batch_decode(
            generated_ids, 
            skip_special_tokens=True
        )[0]
        
        # 清理响应（移除提示词模板残留）
        clean_response = clean_gemma_response(response)
        
        return jsonify({
            "response": clean_response,
            "type": "text_chat",
            "detail_level": "详细" if detail_level > 70 else ("简洁" if detail_level < 30 else "标准")
        })
        
    except Exception as e:
        return jsonify({"error": f"对话生成失败: {str(e)}"}), 500

import re


def remove_opening_greeting(text):
    """递归移除文本开头的自我介绍/问候句子"""
    if not text:
        return text

    # 职业关键词（可扩展）
    profession_keywords = r'医生|眼科|专家|教授|主任|医师'
    # 自我介绍/问候开头模式（可扩展）
    intro_start = r'^(好的|当然|您好|你好|我是|作为|我是一位|我理解您希望我扮演|很高兴|很乐意|我来|关于|是的|嗨|hello)'

    # 匹配第一个句子：以句号、感叹号、问号或换行结束
    match = re.match(r'^(.+?)([。！？\n]|$)', text, re.DOTALL)
    if not match:
        return text

    first_sentence = match.group(1).strip()
    ending = match.group(2)  # 可能是空字符串

    # 判断是否需要删除第一个句子
    should_remove = False

    # 条件1：句子包含职业关键词 且 以介绍性短语开头
    if re.search(profession_keywords, first_sentence) and re.match(intro_start, first_sentence, re.IGNORECASE):
        should_remove = True
    # 条件2：句子很短（小于20字符）且以介绍性短语开头（如“好的”、“当然”）
    elif len(first_sentence) < 20 and re.match(intro_start, first_sentence, re.IGNORECASE):
        should_remove = True

    if should_remove:
        # 删除第一个句子（包括结尾符），递归处理剩余部分
        remaining = text[len(match.group(0)):]
        return remove_opening_greeting(remaining)
    else:
        return text
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=True)