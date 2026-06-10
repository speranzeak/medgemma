// 获取DOM元素
const imageInput = document.getElementById('imageInput');
const fileName = document.getElementById('fileName');
const previewImage = document.getElementById('previewImage');
const submitButton = document.getElementById('submitButton');
const userInput = document.getElementById('userInput');
const modelResult = document.getElementById('modelResult');
const statusIndicator = document.querySelector('.status-indicator span');
const indicatorDot = document.querySelector('.indicator-dot');

// API 基础URL（根据实际部署情况修改）
const API_BASE_URL = 'http://localhost:8000';
// 清空输入内容（图片和文本），但不改变状态
function clearInputs() {
    // 清空文件输入
    imageInput.value = '';
    // 隐藏预览图片，重置文件名
    previewImage.style.display = 'none';
    previewImage.src = '';
    fileName.innerHTML = '<i class="fas fa-cloud-upload-alt"></i> 选择医疗影像文件';
    // 清空文本框
    userInput.value = '';
}
// 处理图片输入事件，显示图片预览
imageInput.addEventListener('change', function(event) {
    const file = event.target.files[0];

    if (file) {
        const reader = new FileReader();
        reader.onload = function(e) {
            previewImage.src = e.target.result;
            previewImage.style.display = 'block';
            fileName.innerHTML = `<i class="fas fa-file-image"></i> ${file.name}`;
            updateStatus('图片已加载，准备分析...', 'ready');
        };
        reader.readAsDataURL(file);
    } else {
        resetImagePreview();
    }
});

// 重置图片预览
function resetImagePreview() {
    previewImage.style.display = 'none';
    previewImage.src = '';
    fileName.innerHTML = '<i class="fas fa-cloud-upload-alt"></i> 选择图像文件';
    updateStatus('模型已就绪，等待输入...', 'ready');
}

// 更新状态指示器
function updateStatus(message, state) {
    statusIndicator.textContent = message;
    indicatorDot.className = 'indicator-dot';

    switch(state) {
        case 'ready':
            indicatorDot.style.backgroundColor = 'var(--secondary)';
            indicatorDot.style.animation = 'pulse 2s infinite';
            break;
        case 'processing':
            indicatorDot.style.backgroundColor = 'var(--primary)';
            indicatorDot.style.animation = 'pulse 1s infinite';
            break;
        case 'success':
            indicatorDot.style.backgroundColor = 'var(--secondary)';
            indicatorDot.style.animation = 'none';
            break;
        case 'error':
            indicatorDot.style.backgroundColor = '#e74c3c';
            indicatorDot.style.animation = 'none';
            break;
    }
}

// 获取滑块参数值
function getParameters() {
    // 从显示参数的 span 中读取文本（例如 "50%"），然后解析为整数
    const sensitivityText = document.getElementById('sensitivity-display').textContent; // "50%"
    const confidenceText = document.getElementById('confidence-display').textContent; // "70%"
    const detailText = document.getElementById('detail-display').textContent; // "50%"
    
    return {
        sensitivity: parseInt(sensitivityText) || 50,
        confidence: parseInt(confidenceText) || 70,
        detail: parseInt(detailText) || 50
    };
}
// 处理提交按钮点击事件
submitButton.addEventListener('click', async function() {
    const file = imageInput.files[0];
    const text = userInput.value.trim();

    // 验证输入：图片和文字至少有一个
    if (!file && !text) {
        showError('请选择一张医疗影像文件或输入您的问题');
        return;
    }

    // 根据是否有图片决定调用哪个API
    if (file) {
        // 有图片：走完整的图像分析流程
        await analyzeWithImage(file, text);
    } else {
        // 无图片：纯文本对话
        await chatWithText(text);
    }
});
// 图片分析流程（原 predict 逻辑）
async function analyzeWithImage(file, text) {
    const formData = new FormData();
    formData.append('file', file);
    if (text) {
        formData.append('text', text);
    }

    setLoadingState(true);
    updateStatus('正在分析影像，请稍候...', 'processing');
    modelResult.innerHTML = '<div class="loading"><i class="fas fa-spinner fa-spin"></i> 正在处理...</div>';
    clearInputs();  // 新增：清空输入内容

    try {
        const response = await fetch(`${API_BASE_URL}/predict`, {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.error || `HTTP error! status: ${response.status}`);
        }

        const data = await response.json();
        displayResult(data);  // 保持原有显示逻辑
        
        updateStatus('分析完成', 'success');

    } catch (error) {
        console.error('Error:', error);
        showError(`分析失败: ${error.message}`);
        updateStatus('分析失败', 'error');
    } finally {
        setLoadingState(false);
    }
}

// 纯文本对话流程
async function chatWithText(text) {
    const params = getParameters();
    
    setLoadingState(true);
    updateStatus('正在生成回答...', 'processing');
    modelResult.innerHTML = '<div class="loading"><i class="fas fa-spinner fa-spin"></i> 医生思考中...</div>';
clearInputs();  // 新增：清空输入内容
    try {
        const response = await fetch(`${API_BASE_URL}/chat`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                text: text,
                params: params
            })
        });

        if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.error || `HTTP error! status: ${response.status}`);
        }

        const data = await response.json();
        displayChatResponse(data, text);  // 使用对话样式显示
        updateStatus('回答已生成', 'success');

    } catch (error) {
        console.error('Error:', error);
        showError(`对话失败: ${error.message}`);
        updateStatus('生成失败', 'error');
    } finally {
        setLoadingState(false);
    }
}
// 显示分析结果
function displayResult(data) {
    const { result, confidence, report } = data;
    const cleanedReport = cleanModelOutput(report);  // ✅ 清理报告
    // 根据结果显示不同样式
    const isNormal = result === 'normal';
    const resultClass = isNormal ? 'result-normal' : 'result-cataract';
    const resultIcon = isNormal ? 'fa-check-circle' : 'fa-exclamation-triangle';
    const resultText = isNormal ? '未见明显异常' : '可能患有白内障';
    const resultColor = isNormal ? '#27ae60' : '#e74c3c';

    // 获取参数设置
    const params = getParameters();
    const detailLevel = params.detail > 50 ? 'detailed' : 'brief';

    // 构建结果HTML
    let html = `
        <div class="result-card ${resultClass}">
            <div class="result-header">
                <i class="fas ${resultIcon}" style="color: ${resultColor}; font-size: 2rem;"></i>
                <div class="result-title">
                    <h3 style="color: ${resultColor};">${resultText}</h3>
                    <span class="confidence-badge">
                        <i class="fas fa-chart-pie"></i> 置信度: ${(confidence * 100).toFixed(1)}%
                    </span>
                </div>
            </div>

            <div class="result-details">
                <div class="detail-section">
                    <h4><i class="fas fa-stethoscope"></i> 智能诊断报告</h4>
                    <div class="report-content">
                        ${formatReport(cleanedReport)}
                    </div>
                </div>
            </div>
        </div>
    `;

    modelResult.innerHTML = html;

    // 添加动画效果
    const resultCard = modelResult.querySelector('.result-card');
    if (resultCard) {
        resultCard.style.opacity = '0';
        resultCard.style.transform = 'translateY(20px)';
        setTimeout(() => {
            resultCard.style.transition = 'all 0.5s ease';
            resultCard.style.opacity = '1';
            resultCard.style.transform = 'translateY(0)';
        }, 100);
    }
}

// 格式化报告文本
function formatReport(report) {
    if (!report || report === '') {
        return '<p class="no-report">暂无详细报告</p>';
    }
    
    // 第一步：提取model标签后的内容（主要报告内容）
    let cleanReport = report;
    
    // 如果包含 "model" 标记，提取后面的内容
    const modelMatch = report.match(/model\s*\n([\s\S]*)/);
    if (modelMatch) {
        cleanReport = modelMatch[1];
    }
    
    // 第二步：移除提示词模板残留和特殊标记
    cleanReport = cleanReport
        // 移除提示词模板
        .replace(/你是一位经验丰富的眼科医生[\s\S]*?避免使用过多专业术语。/g, '')
        // 移除user标记
        .replace(/user\s*/g, '')
        // 移除可能的特殊标记 <|...|>
        .replace(/<\|.*?\|>/g, '')
        // 压缩多余换行（4个以上换行变成1个）
        .replace(/\n{4,}/g, '\n')
        .replace(/\n{3}/g, '\n')
        .replace(/\n{2}/g, '\n')
        .trim();
    
    // 第三步：处理Markdown格式
    // 将 **文本** 转换为 <strong>文本</strong>
    cleanReport = cleanReport.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
    
    // 第四步：按段落分割并构建HTML
    const paragraphs = cleanReport.split('\n').filter(p => p.trim() !== '');
    
    if (paragraphs.length === 0) {
        return `<p>${cleanReport}</p>`;
    }
    
    // 智能识别标题和列表
    let html = '';
    let inList = false;
    let listHtml = '';
    
    paragraphs.forEach((p) => {
        const trimmed = p.trim();
        
        // 识别标题（以 ** 开头或包含 "：" 的短文本，且已转换<strong>）
        if (trimmed.startsWith('<strong>') && trimmed.includes('：</strong>') && trimmed.length < 50) {
            if (inList) {
                html += `<ul>${listHtml}</ul>`;
                listHtml = '';
                inList = false;
            }
            html += `<h5 class="report-section-title">${trimmed.replace(/<\/?strong>/g, '')}</h5>`;
        }
        // 识别列表项（以数字或 * 开头）
        else if (/^\d+\./.test(trimmed) || /^\*/.test(trimmed)) {
            inList = true;
            const content = trimmed.replace(/^\d+\.\s*/, '').replace(/^\*\s*/, '');
            listHtml += `<li>${content}</li>`;
        }
        // 普通段落
        else {
            if (inList) {
                html += `<ul>${listHtml}</ul>`;
                listHtml = '';
                inList = false;
            }
            html += `<p>${trimmed}</p>`;
        }
    });
    
    // 处理未闭合的列表
    if (inList) {
        html += `<ul>${listHtml}</ul>`;
    }
    
    return html || `<p>${cleanReport}</p>`;
}

// 显示错误信息
function showError(message) {
    modelResult.innerHTML = `
        <div class="error-message">
            <i class="fas fa-times-circle"></i>
            <span>${message}</span>
        </div>
    `;
}

// 设置加载状态
function setLoadingState(isLoading) {
    submitButton.disabled = isLoading;
    submitButton.innerHTML = isLoading 
        ? '<i class="fas fa-spinner fa-spin"></i> 分析中...' 
        : '<i class="fas fa-paper-plane"></i> 提交分析';

    if (isLoading) {
        submitButton.style.opacity = '0.7';
        submitButton.style.cursor = 'not-allowed';
    } else {
        submitButton.style.opacity = '1';
        submitButton.style.cursor = 'pointer';
    }
}

// 添加CSS样式（动态插入）
const style = document.createElement('style');
style.textContent = `
    .loading {
        text-align: center;
        padding: 40px;
        color: var(--primary);
        font-size: 1.1rem;
    }

    .loading i {
        margin-right: 10px;
        font-size: 1.5rem;
    }

    .result-card {
        background: white;
        border-radius: 12px;
        padding: 25px;
        box-shadow: var(--shadow);
        margin-top: 10px;
        border-left: 5px solid;
    }

    .result-normal {
        border-left-color: #27ae60;
        background: linear-gradient(135deg, #f0fff4, #ffffff);
    }

    .result-cataract {
        border-left-color: #e74c3c;
        background: linear-gradient(135deg, #fff5f5, #ffffff);
    }

    .result-header {
        display: flex;
        align-items: center;
        gap: 15px;
        margin-bottom: 20px;
        padding-bottom: 15px;
        border-bottom: 1px solid var(--light-gray);
    }

    .result-title h3 {
        margin: 0 0 5px 0;
        font-size: 1.3rem;
    }

    .confidence-badge {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        background: rgba(52, 152, 219, 0.1);
        color: var(--primary);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.9rem;
        font-weight: 500;
    }

    .result-details {
        display: flex;
        flex-direction: column;
        gap: 20px;
    }

    .detail-section h4 {
        color: var(--dark);
        margin-bottom: 10px;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    .detail-section h4 i {
        color: var(--primary);
    }

    .report-content {
        background: rgba(255, 255, 255, 0.7);
        padding: 15px;
        border-radius: 8px;
        line-height: 1.8;
        color: var(--dark);
    }

    .report-content p {
        margin-bottom: 10px;
        text-align: justify;
    }

    .report-content p:last-child {
        margin-bottom: 0;
    }

    .no-report {
        color: var(--gray);
        font-style: italic;
        text-align: center;
        padding: 20px;
    }

    .param-tags {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
    }

    .param-tag {
        background: rgba(52, 152, 219, 0.1);
        color: var(--primary);
        padding: 6px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        display: flex;
        align-items: center;
        gap: 5px;
    }

    .error-message {
        background: #fee;
        color: #c33;
        padding: 20px;
        border-radius: 8px;
        display: flex;
        align-items: center;
        gap: 10px;
        border-left: 4px solid #c33;
    }

    .error-message i {
        font-size: 1.5rem;
    }

    .parameters-info {
        background: rgba(52, 152, 219, 0.05);
        padding: 15px;
        border-radius: 8px;
    }
`;
document.head.appendChild(style);

// 页面加载完成后检查后端健康状态
document.addEventListener('DOMContentLoaded', async function() {
    try {
        const response = await fetch(`${API_BASE_URL}/health`, {
            method: 'GET',
            timeout: 5000
        });
        if (response.ok) {
            const data = await response.json();
            console.log('后端状态:', data);
            if (data.enhance_available && data.segmentation_available) {
                updateStatus('系统就绪', 'ready');
            } else {
                updateStatus('系统部分就绪', 'ready');
            }
        }
    } catch (error) {
        console.warn('无法连接后端:', error);
        updateStatus('无法连接到后端服务', 'error');
    }
});

// 添加回车键提交支持
userInput.addEventListener('keydown', function(e) {
    if (e.ctrlKey && e.key === 'Enter') {
        submitButton.click();
    }
});
// 显示纯文本对话结果
// 显示纯文本对话结果
function displayChatResponse(data, userQuestion) {
    const { response, detail_level } = data;

    // 1. 提取 model 标签后的内容（模型真正生成的回答）
    let modelResponse = response;
    const modelMatch = response.match(/model\s*\n([\s\S]*)/);
    if (modelMatch) {
        modelResponse = modelMatch[1];
    }

    // 2. 清理回答文本（移除开场白和不完整片段）
    const cleanResponse = cleanModelOutput(modelResponse);

    // 3. 构建显示 HTML
    const html = `
        <div class="result-card result-normal">
            <div class="result-header">
                <i class="fas fa-comment-dots" style="color: var(--primary); font-size: 2rem;"></i>
                <div class="result-title">
                    <h3 style="color: var(--primary);">医疗咨询回复</h3>
                    <span class="confidence-badge">
                        <i class="fas fa-sliders-h"></i> 回答详细度: ${detail_level}
                    </span>
                </div>
            </div>
            <div class="result-details">
                <div class="detail-section">
                    <h4><i class="fas fa-question-circle"></i> 您的问题</h4>
                    <div class="report-content" style="background: rgba(0,0,0,0.03);">
                        <p>${userQuestion}</p>
                    </div>
                </div>
                <div class="detail-section">
                    <h4><i class="fas fa-robot"></i> 医生回答</h4>
                    <div class="report-content">
                        ${formatChatResponse(cleanResponse)}
                    </div>
                </div>
            </div>
        </div>
    `;

    modelResult.innerHTML = html;
}

// 辅助函数：清理聊天响应中的多余开头
function cleanChatResponse(text) {
    if (!text) return text;

    // 定义常见开场白模式（可扩展）
    const patterns = [
        /^好的，作为一名经验丰富的眼科医生，/i,
        /^作为一名经验丰富的眼科医生，/i,
        /^好的，/i,
        /^当然，/i,
        /^你好，/i,
        /^您好，/i,
        /^很高兴为您解答。/i,
        /^很乐意为您解释。/i,
        /^我来为您解答。/i,
        /^关于您的问题，/i
    ];

    let cleaned = text;
    for (const pattern of patterns) {
        if (pattern.test(cleaned)) {
            cleaned = cleaned.replace(pattern, '').trim();
            // 如果替换后开头是逗号或句号，进一步清理
            cleaned = cleaned.replace(/^[，,。\s]+/, '');
            break; // 只替换第一个匹配的模式
        }
    }

    return cleaned;
}

// 辅助函数：格式化对话回答（处理换行、加粗等）
function formatChatResponse(text) {
    if (!text) return '<p class="no-report">无回复内容</p>';

    // 将 **加粗** 转换为 <strong>
    let formatted = text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');

    // 按段落分割
    const paragraphs = formatted.split('\n').filter(p => p.trim() !== '');
    if (paragraphs.length === 0) return `<p>${formatted}</p>`;

    let html = '';
    paragraphs.forEach(p => {
        html += `<p>${p}</p>`;
    });
    return html;
}
/**
 * 清理模型输出的文本，去除开场白和不完整片段
 * @param {string} text - 原始模型输出
 * @returns {string} 清理后的文本
 */
function cleanModelOutput(text) {
    if (!text) return text;

    // 1. 移除常见开场白（增强版）
    const openingPatterns = [
        /^\s*作为一名经验丰富的眼科医生，?[^。]*。/i,  // 匹配整个开场白句子（直到句号）
        /^\s*好的，?\s*作为一名经验丰富的眼科医生，?/i,
        /^\s*作为一名经验丰富的眼科医生，?/i,
        /^\s*好的，?/i,
        /^\s*当然，?/i,
        /^\s*你好，?/i,
        /^\s*您好，?/i,
        /^\s*很高兴为您解答。?/i,
        /^\s*很乐意为您解释。?/i,
        /^\s*我来为您解答。?/i,
        /^\s*关于您的问题，?/i
    ];
    for (const pattern of openingPatterns) {
        if (pattern.test(text)) {
            text = text.replace(pattern, '').trim();
            text = text.replace(/^[，,。\s]+/, ''); // 移除开头的逗号句号
            break;
        }
    }

    // 2. 移除明显不完整的列表项或短句
    text = removeIncompleteParts(text);

    return text;
}
/**
 * 移除不完整的段落或列表项
 * 规则：
 *   - 如果最后一行以列表编号（如 "5."）结尾且之后无内容，则移除该行。
 *   - 如果文本不以句号、感叹号、问号等结束，且最后一段长度小于20，则移除最后一段。
 *   - 移除空行。
 */
function removeIncompleteParts(text) {
    const lines = text.split('\n');
    const cleanedLines = [];

    for (let i = 0; i < lines.length; i++) {
        let line = lines[i].trim();
        if (line === '') continue;

        // 检查是否为不完整的列表项（例如 "5." 或 "5、" 后无有效内容）
        const incompleteListPattern = /^\d+[\.、]\s*$/;
        if (incompleteListPattern.test(line)) {
            continue; // 丢弃这一行
        }

        // 检查是否为列表项但内容太短（可能被截断）
        const listItemPattern = /^\d+[\.、]\s*(.+)$/;
        const match = line.match(listItemPattern);
        if (match) {
            const content = match[1].trim();
            // 如果内容长度小于5且不以标点结尾，可能是不完整的
            if (content.length < 5 && !/[。！？.!?]$/.test(content)) {
                continue; // 丢弃该行
            }
        }

        cleanedLines.push(line);
    }

    // 检查合并后的文本是否以完整标点结尾
    let fullText = cleanedLines.join('\n');
    const lastChar = fullText.trim().slice(-1);
    if (!/[。！？.!?]$/.test(lastChar)) {
        // 如果最后一段很短（小于30字符），可能被截断，移除最后一段
        const lastNewlineIndex = fullText.lastIndexOf('\n');
        if (lastNewlineIndex !== -1) {
            const lastParagraph = fullText.slice(lastNewlineIndex + 1).trim();
            if (lastParagraph.length < 30) {
                fullText = fullText.slice(0, lastNewlineIndex).trim();
            }
        } else {
            // 单行且不完整且很短，可能整个无效
            if (fullText.length < 30) {
                fullText = '';
            }
        }
    }

    return fullText;
}
