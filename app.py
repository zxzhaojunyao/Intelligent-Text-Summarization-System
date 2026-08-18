# ✅ 必须在最最最前面，在任何 import 之前设置！
import os
from pathlib import Path

PROJECT_ROOT = Path(r"D:\project")
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

os.environ['HF_HOME'] = str(MODELS_DIR)
os.environ['TRANSFORMERS_CACHE'] = str(MODELS_DIR)
os.environ['HF_DATASETS_CACHE'] = str(MODELS_DIR)
os.environ['HUGGINGFACE_HUB_CACHE'] = str(MODELS_DIR)
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

print(f"✅ 模型缓存目录已设置: {os.environ['HF_HOME']}")

# 现在才能导入其他东西
import streamlit as st
import logging
from summarizer import generate_summary
from file_processor import process_file
from evaluate_summary import evaluate_summary
from config import DEVICE_OPTIONS, DEFAULT_DEVICE

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(page_title="智能文本摘要系统 v5.0", layout="wide")

st.title("🎯 智能文本摘要系统 v5.0")
st.markdown("✨ Pegasus (新闻) · LED-ArXiv (论文) · GPU/CPU · 完整分析")

with st.sidebar:
    st.header("⚙️ 设置")
    
    st.subheader("设备选择")
    device_choice = st.radio(
        "选择计算设备:",
        options=list(DEVICE_OPTIONS.keys()),
        format_func=lambda x: DEVICE_OPTIONS[x],
        index=list(DEVICE_OPTIONS.keys()).index(DEFAULT_DEVICE),
        help="GPU 速度快，CPU 兼容性好"
    )
    
    st.divider()
    
    st.subheader("内容类型")
    content_type = st.radio(
        "选择类型:",
        options=["新闻", "论文"],
        help="新闻: Pegasus | 论文: LED-ArXiv"
    )
    
    st.subheader("摘要长度")
    if content_type == "新闻":
        summary_length = st.select_slider(
            "长度偏好:",
            options=['short', 'medium', 'long'],
            value='medium'
        )
    else:
        summary_length = st.select_slider(
            "长度偏好:",
            options=['quick', 'standard', 'comprehensive'],
            value='standard'
        )

st.header("📄 输入方式")
input_method = st.radio(
    "选择输入方式:",
    options=["直接粘贴", "上传文件"],
    horizontal=True
)

if input_method == "直接粘贴":
    text = st.text_area(
        "输入文本:",
        height=200,
        placeholder="粘贴新闻或论文文本..."
    )
    uploaded_file = None
else:
    uploaded_file = st.file_uploader(
        "上传文件:",
        type=["txt", "pdf", "docx"]
    )
    text = None

if st.button("✨ 生成摘要", use_container_width=True):
    try:
        if uploaded_file:
            text = process_file(uploaded_file)
        
        if not text:
            st.warning("⚠️ 请输入或上传文本")
        else:
            text_type = 'news' if content_type == "新闻" else 'ai_paper'
            
            with st.spinner(f"正在生成摘要... (使用 {DEVICE_OPTIONS[device_choice]})"):
                result = generate_summary(
                    text,
                    text_type=text_type,
                    length=summary_length,
                    device_choice=device_choice
                )
            
            st.success("✅ 摘要生成完成！")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("文本类型", result['text_type'].upper())
            with col2:
                st.metric("使用设备", result['device'])
            with col3:
                st.metric("原文字数", f"{result['orig_length']}")
            with col4:
                compression_ratio = (result['summary_length'] / result['orig_length'] * 100) if result['orig_length'] > 0 else 0
                st.metric("压缩率", f"{compression_ratio:.1f}%")
            
            st.divider()
            
            st.subheader("📋 生成的摘要")
            st.write(result['summary'])
            
            st.divider()
            
            with st.expander("📊 质量评估 (点击展开)", expanded=True):
                try:
                    rouge_scores = evaluate_summary(text, result['summary'])
                    
                    st.info("✅ ROUGE 分数（越接近1越好）")
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric(
                            "ROUGE-1",
                            f"{rouge_scores['rouge1']:.3f}",
                            help="单词重叠率"
                        )
                    with col2:
                        st.metric(
                            "ROUGE-2",
                            f"{rouge_scores['rouge2']:.3f}",
                            help="二元词重叠率"
                        )
                    with col3:
                        st.metric(
                            "ROUGE-L",
                            f"{rouge_scores['rougeL']:.3f}",
                            help="最长公共子序列"
                        )
                    
                    avg_rouge = (rouge_scores['rouge1'] + rouge_scores['rouge2'] + rouge_scores['rougeL']) / 3
                    if avg_rouge > 0.4:
                        st.success("✅ 摘要质量优秀！")
                    elif avg_rouge > 0.25:
                        st.info("ℹ️ 摘要质量中等")
                    else:
                        st.warning("⚠️ 摘要质量较低，建议调整参数")
                
                except Exception as e:
                    st.warning(f"⚠️ 评估失败: {str(e)}")
            
            st.divider()
            
            with st.expander("📈 详细统计", expanded=False):
                stat_col1, stat_col2 = st.columns(2)
                
                with stat_col1:
                    st.metric("摘要字数", f"{result['summary_length']}")
                    st.metric("模型名称", result['model'].split('/')[-1])
                
                with stat_col2:
                    if 'ai_domain' in result and result['ai_domain']:
                        st.metric("论文领域", result['ai_domain'])
                    st.metric("长度设置", summary_length)
    
    except Exception as e:
        st.error(f"❌ 错误: {str(e)}")
        logger.error(f"错误: {e}", exc_info=True)
