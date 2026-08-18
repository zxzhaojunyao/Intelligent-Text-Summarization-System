# Intelligent Text Summarization System

多场景智能文本摘要系统 —— 基于 Hugging Face Transformers 的长文本摘要应用，支持多种输入格式与摘要模型，内置 ROUGE 效果评估。

> Group project (CDS521) · Lingnan University

## 功能特性

- **多输入源**：直接输入文本，或上传 PDF / DOCX 文档自动解析
- **多模型支持**：Pegasus / LED 等摘要模型可切换，按内容类型（新闻 / 论文 / 报告）选择摘要策略
- **可调摘要长度**：根据场景选择不同压缩比
- **效果评估**：内置 ROUGE-1 / ROUGE-2 / ROUGE-L 指标，量化摘要质量
- **Web 界面**：Streamlit 交互式界面，开箱即用

## 项目结构

```
├── app.py                  # Streamlit 应用入口
├── summarizer.py           # 摘要核心逻辑（模型加载、推理）
├── file_processor.py       # PDF / DOCX 文件解析
├── evaluate_summary.py     # ROUGE 评估模块
├── download_models.py      # 模型下载工具
├── config.py               # 模型与参数配置
├── requirements.txt        # 依赖清单
└── docs/                   # 演示文稿等资料
```

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 下载模型权重
python download_models.py

# 3. 启动应用
streamlit run app.py
```

## 评估

使用 `evaluate_summary.py` 对生成的摘要计算 ROUGE 指标，形成「输入 — 解析 — 生成 — 评估 — 反馈」的完整闭环。

## License

For educational and portfolio purposes.
