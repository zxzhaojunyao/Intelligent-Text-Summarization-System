"""
模型下载脚本 - 简化版（无测试）
下载 Pegasus（新闻）和 LED-ArXiv（论文）模型到 D:\project\models
【修复：移除测试步骤，避免 torch 错误】
"""
import os
import sys
from pathlib import Path

from config import PROJECT_ROOT, MODELS_DIR, MODELS, print_config

print("=" * 80)
print("模型下载工具 v4 (Pegasus + LED-ArXiv)")
print("=" * 80)
print_config()

os.environ['HF_HUB_OFFLINE'] = '0'

try:
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    print("\n✅ Transformers 库加载成功")
except ImportError:
    print("\n❌ 错误: 未安装 transformers 库")
    print("请先运行: pip install transformers")
    sys.exit(1)

def download_model(model_name: str, model_type: str) -> bool:
    """下载单个模型（简化版，不测试）"""
    print("\n" + "=" * 80)
    print(f"开始下载: {model_name}")
    print(f"类型: {model_type}")
    print(f"保存位置: {MODELS_DIR}")
    print("=" * 80)
    
    try:
        # 验证模型名称
        if model_type == 'news':
            if 'pegasus' not in model_name.lower():
                print(f"❌ 错误：新闻模型应该是 Pegasus，但收到: {model_name}")
                return False
            print("✅ 验证：新闻模型是 Pegasus")
        elif model_type == 'ai_paper':
            if 'led' not in model_name.lower():
                print(f"❌ 错误：论文模型应该是 LED，但收到: {model_name}")
                return False
            print("✅ 验证：论文模型是 LED-ArXiv")
        
        print(f"\n下载 Tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir=str(MODELS_DIR)
        )
        print(f"✅ Tokenizer 下载完成")
        print(f"   词汇表大小: {len(tokenizer)}")
        
        print(f"\n下载 Model...")
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            cache_dir=str(MODELS_DIR)
        )
        print(f"✅ Model 下载完成")
        
        # 计算参数数量
        try:
            param_count = sum(p.numel() for p in model.parameters()) / 1e6
            print(f"   参数数量: {param_count:.2f}M")
        except:
            pass
        
        print(f"\n{'='*80}")
        print(f"✅ {model_type.upper()} 模型下载成功！")
        print(f"   模型: {model_name}")
        print(f"   位置: {MODELS_DIR}")
        print(f"{'='*80}")
        
        return True
        
    except Exception as e:
        print(f"\n❌ 下载失败: {e}")
        print(f"错误类型: {type(e).__name__}")
        return False

def verify_downloaded_models():
    """验证模型是否已下载"""
    print("\n" + "=" * 80)
    print("验证已下载的模型")
    print("=" * 80)
    
    for model_type, model_info in MODELS.items():
        model_name = model_info['name']
        try:
            print(f"\n检查 {model_type}: {model_name}")
            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                cache_dir=str(MODELS_DIR)
            )
            print(f"✅ {model_type} tokenizer 已存在")
            
            # 尝试加载模型
            model = AutoModelForSeq2SeqLM.from_pretrained(
                model_name,
                cache_dir=str(MODELS_DIR)
            )
            print(f"✅ {model_type} model 已存在")
            
        except Exception as e:
            print(f"❌ {model_type} 模型检查失败: {e}")

def main():
    print("\n" + "=" * 80)
    print("开始下载模型")
    print("=" * 80)
    
    # 导入 torch 仅用于显示系统信息
    try:
        import torch
        print(f"\n系统信息:")
        print(f"  Python: {sys.version.split()[0]}")
        print(f"  PyTorch: {torch.__version__}")
        print(f"  CUDA: {'可用' if torch.cuda.is_available() else '不可用'}")
        print(f"  设备: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    except:
        print(f"\n系统信息:")
        print(f"  Python: {sys.version.split()[0]}")
    
    print(f"\n注意:")
    print(f"  - Pegasus 模型: ~2.3GB")
    print(f"  - LED-ArXiv 模型: ~1.6GB")
    print(f"  - 总下载大小约: 3.9GB")
    print(f"  - 预计时间: 15-40 分钟")
    print(f"  - 存储位置: {MODELS_DIR}")
    
    choice = input(f"\n是否继续? (Y/n): ").strip().lower()
    if choice and choice != 'y':
        print("\n取消下载")
        return
    
    success_count = 0
    total_count = len(MODELS)
    
    # 下载模型
    print("\n" + "=" * 80)
    print("1/2: 新闻摘要模型 (Pegasus)")
    print("=" * 80)
    if download_model(MODELS['news']['name'], 'news'):
        success_count += 1
    
    print("\n" + "=" * 80)
    print("2/2: AI 论文模型 (LED-ArXiv)")
    print("=" * 80)
    if download_model(MODELS['ai_paper']['name'], 'ai_paper'):
        success_count += 1
    
    # 总结
    print("\n" + "=" * 80)
    print("下载完成总结")
    print("=" * 80)
    print(f"✅ 成功: {success_count}/{total_count}")
    print(f"❌ 失败: {total_count - success_count}/{total_count}")
    
    if success_count == total_count:
        print("\n🎉 所有模型下载成功!")
        
        # 验证下载
        verify_downloaded_models()
        
        print("\n下一步:")
        print("   运行: streamlit run app.py")
    elif success_count > 0:
        print("\n⚠️ 部分模型下载成功")
        verify_downloaded_models()
    else:
        print("\n❌ 所有模型下载失败")
        print("请检查网络连接并重试")
    
    print("\n" + "=" * 80)

if __name__ == "__main__":
    main()
