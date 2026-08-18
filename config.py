import os
import sys
from pathlib import Path

# ✅ 关键修复：必须在导入任何库之前设置这些！
PROJECT_ROOT = Path(r"D:\project")
PROJECT_ROOT.mkdir(exist_ok=True)

MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

# ✅ 必须在最前面设置，在 import transformers 之前
os.environ['HF_HOME'] = str(MODELS_DIR)
os.environ['TRANSFORMERS_CACHE'] = str(MODELS_DIR)
os.environ['HF_DATASETS_CACHE'] = str(MODELS_DIR)
os.environ['HUGGINGFACE_HUB_CACHE'] = str(MODELS_DIR)
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

# ✅ 验证环境变量是否设置正确
if str(MODELS_DIR) not in os.environ.get('HF_HOME', ''):
    print(f"⚠️ 警告：HF_HOME 未正确设置")
else:
    print(f"✅ 模型缓存目录: {os.environ['HF_HOME']}")

DEVICE_OPTIONS = {
    'auto': 'GPU (如可用) / CPU',
    'gpu': 'GPU (强制)',
    'cpu': 'CPU (强制)'
}

DEFAULT_DEVICE = 'auto'

MODELS = {
    'news': {
        'name': 'google/pegasus-cnn_dailymail',
        'type': 'news',
        'max_length': 1024,
        'description': 'Pegasus-CNN-DailyMail',
        'quality': '优秀'
    },
    'ai_paper': {
        'name': 'allenai/led-large-16384-arxiv',
        'type': 'paper',
        'max_length': 16384,
        'description': 'LED-Large-ArXiv',
        'quality': '优秀'
    }
}

AI_DOMAIN_KEYWORDS = {
    'NLP': ['natural language processing', 'nlp', 'bert', 'gpt', 'transformer', 'language model'],
    'Computer_Vision': ['computer vision', 'image', 'cnn', 'convolutional', 'resnet', 'detection'],
    'Machine_Learning': ['machine learning', 'supervised', 'unsupervised', 'classification', 'regression'],
    'Deep_Learning': ['deep learning', 'neural network', 'deep neural', 'dnn', 'backpropagation'],
    'Reinforcement_Learning': ['reinforcement learning', 'rl', 'q-learning', 'policy gradient', 'mdp'],
    'Generative_AI': ['generative', 'gan', 'vae', 'diffusion', 'stable diffusion', 'generation']
}

NEWS_KEYWORDS = [
    'said', 'reported', 'announced', 'according', 'official',
    'statement', 'press', 'news', 'journalist', 'breaking'
]

SUMMARIZATION_CONFIG = {
    'news': {
        'short': {'max_length': 60, 'min_length': 40, 'num_beams': 4},
        'medium': {'max_length': 120, 'min_length': 80, 'num_beams': 6},
        'long': {'max_length': 200, 'min_length': 120, 'num_beams': 8}
    },
    'ai_paper': {
        'quick': {'max_length': 100, 'min_length': 60, 'num_beams': 4},
        'standard': {'max_length': 300, 'min_length': 150, 'num_beams': 6},
        'comprehensive': {'max_length': 500, 'min_length': 250, 'num_beams': 8}
    }
}

LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
LOG_FILE = PROJECT_ROOT / 'app.log'


def print_config():
    """打印配置信息"""
    print("=" * 80)
    print("配置信息")
    print("=" * 80)
    print(f"项目根目录: {PROJECT_ROOT}")
    print(f"模型存储目录: {MODELS_DIR}")
    print(f"HF_HOME: {os.environ.get('HF_HOME')}")
    print(f"TRANSFORMERS_CACHE: {os.environ.get('TRANSFORMERS_CACHE')}")
    print(f"HF_DATASETS_CACHE: {os.environ.get('HF_DATASETS_CACHE')}")
    print(f"HUGGINGFACE_HUB_CACHE: {os.environ.get('HUGGINGFACE_HUB_CACHE')}")
    print("=" * 80)