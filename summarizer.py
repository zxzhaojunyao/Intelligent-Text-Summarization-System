import re
import logging
from typing import Dict, List, Optional
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from config import MODELS, NEWS_KEYWORDS, AI_DOMAIN_KEYWORDS

logger = logging.getLogger(__name__)

_pipelines = {}
_tokenizers = {}

def get_device(device_choice: str = 'auto'):
    if device_choice == 'gpu':
        if not torch.cuda.is_available():
            logger.warning("GPU 不可用，已切换到 CPU")
            device = -1
            device_name = 'CPU'
        else:
            device = 0
            device_name = f'GPU ({torch.cuda.get_device_name(0)})'
    elif device_choice == 'cpu':
        device = -1
        device_name = 'CPU (强制)'
    else:
        if torch.cuda.is_available():
            device = 0
            device_name = f'GPU ({torch.cuda.get_device_name(0)})'
        else:
            device = -1
            device_name = 'CPU'
    
    logger.info(f"✅ 使用设备: {device_name}")
    return device, device_name

def clean_text(text: str) -> str:
    text = re.sub(r'<[^>]+>', ' ', text)
    text = text.replace('&nbsp;', ' ')
    text = text.replace('&lt;', '<').replace('&gt;', '>').replace('&amp;', '&')
    text = re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f-\x9f]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def classify_text_type(text: str) -> str:
    text_lower = text.lower()
    
    news_keywords_strong = ['said', 'reported', 'announced', 'according', 'official', 'statement', 'press', 'news']
    news_score = sum(2 for kw in news_keywords_strong if kw in text_lower)
    
    academic_keywords = ['abstract', 'introduction', 'methodology', 'experiment', 'result', 'conclusion', 'references', 'paper', 'propose']
    academic_score = sum(3 for kw in academic_keywords if kw in text_lower)
    
    ai_score = sum(sum(1 for kw in keywords if kw in text_lower) for keywords in AI_DOMAIN_KEYWORDS.values())
    
    has_abstract = 'abstract' in text_lower
    has_references = 'references' in text_lower or 'citation' in text_lower
    has_methodology = 'methodology' in text_lower or 'method' in text_lower
    has_introduction = 'introduction' in text_lower
    
    is_paper_structure = (has_abstract and has_references) or (has_abstract and has_introduction) or (has_methodology and has_references)
    
    if is_paper_structure or (academic_score > news_score and academic_score > ai_score):
        return 'ai_paper'
    else:
        return 'news'

def identify_ai_domain(text: str) -> Optional[str]:
    text_lower = text.lower()
    scores = {domain: sum(1 for kw in keywords if kw in text_lower) for domain, keywords in AI_DOMAIN_KEYWORDS.items()}
    
    if not scores or max(scores.values()) == 0:
        return None
    return max(scores, key=scores.get)

def load_model(model_type: str, device_choice: str = 'auto'):
    if model_type in _pipelines and model_type in _tokenizers:
        logger.info(f"✅ 使用已缓存的模型: {model_type}")
        return _pipelines[model_type], _tokenizers[model_type]
    
    try:
        model_name = MODELS[model_type]['name']
        device, device_name = get_device(device_choice)
        
        logger.info(f"加载模型: {model_name}")
        
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        logger.info("✅ Tokenizer 加载完成")
        
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        
        if device >= 0:
            model = model.to(f'cuda:{device}')
        else:
            model = model.cpu()
        
        logger.info(f"✅ 模型加载到 {device_name}")
        
        pipe = pipeline(
            "summarization",
            model=model,
            tokenizer=tokenizer,
            device=device,
            framework="pt"
        )
        
        _pipelines[model_type] = pipe
        _tokenizers[model_type] = tokenizer
        
        logger.info(f"✅ 模型加载成功: {model_type}")
        return pipe, tokenizer
        
    except Exception as e:
        logger.error(f"模型加载失败: {e}", exc_info=True)
        raise

def calculate_optimal_params(text: str, text_type: str, length_hint: str = 'medium') -> Dict:
    if text_type == 'news':
        if length_hint == 'short':
            max_length, min_length, num_beams = 60, 40, 6
        elif length_hint == 'long':
            max_length, min_length, num_beams = 250, 150, 10
        else:
            max_length, min_length, num_beams = 150, 100, 8
    else:
        if length_hint == 'quick':
            max_length, min_length, num_beams = 120, 80, 6
        elif length_hint == 'comprehensive':
            max_length, min_length, num_beams = 600, 300, 12
        else:
            max_length, min_length, num_beams = 400, 200, 10
    
    if min_length >= max_length:
        min_length = max(10, int(max_length * 0.5))
    
    return {
        'max_length': max_length,
        'min_length': min_length,
        'num_beams': num_beams,
        'length_penalty': 2.0,
        'no_repeat_ngram_size': 3,
        'early_stopping': True,
        'do_sample': False
    }

def generate_summary(text: str, text_type: Optional[str] = None, length: str = 'medium', device_choice: str = 'auto', **kwargs) -> Dict:
    try:
        text = clean_text(text)
        
        if not text or len(text) < 50:
            raise ValueError("文本过短")
        
        if text_type is None:
            text_type = classify_text_type(text)
            logger.info(f"自动识别为: {text_type}")
        else:
            logger.info(f"用户指定为: {text_type}")
        
        logger.info(f"★★★ 使用模型: {MODELS[text_type]['name']} ★★★")
        
        ai_domain = None
        if text_type == 'ai_paper':
            ai_domain = identify_ai_domain(text)
        
        pipe, tokenizer = load_model(text_type, device_choice)
        
        max_model_length = 1024 if text_type == 'news' else 12000
        text_tokens = len(tokenizer.encode(text, add_special_tokens=False))
        
        if text_tokens > max_model_length:
            logger.info(f"文本过长，简化处理")
            text = text[:4000]
        
        params = calculate_optimal_params(text, text_type, length)
        logger.info(f"生成参数 - max_length: {params['max_length']}, num_beams: {params['num_beams']}")
        
        output = pipe(
            text,
            max_length=params['max_length'],
            min_length=params['min_length'],
            num_beams=params['num_beams'],
            length_penalty=params['length_penalty'],
            no_repeat_ngram_size=params['no_repeat_ngram_size'],
            early_stopping=params['early_stopping'],
            do_sample=params['do_sample']
        )
        
        summary = clean_text(output[0]['summary_text'])
        logger.info(f"✅ 摘要生成成功 - {len(summary)} 字符")
        
        return {
            'summary': summary,
            'text_type': text_type,
            'model': MODELS[text_type]['name'],
            'device': device_choice,
            'ai_domain': ai_domain,
            'params': params,
            'orig_length': len(text),
            'summary_length': len(summary)
        }
        
    except Exception as e:
        logger.error(f"摘要生成失败: {e}", exc_info=True)
        raise

def clear_cache():
    global _pipelines, _tokenizers
    _pipelines.clear()
    _tokenizers.clear()
    torch.cuda.empty_cache()
    logger.info("缓存已清理")
