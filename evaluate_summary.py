import logging
from typing import Dict

logger = logging.getLogger(__name__)

def evaluate_summary(original_text: str, summary_text: str) -> Dict[str, float]:
    try:
        from rouge_score import rouge_scorer
        
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        scores = scorer.score(original_text, summary_text)
        
        result = {
            'rouge1': scores['rouge1'].fmeasure,
            'rouge2': scores['rouge2'].fmeasure,
            'rougeL': scores['rougeL'].fmeasure
        }
        
        logger.info(f"评估完成 - ROUGE-1: {result['rouge1']:.3f}")
        return result
    
    except ImportError:
        logger.error("需要安装 rouge-score: pip install rouge-score")
        return {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}
    except Exception as e:
        logger.error(f"评估失败: {e}")
        return {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}
