import jiwer
from rouge_score import rouge_scorer
import re

class Evaluator:
    def __init__(self):
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

    def compute_wer(self, reference: str, hypothesis: str) -> float:
        """
        Compute Word Error Rate (WER) between a reference transcript and whisper's output.
        Returns a float between 0.0 and 1.0 (or higher).
        """
        # Basic normalization: lowercasing and basic punctuation removal
        ref_norm = re.sub(r'[^\w\s]', '', reference.lower().strip())
        hyp_norm = re.sub(r'[^\w\s]', '', hypothesis.lower().strip())
        
        if not ref_norm:
            return 0.0
            
        return jiwer.wer(ref_norm, hyp_norm)

    def compute_rouge(self, reference_summary: str, generated_summary: str) -> dict:
        """
        Compute ROUGE scores comparing the generated summary/answer to a reference.
        """
        if not reference_summary:
            return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
            
        scores = self.rouge_scorer.score(reference_summary, generated_summary)
        
        return {
            "rouge1": scores['rouge1'].fmeasure,
            "rouge2": scores['rouge2'].fmeasure,
            "rougeL": scores['rougeL'].fmeasure
        }

# Singleton instance for easy importing
evaluator = Evaluator()
