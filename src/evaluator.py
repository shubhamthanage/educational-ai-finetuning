"""
Comprehensive Model Evaluation Suite
Advanced metrics for educational AI model assessment
"""

import json
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path
from dataclasses import dataclass
import re

# NLP evaluation libraries
from rouge_score import rouge_scorer
from bert_score import score as bert_score
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sklearn.metrics import accuracy_score, f1_score
import torch
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class EvaluationResult:
    """Structure for evaluation results"""
    metric_name: str
    score: float
    details: Dict = None
    
@dataclass
class ModelComparison:
    """Structure for model comparison results"""
    model_name: str
    overall_score: float
    metrics: Dict[str, float]
    sample_predictions: List[Dict] = None

class EducationalEvaluator:
    """Comprehensive evaluator for educational AI models"""
    
    def __init__(self):
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        self.sentence_transformer = None
        self.bert_tokenizer = None
        self.bert_model = None
        
        # Load sentence transformer for semantic similarity
        try:
            self.sentence_transformer = SentenceTransformer('all-MiniLM-L6-v2')
            logger.info("Sentence transformer loaded successfully")
        except Exception as e:
            logger.warning(f"Failed to load sentence transformer: {e}")
    
    def evaluate_model_predictions(self, predictions: List[Dict], test_data: List[Dict]) -> Dict[str, EvaluationResult]:
        """Comprehensive evaluation of model predictions"""
        logger.info("Starting comprehensive model evaluation...")
        
        results = {}
        
        # Extract predictions and references
        predicted_responses = [pred.get('generated_response', '') for pred in predictions]
        reference_responses = [ref.get('response', '') for ref in test_data[:len(predictions)]]
        instructions = [ref.get('instruction', '') for ref in test_data[:len(predictions)]]
        
        # 1. ROUGE Scores
        rouge_results = self._evaluate_rouge(predicted_responses, reference_responses)
        results.update(rouge_results)
        
        # 2. BLEU Scores
        bleu_result = self._evaluate_bleu(predicted_responses, reference_responses)
        results['bleu'] = bleu_result
        
        # 3. BERTScore
        bert_result = self._evaluate_bert_score(predicted_responses, reference_responses)
        results['bert_score'] = bert_result
        
        # 4. Semantic Similarity
        semantic_result = self._evaluate_semantic_similarity(predicted_responses, reference_responses)
        results['semantic_similarity'] = semantic_result
        
        # 5. Educational Quality Metrics
        educational_results = self._evaluate_educational_quality(predictions, instructions)
        results.update(educational_results)
        
        # 6. Response Quality Metrics
        quality_results = self._evaluate_response_quality(predicted_responses)
        results.update(quality_results)
        
        # 7. Instruction Following
        instruction_result = self._evaluate_instruction_following(predictions, instructions)
        results['instruction_following'] = instruction_result
        
        logger.info("Model evaluation completed")
        return results
    
    def _evaluate_rouge(self, predictions: List[str], references: List[str]) -> Dict[str, EvaluationResult]:
        """Evaluate ROUGE scores"""
        rouge_scores = {'rouge1': [], 'rouge2': [], 'rougeL': []}
        
        for pred, ref in zip(predictions, references):
            scores = self.rouge_scorer.score(ref, pred)
            for metric in rouge_scores:
                rouge_scores[metric].append(scores[metric].fmeasure)
        
        results = {}
        for metric, scores in rouge_scores.items():
            results[metric] = EvaluationResult(
                metric_name=metric.upper(),
                score=np.mean(scores),
                details={'std': np.std(scores), 'scores': scores}
            )
        
        return results
    
    def _evaluate_bleu(self, predictions: List[str], references: List[str]) -> EvaluationResult:
        """Evaluate BLEU scores"""
        bleu_scores = []
        smoothing = SmoothingFunction()
        
        for pred, ref in zip(predictions, references):
            pred_tokens = pred.split()
            ref_tokens = [ref.split()]  # BLEU expects list of reference token lists
            
            try:
                score = sentence_bleu(ref_tokens, pred_tokens, smoothing_function=smoothing.method1)
                bleu_scores.append(score)
            except:
                bleu_scores.append(0.0)
        
        return EvaluationResult(
            metric_name="BLEU",
            score=np.mean(bleu_scores),
            details={'std': np.std(bleu_scores), 'scores': bleu_scores}
        )
    
    def _evaluate_bert_score(self, predictions: List[str], references: List[str]) -> EvaluationResult:
        """Evaluate BERTScore"""
        try:
            P, R, F1 = bert_score(predictions, references, lang='en', verbose=False)
            
            return EvaluationResult(
                metric_name="BERTScore",
                score=F1.mean().item(),
                details={
                    'precision': P.mean().item(),
                    'recall': R.mean().item(),
                    'f1_std': F1.std().item()
                }
            )
        except Exception as e:
            logger.warning(f"BERTScore evaluation failed: {e}")
            return EvaluationResult(metric_name="BERTScore", score=0.0)
    
    def _evaluate_semantic_similarity(self, predictions: List[str], references: List[str]) -> EvaluationResult:
        """Evaluate semantic similarity using sentence transformers"""
        if not self.sentence_transformer:
            return EvaluationResult(metric_name="Semantic Similarity", score=0.0)
        
        try:
            # Encode sentences
            pred_embeddings = self.sentence_transformer.encode(predictions)
            ref_embeddings = self.sentence_transformer.encode(references)
            
            # Calculate cosine similarities
            similarities = []
            for pred_emb, ref_emb in zip(pred_embeddings, ref_embeddings):
                similarity = np.dot(pred_emb, ref_emb) / (np.linalg.norm(pred_emb) * np.linalg.norm(ref_emb))
                similarities.append(similarity)
            
            return EvaluationResult(
                metric_name="Semantic Similarity",
                score=np.mean(similarities),
                details={'std': np.std(similarities), 'similarities': similarities}
            )
        except Exception as e:
            logger.warning(f"Semantic similarity evaluation failed: {e}")
            return EvaluationResult(metric_name="Semantic Similarity", score=0.0)
    
    def _evaluate_educational_quality(self, predictions: List[Dict], instructions: List[str]) -> Dict[str, EvaluationResult]:
        """Evaluate educational quality metrics"""
        results = {}
        
        # Educational indicators
        educational_keywords = [
            'example', 'concept', 'principle', 'method', 'technique', 'approach',
            'understand', 'learn', 'explain', 'demonstrate', 'practice', 'apply'
        ]
        
        # Clarity indicators
        clarity_keywords = [
            'first', 'second', 'next', 'then', 'finally', 'therefore', 'because',
            'step', 'process', 'procedure', 'stage', 'phase'
        ]
        
        educational_scores = []
        clarity_scores = []
        completeness_scores = []
        
        for pred_dict, instruction in zip(predictions, instructions):
            response = pred_dict.get('generated_response', '').lower()
            
            # Educational content score
            edu_score = sum(1 for keyword in educational_keywords if keyword in response) / len(educational_keywords)
            educational_scores.append(edu_score)
            
            # Clarity score
            clarity_score = sum(1 for keyword in clarity_keywords if keyword in response) / len(clarity_keywords)
            clarity_scores.append(clarity_score)
            
            # Completeness score (based on response length and instruction complexity)
            instruction_length = len(instruction.split())
            response_length = len(response.split())
            completeness = min(response_length / max(instruction_length * 3, 20), 1.0)  # Expected 3x response length
            completeness_scores.append(completeness)
        
        results['educational_content'] = EvaluationResult(
            metric_name="Educational Content",
            score=np.mean(educational_scores),
            details={'std': np.std(educational_scores)}
        )
        
        results['clarity'] = EvaluationResult(
            metric_name="Clarity",
            score=np.mean(clarity_scores),
            details={'std': np.std(clarity_scores)}
        )
        
        results['completeness'] = EvaluationResult(
            metric_name="Completeness",
            score=np.mean(completeness_scores),
            details={'std': np.std(completeness_scores)}
        )
        
        return results
    
    def _evaluate_response_quality(self, predictions: List[str]) -> Dict[str, EvaluationResult]:
        """Evaluate response quality metrics"""
        results = {}
        
        coherence_scores = []
        fluency_scores = []
        informativeness_scores = []
        
        for response in predictions:
            # Coherence score (based on sentence structure and transitions)
            sentences = nltk.sent_tokenize(response)
            coherence = self._calculate_coherence(sentences)
            coherence_scores.append(coherence)
            
            # Fluency score (based on grammar and readability)
            fluency = self._calculate_fluency(response)
            fluency_scores.append(fluency)
            
            # Informativeness score (based on content density)
            informativeness = self._calculate_informativeness(response)
            informativeness_scores.append(informativeness)
        
        results['coherence'] = EvaluationResult(
            metric_name="Coherence",
            score=np.mean(coherence_scores),
            details={'std': np.std(coherence_scores)}
        )
        
        results['fluency'] = EvaluationResult(
            metric_name="Fluency",
            score=np.mean(fluency_scores),
            details={'std': np.std(fluency_scores)}
        )
        
        results['informativeness'] = EvaluationResult(
            metric_name="Informativeness",
            score=np.mean(informativeness_scores),
            details={'std': np.std(informativeness_scores)}
        )
        
        return results
    
    def _evaluate_instruction_following(self, predictions: List[Dict], instructions: List[str]) -> EvaluationResult:
        """Evaluate how well the model follows instructions"""
        following_scores = []
        
        for pred_dict, instruction in zip(predictions, instructions):
            response = pred_dict.get('generated_response', '')
            score = self._calculate_instruction_following_score(instruction, response)
            following_scores.append(score)
        
        return EvaluationResult(
            metric_name="Instruction Following",
            score=np.mean(following_scores),
            details={'std': np.std(following_scores), 'scores': following_scores}
        )
    
    def _calculate_coherence(self, sentences: List[str]) -> float:
        """Calculate coherence score based on sentence structure"""
        if len(sentences) <= 1:
            return 0.5
        
        # Simple coherence heuristics
        transition_words = ['however', 'therefore', 'moreover', 'furthermore', 'additionally', 
                          'consequently', 'meanwhile', 'similarly', 'in contrast', 'for example']
        
        coherence_indicators = 0
        total_sentences = len(sentences)
        
        for sentence in sentences:
            sentence_lower = sentence.lower()
            # Check for transition words
            if any(word in sentence_lower for word in transition_words):
                coherence_indicators += 1
            
            # Check for pronouns indicating continuity
            if any(pronoun in sentence_lower for pronoun in ['this', 'that', 'these', 'those', 'it']):
                coherence_indicators += 0.5
        
        return min(coherence_indicators / total_sentences, 1.0)
    
    def _calculate_fluency(self, text: str) -> float:
        """Calculate fluency score based on grammar and readability"""
        # Simple fluency heuristics
        sentences = nltk.sent_tokenize(text)
        if not sentences:
            return 0.0
        
        fluency_score = 0.0
        
        # Average sentence length (moderate length is better)
        avg_sentence_length = np.mean([len(sentence.split()) for sentence in sentences])
        length_score = 1.0 - abs(avg_sentence_length - 15) / 30  # Optimal around 15 words
        fluency_score += max(length_score, 0.0) * 0.3
        
        # Punctuation usage
        punctuation_count = sum(1 for char in text if char in '.,!?;:')
        punct_ratio = punctuation_count / len(text.split())
        punct_score = min(punct_ratio * 10, 1.0)  # Good punctuation ratio
        fluency_score += punct_score * 0.2
        
        # Vocabulary diversity
        words = text.lower().split()
        unique_words = len(set(words))
        diversity = unique_words / len(words) if words else 0
        fluency_score += diversity * 0.3
        
        # Grammar indicators (simple heuristics)
        grammar_score = 0.8  # Default assumption of good grammar
        if text.count('  ') > 2:  # Multiple spaces indicate potential issues
            grammar_score -= 0.1
        
        fluency_score += grammar_score * 0.2
        
        return min(fluency_score, 1.0)
    
    def _calculate_informativeness(self, text: str) -> float:
        """Calculate informativeness score based on content density"""
        words = text.split()
        if not words:
            return 0.0
        
        # Content words vs function words
        function_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
                         'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being'}
        
        content_words = [word for word in words if word.lower() not in function_words]
        content_ratio = len(content_words) / len(words)
        
        # Technical/educational terms
        technical_terms = ['algorithm', 'model', 'data', 'training', 'learning', 'neural', 
                          'network', 'artificial', 'intelligence', 'machine', 'deep', 'method']
        
        technical_count = sum(1 for word in words if word.lower() in technical_terms)
        technical_score = min(technical_count / len(words) * 10, 0.3)
        
        return min(content_ratio * 0.7 + technical_score, 1.0)
    
    def _calculate_instruction_following_score(self, instruction: str, response: str) -> float:
        """Calculate how well the response follows the instruction"""
        instruction_lower = instruction.lower()
        response_lower = response.lower()
        
        score = 0.0
        
        # Check for question type matching
        if 'explain' in instruction_lower:
            if any(word in response_lower for word in ['because', 'since', 'due to', 'reason']):
                score += 0.3
        
        if 'example' in instruction_lower:
            if any(word in response_lower for word in ['for example', 'such as', 'instance', 'like']):
                score += 0.3
        
        if 'list' in instruction_lower or 'steps' in instruction_lower:
            if any(word in response_lower for word in ['first', 'second', 'next', '1.', '2.']):
                score += 0.3
        
        if 'compare' in instruction_lower:
            if any(word in response_lower for word in ['difference', 'similar', 'unlike', 'whereas']):
                score += 0.3
        
        # Check for keyword overlap
        instruction_keywords = set(re.findall(r'\b\w+\b', instruction_lower))
        response_keywords = set(re.findall(r'\b\w+\b', response_lower))
        
        keyword_overlap = len(instruction_keywords.intersection(response_keywords))
        keyword_score = min(keyword_overlap / len(instruction_keywords), 0.4) if instruction_keywords else 0
        score += keyword_score
        
        # Response length appropriateness
        instruction_length = len(instruction.split())
        response_length = len(response.split())
        
        if instruction_length < 10 and response_length > 20:  # Simple question, detailed answer
            score += 0.3
        elif instruction_length >= 10 and response_length > instruction_length:  # Complex question, comprehensive answer
            score += 0.3
        
        return min(score, 1.0)
    
    def compare_models(self, model_results: Dict[str, Dict]) -> List[ModelComparison]:
        """Compare multiple models based on evaluation results"""
        comparisons = []
        
        for model_name, results in model_results.items():
            # Calculate overall score (weighted average of key metrics)
            weights = {
                'rouge1': 0.15,
                'rouge2': 0.15,
                'rougeL': 0.15,
                'bleu': 0.1,
                'bert_score': 0.2,
                'semantic_similarity': 0.15,
                'educational_content': 0.1
            }
            
            overall_score = 0.0
            total_weight = 0.0
            metrics = {}
            
            for metric_name, weight in weights.items():
                if metric_name in results:
                    score = results[metric_name].score
                    overall_score += score * weight
                    total_weight += weight
                    metrics[metric_name] = score
            
            if total_weight > 0:
                overall_score /= total_weight
            
            comparisons.append(ModelComparison(
                model_name=model_name,
                overall_score=overall_score,
                metrics=metrics
            ))
        
        # Sort by overall score
        comparisons.sort(key=lambda x: x.overall_score, reverse=True)
        
        return comparisons
    
    def generate_evaluation_report(self, results: Dict[str, EvaluationResult], 
                                 model_name: str = "Model") -> str:
        """Generate a comprehensive evaluation report"""
        report = f"""
# {model_name} Evaluation Report

## Overall Performance Summary

"""
        
        # Calculate overall score
        key_metrics = ['rouge1', 'bleu', 'bert_score', 'semantic_similarity', 'educational_content']
        overall_scores = []
        
        for metric in key_metrics:
            if metric in results:
                overall_scores.append(results[metric].score)
        
        overall_score = np.mean(overall_scores) if overall_scores else 0.0
        
        report += f"**Overall Score: {overall_score:.3f}**\n\n"
        
        # Detailed metrics
        report += "## Detailed Metrics\n\n"
        
        categories = {
            "Language Quality": ['rouge1', 'rouge2', 'rougeL', 'bleu', 'bert_score'],
            "Semantic Understanding": ['semantic_similarity', 'instruction_following'],
            "Educational Quality": ['educational_content', 'clarity', 'completeness'],
            "Response Quality": ['coherence', 'fluency', 'informativeness']
        }
        
        for category, metrics in categories.items():
            report += f"### {category}\n\n"
            
            for metric in metrics:
                if metric in results:
                    result = results[metric]
                    report += f"- **{result.metric_name}**: {result.score:.3f}\n"
            
            report += "\n"
        
        # Recommendations
        report += "## Recommendations\n\n"
        
        if overall_score < 0.6:
            report += "- Consider additional training with more diverse educational content\n"
            report += "- Focus on improving instruction following capabilities\n"
        elif overall_score < 0.8:
            report += "- Fine-tune response clarity and educational structure\n"
            report += "- Enhance semantic understanding of educational concepts\n"
        else:
            report += "- Excellent performance! Consider deployment for educational applications\n"
            report += "- Monitor for potential improvements in specific domain areas\n"
        
        return report
    
    def save_evaluation_results(self, results: Dict[str, EvaluationResult], 
                              output_file: str = "evaluation_results.json"):
        """Save evaluation results to file"""
        # Convert results to serializable format
        serializable_results = {}
        
        for metric_name, result in results.items():
            serializable_results[metric_name] = {
                'metric_name': result.metric_name,
                'score': result.score,
                'details': result.details if result.details else {}
            }
        
        with open(output_file, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        logger.info(f"Evaluation results saved to {output_file}")


def main():
    """Main evaluation function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Educational AI Model Evaluation")
    parser.add_argument("--predictions-file", required=True, help="Model predictions file")
    parser.add_argument("--test-file", required=True, help="Test data file")
    parser.add_argument("--output-file", default="evaluation_results.json", help="Output file")
    parser.add_argument("--model-name", default="Model", help="Model name for report")
    parser.add_argument("--generate-report", action="store_true", help="Generate evaluation report")
    
    args = parser.parse_args()
    
    # Load data
    with open(args.predictions_file, 'r') as f:
        predictions = json.load(f)
    
    with open(args.test_file, 'r') as f:
        test_data = json.load(f)
    
    # Initialize evaluator
    evaluator = EducationalEvaluator()
    
    # Run evaluation
    results = evaluator.evaluate_model_predictions(predictions, test_data)
    
    # Save results
    evaluator.save_evaluation_results(results, args.output_file)
    
    # Generate report if requested
    if args.generate_report:
        report = evaluator.generate_evaluation_report(results, args.model_name)
        report_file = args.output_file.replace('.json', '_report.md')
        
        with open(report_file, 'w') as f:
            f.write(report)
        
        print(f"Evaluation report generated: {report_file}")
    
    # Print summary
    print("\nEvaluation Summary:")
    for metric_name, result in results.items():
        print(f"{result.metric_name}: {result.score:.3f}")


if __name__ == "__main__":
    main()
