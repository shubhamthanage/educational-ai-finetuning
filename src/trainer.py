"""
Advanced Fine-tuning Trainer with Real-time Monitoring
Optimized for educational content and supports both local and H100 deployment
"""

import os
import json
import yaml
import torch
import wandb
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import logging
from datetime import datetime

import transformers
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, TrainingArguments, 
    Trainer, DataCollatorForLanguageModeling, EarlyStoppingCallback
)
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from datasets import Dataset, load_dataset
from unsloth import FastLanguageModel
import bitsandbytes as bnb
from trl import SFTTrainer

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class TrainingMetrics:
    """Training metrics tracking"""
    epoch: int
    step: int
    train_loss: float
    eval_loss: float = 0.0
    learning_rate: float = 0.0
    gpu_memory_used: float = 0.0
    timestamp: str = ""

class EducationalTrainer:
    """Advanced trainer for educational content fine-tuning"""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.config = self._load_config(config_path)
        self.model = None
        self.tokenizer = None
        self.training_metrics = []
        
        # Initialize wandb if configured
        if self.config.get('training', {}).get('report_to') == 'wandb':
            self._init_wandb()
    
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file"""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def _init_wandb(self):
        """Initialize Weights & Biases logging"""
        wandb.init(
            project="educational-ai-finetuning",
            name=f"llama-educational-{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            config=self.config
        )
    
    def load_model_and_tokenizer(self):
        """Load model and tokenizer with optimizations"""
        model_config = self.config['model']
        
        try:
            # Use Unsloth for optimized loading
            logger.info(f"Loading model: {model_config['name']}")
            
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_config['name'],
                max_seq_length=model_config['max_seq_length'],
                dtype=None,  # Auto-detect
                load_in_4bit=model_config.get('load_in_4bit', True),
            )
            
            # Configure for training
            self.model = FastLanguageModel.get_peft_model(
                self.model,
                r=self.config['lora']['r'],
                target_modules=self.config['lora']['target_modules'],
                lora_alpha=self.config['lora']['lora_alpha'],
                lora_dropout=self.config['lora']['lora_dropout'],
                bias=self.config['lora']['bias'],
                use_gradient_checkpointing="unsloth",
                random_state=42,
            )
            
        except Exception as e:
            logger.warning(f"Unsloth loading failed, falling back to standard transformers: {e}")
            self._load_standard_model()
        
        logger.info("Model and tokenizer loaded successfully")
    
    def _load_standard_model(self):
        """Fallback to standard transformers loading"""
        model_config = self.config['model']
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_config['base_model'],
            trust_remote_code=True
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model with quantization
        self.model = AutoModelForCausalLM.from_pretrained(
            model_config['base_model'],
            load_in_4bit=model_config.get('load_in_4bit', True),
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16 if model_config['dtype'] == 'float16' else torch.bfloat16
        )
        
        # Apply LoRA
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.config['lora']['r'],
            lora_alpha=self.config['lora']['lora_alpha'],
            lora_dropout=self.config['lora']['lora_dropout'],
            target_modules=self.config['lora']['target_modules'],
            bias=self.config['lora']['bias']
        )
        
        self.model = get_peft_model(self.model, lora_config)
    
    def load_dataset(self, train_file: str, val_file: str = None) -> Tuple[Dataset, Optional[Dataset]]:
        """Load and preprocess training dataset"""
        logger.info(f"Loading dataset from {train_file}")
        
        # Load training data
        with open(train_file, 'r', encoding='utf-8') as f:
            train_data = json.load(f)
        
        # Load validation data if provided
        val_data = None
        if val_file and os.path.exists(val_file):
            with open(val_file, 'r', encoding='utf-8') as f:
                val_data = json.load(f)
        
        # Format data for training
        train_formatted = self._format_data_for_training(train_data)
        val_formatted = self._format_data_for_training(val_data) if val_data else None
        
        # Create datasets
        train_dataset = Dataset.from_list(train_formatted)
        val_dataset = Dataset.from_list(val_formatted) if val_formatted else None
        
        # Tokenize datasets
        train_dataset = train_dataset.map(
            self._tokenize_function,
            batched=True,
            remove_columns=train_dataset.column_names
        )
        
        if val_dataset:
            val_dataset = val_dataset.map(
                self._tokenize_function,
                batched=True,
                remove_columns=val_dataset.column_names
            )
        
        logger.info(f"Training samples: {len(train_dataset)}")
        if val_dataset:
            logger.info(f"Validation samples: {len(val_dataset)}")
        
        return train_dataset, val_dataset
    
    def _format_data_for_training(self, data: List[Dict]) -> List[Dict]:
        """Format data for instruction tuning"""
        formatted_data = []
        template = self.config['data']['instruction_template']
        
        for sample in data:
            # Create formatted text
            formatted_text = template.format(
                instruction=sample['instruction'],
                response=sample['response']
            )
            
            formatted_data.append({
                'text': formatted_text,
                'instruction': sample['instruction'],
                'response': sample['response']
            })
        
        return formatted_data
    
    def _tokenize_function(self, examples):
        """Tokenize examples for training"""
        max_length = self.config['data']['max_length']
        
        # Tokenize the text
        tokenized = self.tokenizer(
            examples['text'],
            truncation=True,
            padding=False,
            max_length=max_length,
            return_tensors=None
        )
        
        # Create labels (same as input_ids for causal LM)
        tokenized['labels'] = tokenized['input_ids'].copy()
        
        return tokenized
    
    def train(self, train_dataset: Dataset, val_dataset: Optional[Dataset] = None):
        """Train the model with advanced monitoring"""
        training_config = self.config['training']
        
        # Setup training arguments
        training_args = TrainingArguments(
            output_dir=training_config['output_dir'],
            num_train_epochs=training_config['num_train_epochs'],
            per_device_train_batch_size=training_config['per_device_train_batch_size'],
            per_device_eval_batch_size=training_config.get('per_device_eval_batch_size', 2),
            gradient_accumulation_steps=training_config['gradient_accumulation_steps'],
            optim=training_config['optim'],
            save_steps=training_config['save_steps'],
            logging_steps=training_config['logging_steps'],
            learning_rate=training_config['learning_rate'],
            weight_decay=training_config['weight_decay'],
            fp16=training_config.get('fp16', False),
            bf16=training_config.get('bf16', True),
            max_grad_norm=training_config['max_grad_norm'],
            max_steps=training_config.get('max_steps', -1),
            warmup_ratio=training_config['warmup_ratio'],
            group_by_length=training_config.get('group_by_length', True),
            lr_scheduler_type=training_config['lr_scheduler_type'],
            report_to=training_config.get('report_to', 'none'),
            evaluation_strategy="steps" if val_dataset else "no",
            eval_steps=training_config['save_steps'] if val_dataset else None,
            save_total_limit=3,
            load_best_model_at_end=True if val_dataset else False,
            metric_for_best_model="eval_loss" if val_dataset else None,
            greater_is_better=False,
            dataloader_pin_memory=False,
            remove_unused_columns=False,
        )
        
        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,
        )
        
        # Initialize trainer
        trainer = SFTTrainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=self.tokenizer,
            data_collator=data_collator,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)] if val_dataset else None,
        )
        
        # Add custom callback for real-time monitoring
        trainer.add_callback(self._create_monitoring_callback())
        
        # Start training
        logger.info("Starting training...")
        trainer.train()
        
        # Save final model
        self._save_model(trainer)
        
        logger.info("Training completed!")
    
    def _create_monitoring_callback(self):
        """Create custom callback for real-time monitoring"""
        class MonitoringCallback(transformers.TrainerCallback):
            def __init__(self, trainer_instance):
                self.trainer_instance = trainer_instance
            
            def on_log(self, args, state, control, logs=None, **kwargs):
                if logs:
                    # Track metrics
                    metrics = TrainingMetrics(
                        epoch=state.epoch,
                        step=state.global_step,
                        train_loss=logs.get('train_loss', 0.0),
                        eval_loss=logs.get('eval_loss', 0.0),
                        learning_rate=logs.get('learning_rate', 0.0),
                        gpu_memory_used=torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0,
                        timestamp=datetime.now().isoformat()
                    )
                    
                    self.trainer_instance.training_metrics.append(metrics)
                    
                    # Log to console
                    logger.info(f"Step {metrics.step}: Loss={metrics.train_loss:.4f}, "
                              f"LR={metrics.learning_rate:.2e}, GPU={metrics.gpu_memory_used:.1f}GB")
        
        return MonitoringCallback(self)
    
    def _save_model(self, trainer):
        """Save the trained model"""
        output_dir = self.config['training']['output_dir']
        
        # Save the model
        trainer.save_model(output_dir)
        
        # Save tokenizer
        self.tokenizer.save_pretrained(output_dir)
        
        # Save training metrics
        metrics_file = os.path.join(output_dir, 'training_metrics.json')
        with open(metrics_file, 'w') as f:
            json.dump([
                {
                    'epoch': m.epoch,
                    'step': m.step,
                    'train_loss': m.train_loss,
                    'eval_loss': m.eval_loss,
                    'learning_rate': m.learning_rate,
                    'gpu_memory_used': m.gpu_memory_used,
                    'timestamp': m.timestamp
                } for m in self.training_metrics
            ], f, indent=2)
        
        logger.info(f"Model saved to {output_dir}")
    
    def evaluate_model(self, test_file: str) -> Dict:
        """Evaluate the trained model"""
        logger.info("Evaluating model...")
        
        # Load test data
        with open(test_file, 'r', encoding='utf-8') as f:
            test_data = json.load(f)
        
        results = {
            'total_samples': len(test_data),
            'average_response_length': 0,
            'sample_predictions': []
        }
        
        # Generate predictions for a sample of test data
        sample_size = min(10, len(test_data))
        for i in range(sample_size):
            sample = test_data[i]
            
            # Generate response
            response = self.generate_response(sample['instruction'])
            
            results['sample_predictions'].append({
                'instruction': sample['instruction'],
                'expected_response': sample['response'],
                'generated_response': response,
                'instruction_length': len(sample['instruction']),
                'expected_length': len(sample['response']),
                'generated_length': len(response)
            })
        
        # Calculate average response length
        results['average_response_length'] = sum(
            len(pred['generated_response']) for pred in results['sample_predictions']
        ) / len(results['sample_predictions'])
        
        # Save evaluation results
        eval_file = os.path.join(self.config['training']['output_dir'], 'evaluation_results.json')
        with open(eval_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Evaluation completed. Results saved to {eval_file}")
        return results
    
    def generate_response(self, instruction: str, max_new_tokens: int = None) -> str:
        """Generate response for a given instruction"""
        if not self.model or not self.tokenizer:
            raise ValueError("Model and tokenizer must be loaded first")
        
        # Format instruction
        template = self.config['data']['instruction_template']
        formatted_input = template.format(instruction=instruction, response="")
        
        # Tokenize input
        inputs = self.tokenizer(formatted_input, return_tensors="pt")
        
        # Move to device
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        
        # Generate
        inference_config = self.config.get('inference', {})
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens or inference_config.get('max_new_tokens', 512),
                temperature=inference_config.get('temperature', 0.7),
                top_p=inference_config.get('top_p', 0.9),
                top_k=inference_config.get('top_k', 50),
                do_sample=inference_config.get('do_sample', True),
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        
        # Decode response
        full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the new generated part
        response = full_response[len(formatted_input):].strip()
        
        return response
    
    def load_trained_model(self, model_path: str):
        """Load a previously trained model"""
        logger.info(f"Loading trained model from {model_path}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype=torch.float16
        )
        
        logger.info("Trained model loaded successfully")
    
    def get_training_stats(self) -> Dict:
        """Get training statistics"""
        if not self.training_metrics:
            return {}
        
        return {
            'total_steps': len(self.training_metrics),
            'final_loss': self.training_metrics[-1].train_loss,
            'best_loss': min(m.train_loss for m in self.training_metrics),
            'total_training_time': self.training_metrics[-1].timestamp,
            'peak_gpu_memory': max(m.gpu_memory_used for m in self.training_metrics),
            'average_loss': sum(m.train_loss for m in self.training_metrics) / len(self.training_metrics)
        }


def main():
    """Main training function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Educational AI Fine-tuning")
    parser.add_argument("--config", default="config.yaml", help="Configuration file")
    parser.add_argument("--train-file", default="train_data.json", help="Training data file")
    parser.add_argument("--val-file", default="val_data.json", help="Validation data file")
    parser.add_argument("--test-file", default="test_data.json", help="Test data file")
    parser.add_argument("--evaluate-only", action="store_true", help="Only evaluate existing model")
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = EducationalTrainer(args.config)
    
    if args.evaluate_only:
        # Load trained model and evaluate
        model_path = trainer.config['training']['output_dir']
        trainer.load_trained_model(model_path)
        results = trainer.evaluate_model(args.test_file)
        print("Evaluation Results:")
        print(json.dumps(results, indent=2))
    else:
        # Full training pipeline
        trainer.load_model_and_tokenizer()
        train_dataset, val_dataset = trainer.load_dataset(args.train_file, args.val_file)
        trainer.train(train_dataset, val_dataset)
        
        # Evaluate if test file provided
        if os.path.exists(args.test_file):
            results = trainer.evaluate_model(args.test_file)
            print("Training and Evaluation completed!")
            print("Final Training Stats:")
            print(json.dumps(trainer.get_training_stats(), indent=2))


if __name__ == "__main__":
    main()
