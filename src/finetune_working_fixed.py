import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model
from datasets import load_dataset
import json
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(message)s')

class WorkingFineTuner:
    def __init__(self):
        # Use a small model for CPU fine-tuning
        self.model_name = "microsoft/DialoGPT-small"
        self.data_output_dir = "processed_data"
        self.train_file = os.path.join(self.data_output_dir, "train_data.json")
        self.val_file = os.path.join(self.data_output_dir, "val_data.json")
        self.output_dir = "fine_tuned_model"
        os.makedirs(self.output_dir, exist_ok=True)

        # LoRA configuration for efficient fine-tuning
        self.lora_config = LoraConfig(
            r=8,  # Reduced for CPU
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )

    def load_model_and_tokenizer(self):
        """Load model and tokenizer"""
        logging.info(f"Loading model: {self.model_name}")
        
        # Load model for CPU
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float32,
            device_map="cpu"
        )
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"

        # Apply LoRA
        self.model = get_peft_model(self.model, self.lora_config)
        self.model.print_trainable_parameters()
        logging.info("Model and tokenizer loaded successfully.")

    def load_and_prepare_dataset(self):
        """Load and prepare dataset"""
        logging.info(f"Loading dataset from {self.train_file}")
        
        # Load datasets
        train_dataset = load_dataset('json', data_files=self.train_file, split='train')
        val_dataset = load_dataset('json', data_files=self.val_file, split='train')

        def tokenize_function(examples):
            # Format prompts for instruction-following
            prompts = []
            for instruction, input_text, output_text in zip(examples['instruction'], examples['input'], examples['output']):
                if input_text and input_text.strip():
                    prompt = f"Instruction: {instruction}\nInput: {input_text}\nResponse: {output_text}"
                else:
                    prompt = f"Instruction: {instruction}\nResponse: {output_text}"
                prompts.append(prompt)
            
            # Tokenize
            tokenized = self.tokenizer(
                prompts, 
                truncation=True, 
                padding=True, 
                max_length=128,  # Reduced for CPU
                return_tensors=None
            )
            
            # Add labels for causal language modeling
            tokenized['labels'] = tokenized['input_ids'].copy()
            
            return tokenized

        # Process datasets
        self.tokenized_train_dataset = train_dataset.map(
            tokenize_function, 
            batched=True, 
            remove_columns=train_dataset.column_names
        )
        self.tokenized_val_dataset = val_dataset.map(
            tokenize_function, 
            batched=True, 
            remove_columns=val_dataset.column_names
        )
        
        logging.info(f"Dataset prepared: {len(self.tokenized_train_dataset)} train, {len(self.tokenized_val_dataset)} val")

    def setup_training_arguments(self):
        """Setup training arguments"""
        logging.info("Setting up training arguments.")
        
        # Use minimal training arguments to avoid accelerate issues
        self.training_arguments = TrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=1,  # Single epoch for testing
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=8,  # Increased for CPU
            optim="adamw_torch",
            save_steps=100,
            logging_steps=10,
            learning_rate=1e-4,  # Lower learning rate for CPU
            weight_decay=0.001,
            fp16=False,
            bf16=False,
            max_grad_norm=0.3,
            warmup_ratio=0.1,
            group_by_length=True,
            lr_scheduler_type="constant",  # Changed to constant to avoid issues
            evaluation_strategy="steps",  # Use evaluation_strategy instead of eval_strategy
            eval_steps=100,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            remove_unused_columns=False,
            dataloader_pin_memory=False,  # Important for CPU
            # Remove problematic accelerate settings
            ddp_find_unused_parameters=False,
            dataloader_num_workers=0,
        )
        logging.info("Training arguments configured.")

    def train(self):
        """Start training"""
        logging.info("Starting fine-tuning process...")
        
        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,
        )
        
        # Trainer
        trainer = Trainer(
            model=self.model,
            args=self.training_arguments,
            train_dataset=self.tokenized_train_dataset,
            eval_dataset=self.tokenized_val_dataset,
            data_collator=data_collator,
        )
        
        # Train
        logging.info("Training started... This may take a while on CPU.")
        trainer.train()
        
        # Save model
        trainer.save_model(self.output_dir)
        self.tokenizer.save_pretrained(self.output_dir)
        
        logging.info(f"✅ Fine-tuning complete! Model saved to {self.output_dir}")
        logging.info("You can now test the fine-tuned model!")

def main():
    """Main function"""
    logging.info("🚀 Starting Educational AI Fine-tuning (Fixed Version)")
    logging.info("=" * 50)
    
    try:
        finetuner = WorkingFineTuner()
        
        # Step 1: Load model
        finetuner.load_model_and_tokenizer()
        
        # Step 2: Prepare dataset
        finetuner.load_and_prepare_dataset()
        
        # Step 3: Setup training
        finetuner.setup_training_arguments()
        
        # Step 4: Train
        finetuner.train()
        
        logging.info("🎉 Fine-tuning completed successfully!")
        
    except Exception as e:
        logging.error(f"❌ Fine-tuning failed: {e}")
        logging.error("This might be a dependency compatibility issue.")
        logging.error("Try updating your packages or check the error details above.")
        raise

if __name__ == "__main__":
    main()
