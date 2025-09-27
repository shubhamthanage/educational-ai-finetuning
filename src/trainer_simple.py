import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model
from datasets import load_dataset
import yaml
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s:%(message)s')

class SimpleFineTuner:
    def __init__(self, config_path='config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        # Use a smaller model for CPU testing
        self.model_name = "microsoft/DialoGPT-small"  # Small model for CPU testing
        self.data_output_dir = "processed_data"
        self.train_file = os.path.join(self.data_output_dir, "train_data.json")
        self.val_file = os.path.join(self.data_output_dir, "val_data.json")
        self.output_dir = "fine_tuned_model"
        os.makedirs(self.output_dir, exist_ok=True)

        # LoRA configuration
        self.lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )

    def load_model_and_tokenizer(self):
        logging.info(f"Loading model: {self.model_name}")
        
        # Load model for CPU
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            dtype=torch.float32,  # Use float32 for CPU
            device_map="cpu"
        )
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        # Properly set up padding token to avoid attention mask warnings
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.tokenizer.padding_side = "right"

        # Apply LoRA
        self.model = get_peft_model(self.model, self.lora_config)
        self.model.print_trainable_parameters()
        logging.info("Model and tokenizer loaded successfully.")

    def load_and_prepare_dataset(self):
        logging.info(f"Loading dataset from {self.train_file} and {self.val_file}")
        
        # Load datasets
        train_dataset = load_dataset('json', data_files=self.train_file, split='train')
        val_dataset = load_dataset('json', data_files=self.val_file, split='train')

        def tokenize_function(examples):
            # Format the prompt for instruction-following
            prompts = []
            for instruction, input_text, output_text in zip(examples['instruction'], examples['input'], examples['output']):
                if input_text and input_text.strip():
                    prompt = f"Instruction: {instruction}\nInput: {input_text}\nResponse: {output_text}"
                else:
                    prompt = f"Instruction: {instruction}\nResponse: {output_text}"
                prompts.append(prompt)
            
            # Tokenize with proper padding and truncation
            tokenized = self.tokenizer(
                prompts, 
                truncation=True, 
                padding=True, 
                max_length=256,
                return_tensors=None  # Return lists, not tensors
            )
            
            # Add labels for causal language modeling
            tokenized['labels'] = tokenized['input_ids'].copy()
            
            return tokenized

        self.tokenized_train_dataset = train_dataset.map(tokenize_function, batched=True, remove_columns=train_dataset.column_names)
        self.tokenized_val_dataset = val_dataset.map(tokenize_function, batched=True, remove_columns=val_dataset.column_names)
        logging.info("Dataset prepared and tokenized.")

    def setup_training_arguments(self):
        logging.info("Setting up training arguments.")
        self.training_arguments = TrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=1,  # Reduced for testing
            per_device_train_batch_size=1,  # Small batch size for CPU
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=4,
            optim="adamw_torch",
            save_steps=50,
            logging_steps=10,
            learning_rate=2e-4,
            weight_decay=0.001,
            fp16=False,
            bf16=False,
            max_grad_norm=0.3,
            max_steps=-1,
            warmup_ratio=0.03,
            group_by_length=True,
            lr_scheduler_type="constant",
            eval_strategy="steps",
            eval_steps=50,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            remove_unused_columns=False,
        )
        logging.info("Training arguments configured.")

    def train(self):
        from transformers import Trainer, DataCollatorForLanguageModeling
        
        logging.info("Starting training process.")
        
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
        trainer.train()
        
        # Save model
        trainer.save_model(self.output_dir)
        self.tokenizer.save_pretrained(self.output_dir)
        logging.info(f"Fine-tuning complete. Model saved to {self.output_dir}")

if __name__ == "__main__":
    finetuner = SimpleFineTuner()
    finetuner.load_model_and_tokenizer()
    finetuner.load_and_prepare_dataset()
    finetuner.setup_training_arguments()
    finetuner.train()
