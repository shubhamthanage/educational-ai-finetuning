#!/usr/bin/env python3
"""
Simple Fine-tuning Script - Bypasses Accelerate Issues
Uses minimal training arguments and simple approach
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model
from datasets import load_dataset
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(message)s')

def simple_finetune():
    """Simple fine-tuning that avoids accelerate issues"""
    
    # Configuration
    model_name = "microsoft/DialoGPT-small"
    output_dir = "fine_tuned_model"
    data_dir = "processed_data"
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    logging.info("🚀 Starting Simple Fine-tuning (Accelerate-Free)")
    logging.info("=" * 50)
    
    try:
        # Step 1: Load model and tokenizer
        logging.info("📥 Loading model and tokenizer...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            device_map="cpu"
        )
        
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        
        # Step 2: Apply LoRA
        logging.info("🔧 Applying LoRA configuration...")
        lora_config = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
        
        # Step 3: Load dataset
        logging.info("📊 Loading dataset...")
        train_dataset = load_dataset('json', data_files=os.path.join(data_dir, "train_data.json"), split='train')
        val_dataset = load_dataset('json', data_files=os.path.join(data_dir, "val_data.json"), split='train')
        
        def tokenize_function(examples):
            prompts = []
            for instruction, input_text, output_text in zip(examples['instruction'], examples['input'], examples['output']):
                if input_text and input_text.strip():
                    prompt = f"Instruction: {instruction}\nInput: {input_text}\nResponse: {output_text}"
                else:
                    prompt = f"Instruction: {instruction}\nResponse: {output_text}"
                prompts.append(prompt)
            
            tokenized = tokenizer(
                prompts, 
                truncation=True, 
                padding=True, 
                max_length=128,
                return_tensors=None
            )
            tokenized['labels'] = tokenized['input_ids'].copy()
            return tokenized
        
        # Process datasets
        tokenized_train = train_dataset.map(tokenize_function, batched=True, remove_columns=train_dataset.column_names)
        tokenized_val = val_dataset.map(tokenize_function, batched=True, remove_columns=val_dataset.column_names)
        
        logging.info(f"Dataset prepared: {len(tokenized_train)} train, {len(tokenized_val)} val")
        
        # Step 4: Setup training arguments (minimal to avoid accelerate issues)
        logging.info("⚙️ Setting up training arguments...")
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=1,  # Single epoch for testing
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=8,
            optim="adamw_torch",
            save_steps=100,
            logging_steps=10,
            learning_rate=1e-4,
            weight_decay=0.001,
            fp16=False,
            bf16=False,
            max_grad_norm=0.3,
            warmup_ratio=0.1,
            group_by_length=True,
            lr_scheduler_type="constant",  # Avoid cosine issues
            eval_strategy="steps",  # Use eval_strategy (correct parameter name)
            eval_steps=100,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            remove_unused_columns=False,
            dataloader_pin_memory=False,
            # Disable all accelerate features
            ddp_find_unused_parameters=False,
            dataloader_num_workers=0,
            report_to=None,
            run_name=None,
            eval_accumulation_steps=1,
            deepspeed=None,
            local_rank=-1,
        )
        
        # Step 5: Setup trainer
        logging.info("🎯 Setting up trainer...")
        data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
        
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_train,
            eval_dataset=tokenized_val,
            data_collator=data_collator,
        )
        
        # Step 6: Train
        logging.info("🚀 Starting training... This may take a while on CPU.")
        trainer.train()
        
        # Step 7: Save model
        logging.info("💾 Saving fine-tuned model...")
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)
        
        logging.info("🎉 Fine-tuning completed successfully!")
        logging.info(f"✅ Model saved to {output_dir}")
        
        return True
        
    except Exception as e:
        logging.error(f"❌ Fine-tuning failed: {e}")
        logging.error("This might be a dependency compatibility issue.")
        return False

if __name__ == "__main__":
    success = simple_finetune()
    if success:
        print("\n🎉 Fine-tuning completed! You can now test the model.")
        print("💡 To test: python test_finetuned.py")
    else:
        print("\n❌ Fine-tuning failed. Check the error details above.")
