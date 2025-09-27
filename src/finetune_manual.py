#!/usr/bin/env python3
"""
Manual Fine-tuning Script - Completely Bypasses Accelerate Issues
Uses manual training loop instead of Trainer class
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler
from peft import LoraConfig, get_peft_model
from datasets import load_dataset
import os
import logging
from torch.utils.data import DataLoader
from torch.optim import AdamW
import json

logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(message)s')

def manual_finetune():
    """Manual fine-tuning that completely avoids accelerate issues"""
    
    # Configuration
    model_name = "microsoft/DialoGPT-small"
    output_dir = "fine_tuned_model"
    data_dir = "processed_data"
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    logging.info("🚀 Starting Manual Fine-tuning (No Accelerate)")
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
        
        # Step 4: Setup manual training
        logging.info("⚙️ Setting up manual training...")
        
        # Convert to PyTorch datasets
        train_dataset = tokenized_train.with_format("torch")
        val_dataset = tokenized_val.with_format("torch")
        
        # Create data loaders
        train_dataloader = DataLoader(train_dataset, batch_size=1, shuffle=True)
        val_dataloader = DataLoader(val_dataset, batch_size=1)
        
        # Setup optimizer and scheduler
        optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=0.001)
        num_training_steps = len(train_dataloader) * 1  # 1 epoch
        lr_scheduler = get_scheduler(
            name="constant",
            optimizer=optimizer,
            num_training_steps=num_training_steps,
        )
        
        # Training loop
        logging.info("🚀 Starting manual training... This may take a while on CPU.")
        
        model.train()
        total_loss = 0
        
        for epoch in range(1):  # Single epoch
            logging.info(f"Epoch {epoch + 1}/1")
            
            for step, batch in enumerate(train_dataloader):
                # Move batch to CPU (already there, but explicit)
                input_ids = batch["input_ids"].to("cpu")
                labels = batch["labels"].to("cpu")
                
                # Forward pass
                outputs = model(input_ids=input_ids, labels=labels)
                loss = outputs.loss
                
                # Backward pass
                loss.backward()
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                
                total_loss += loss.item()
                
                # Log progress
                if step % 10 == 0:
                    logging.info(f"Step {step}/{len(train_dataloader)}, Loss: {loss.item():.4f}")
                
                # Save checkpoint every 100 steps
                if step % 100 == 0 and step > 0:
                    logging.info(f"💾 Saving checkpoint at step {step}")
                    model.save_pretrained(os.path.join(output_dir, f"checkpoint-{step}"))
        
        # Final save
        logging.info("💾 Saving final model...")
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        
        avg_loss = total_loss / len(train_dataloader)
        logging.info(f"🎉 Manual fine-tuning completed successfully!")
        logging.info(f"✅ Average loss: {avg_loss:.4f}")
        logging.info(f"✅ Model saved to {output_dir}")
        
        return True
        
    except Exception as e:
        logging.error(f"❌ Manual fine-tuning failed: {e}")
        logging.error("This might be a dependency compatibility issue.")
        return False

if __name__ == "__main__":
    success = manual_finetune()
    if success:
        print("\n🎉 Manual fine-tuning completed! You can now test the model.")
        print("💡 To test: python test_finetuned.py")
    else:
        print("\n❌ Manual fine-tuning failed. Check the error details above.")
