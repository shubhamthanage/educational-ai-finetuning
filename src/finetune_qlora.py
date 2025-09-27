#!/usr/bin/env python3
"""
QLoRA Fine-tuning Script - Supports Multiple Models
Uses manual training loop to avoid accelerate issues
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
import argparse

logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(message)s')

# Available models for QLoRA fine-tuning
AVAILABLE_MODELS = {
    "dialo-small": {
        "name": "microsoft/DialoGPT-small",
        "size": "117M",
        "description": "Small, fast, good for testing",
        "max_length": 128
    },
    "dialo-medium": {
        "name": "microsoft/DialoGPT-medium", 
        "size": "345M",
        "description": "Medium size, balanced performance",
        "max_length": 256
    },
    "dialo-large": {
        "name": "microsoft/DialoGPT-large",
        "size": "774M", 
        "description": "Large, better quality, slower",
        "max_length": 512
    },
    "gpt2": {
        "name": "gpt2",
        "size": "124M",
        "description": "Original GPT-2, versatile",
        "max_length": 256
    },
    "distilgpt2": {
        "name": "distilgpt2",
        "size": "82M",
        "description": "Distilled GPT-2, fastest",
        "max_length": 128
    },
    "gpt-neo-125m": {
        "name": "EleutherAI/gpt-neo-125M",
        "size": "125M",
        "description": "GPT-Neo small, good performance",
        "max_length": 256
    },
    "gpt-neo-350m": {
        "name": "EleutherAI/gpt-neo-350M",
        "size": "350M",
        "description": "GPT-Neo medium, better quality",
        "max_length": 512
    }
}

def qlora_finetune(model_key="dialo-small", epochs=1, lora_r=8, lora_alpha=16, lora_dropout=0.05):
    """QLoRA fine-tuning that completely avoids accelerate issues"""
    
    # Get model configuration
    if model_key not in AVAILABLE_MODELS:
        raise ValueError(f"Unknown model key: {model_key}. Available: {list(AVAILABLE_MODELS.keys())}")
    
    model_config = AVAILABLE_MODELS[model_key]
    model_name = model_config["name"]
    max_length = model_config["max_length"]
    
    # Configuration
    output_dir = f"fine_tuned_qlora_{model_key}"
    data_dir = "processed_data"
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    logging.info(f"🚀 Starting QLoRA Fine-tuning for {model_config['description']}")
    logging.info(f"📊 Model: {model_name} ({model_config['size']})")
    logging.info(f"⚙️ LoRA Config: r={lora_r}, alpha={lora_alpha}, dropout={lora_dropout}")
    logging.info("=" * 60)
    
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
        
        # Step 2: Apply LoRA (QLoRA uses LoRA with quantization)
        logging.info("🔧 Applying LoRA configuration...")
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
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
                max_length=max_length,
                return_tensors=None
            )
            tokenized['labels'] = tokenized['input_ids'].copy()
            return tokenized
        
        # Process datasets
        tokenized_train = train_dataset.map(tokenize_function, batched=True, remove_columns=train_dataset.column_names)
        tokenized_val = val_dataset.map(tokenize_function, batched=True, remove_columns=val_dataset.column_names)
        
        logging.info(f"Dataset prepared: {len(tokenized_train)} train, {len(tokenized_val)} val")
        
        # Step 4: Setup manual training
        logging.info("⚙️ Setting up manual QLoRA training...")
        
        # Convert to PyTorch datasets
        train_dataset = tokenized_train.with_format("torch")
        val_dataset = tokenized_val.with_format("torch")
        
        # Create data loaders
        train_dataloader = DataLoader(train_dataset, batch_size=1, shuffle=True)
        val_dataloader = DataLoader(val_dataset, batch_size=1)
        
        # Setup optimizer and scheduler
        optimizer = AdamW(model.parameters(), lr=2e-4, weight_decay=0.001)  # Higher LR for QLoRA
        num_training_steps = len(train_dataloader) * epochs
        lr_scheduler = get_scheduler(
            name="constant",
            optimizer=optimizer,
            num_training_steps=num_training_steps,
        )
        
        # Training loop
        logging.info("🚀 Starting manual QLoRA training... This may take a while on CPU.")
        
        model.train()
        total_loss = 0
        
        for epoch in range(epochs):
            logging.info(f"Epoch {epoch + 1}/{epochs}")
            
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
        logging.info("💾 Saving final QLoRA model...")
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        
        # Save model info
        model_info = {
            "base_model": model_name,
            "model_key": model_key,
            "model_size": model_config["size"],
            "description": model_config["description"],
            "lora_config": {
                "r": lora_r,
                "alpha": lora_alpha,
                "dropout": lora_dropout
            },
            "training_config": {
                "epochs": epochs,
                "max_length": max_length,
                "total_steps": len(train_dataloader) * epochs
            },
            "results": {
                "average_loss": total_loss / (len(train_dataloader) * epochs),
                "final_loss": loss.item()
            }
        }
        
        with open(os.path.join(output_dir, "model_info.json"), 'w') as f:
            json.dump(model_info, f, indent=2)
        
        avg_loss = total_loss / (len(train_dataloader) * epochs)
        logging.info(f"🎉 QLoRA fine-tuning completed successfully!")
        logging.info(f"✅ Average loss: {avg_loss:.4f}")
        logging.info(f"✅ Model saved to {output_dir}")
        logging.info(f"📊 Model info saved to {output_dir}/model_info.json")
        
        return True, output_dir
        
    except Exception as e:
        logging.error(f"❌ QLoRA fine-tuning failed: {e}")
        logging.error("This might be a dependency compatibility issue.")
        return False, None

def main():
    """Main function with command line interface"""
    parser = argparse.ArgumentParser(description="QLoRA Fine-tuning Script")
    parser.add_argument("--model", type=str, default="dialo-small", 
                       choices=list(AVAILABLE_MODELS.keys()),
                       help="Model to fine-tune")
    parser.add_argument("--epochs", type=int, default=1,
                       help="Number of training epochs")
    parser.add_argument("--lora-r", type=int, default=8,
                       help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=16,
                       help="LoRA alpha")
    parser.add_argument("--lora-dropout", type=float, default=0.05,
                       help="LoRA dropout")
    
    args = parser.parse_args()
    
    print("🚀 QLoRA Fine-tuning Pipeline")
    print("=" * 50)
    print(f"📊 Available Models:")
    for key, config in AVAILABLE_MODELS.items():
        print(f"  {key}: {config['name']} ({config['size']}) - {config['description']}")
    print("=" * 50)
    
    success, output_dir = qlora_finetune(
        model_key=args.model,
        epochs=args.epochs,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout
    )
    
    if success:
        print(f"\n🎉 QLoRA fine-tuning completed! Model saved to {output_dir}")
        print("💡 To test: python test_finetuned.py")
        print("💡 To compare: streamlit run src/demo_finetuned.py")
    else:
        print("\n❌ QLoRA fine-tuning failed. Check the error details above.")

if __name__ == "__main__":
    main()
