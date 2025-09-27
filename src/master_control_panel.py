import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model, PeftModel
from datasets import load_dataset
import json
import os
import logging
import yaml
import subprocess
import sys
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
DATA_DIR = "processed_data"
FINE_TUNED_DIR = "fine_tuned_model"
CONFIG_FILE = "config.yaml"

class MasterControlPanel:
    def __init__(self):
        self.load_config()
        self.available_models = {
            "microsoft/DialoGPT-small": "Small, fast, good for testing",
            "microsoft/DialoGPT-medium": "Medium size, better quality",
            "microsoft/DialoGPT-large": "Large, highest quality (slower)",
            "gpt2": "Open source GPT-2 base model",
            "distilgpt2": "Distilled GPT-2, faster than GPT-2"
        }
        
    def load_config(self):
        """Load configuration file"""
        try:
            with open(CONFIG_FILE, 'r') as f:
                self.config = yaml.safe_load(f)
        except:
            self.config = {
                "data": {"train_split": 0.8, "val_split": 0.1, "test_split": 0.1},
                "training": {"learning_rate": 1e-4, "epochs": 1, "batch_size": 1}
            }

    def save_config(self):
        """Save configuration file"""
        try:
            with open(CONFIG_FILE, 'w') as f:
                yaml.dump(self.config, f)
            st.success("✅ Configuration saved!")
        except Exception as e:
            st.error(f"❌ Failed to save config: {e}")

    def check_system_status(self):
        """Check system status and dependencies"""
        st.subheader("🔍 System Status")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Check CUDA
            try:
                cuda_available = torch.cuda.is_available()
                if cuda_available:
                    st.success(f"🚀 CUDA: Available")
                    st.info(f"GPU Count: {torch.cuda.device_count()}")
                    if torch.cuda.device_count() > 0:
                        st.info(f"Current GPU: {torch.cuda.get_device_name(0)}")
                else:
                    st.warning("⚠️ CUDA: Not Available (CPU Mode)")
            except:
                st.error("❌ CUDA: Error checking")
        
        with col2:
            # Check data
            if os.path.exists(DATA_DIR):
                try:
                    train_file = os.path.join(DATA_DIR, "train_data.json")
                    with open(train_file, 'r') as f:
                        data = json.load(f)
                    st.success(f"📊 Data: {len(data)} samples")
                except:
                    st.warning("⚠️ Data: Files exist but corrupted")
            else:
                st.error("❌ Data: Not processed")
        
        with col3:
            # Check fine-tuned model
            if os.path.exists(FINE_TUNED_DIR):
                # Check if it's a valid LoRA model
                adapter_config_path = os.path.join(FINE_TUNED_DIR, "adapter_config.json")
                if os.path.exists(adapter_config_path):
                    st.success("🤖 Fine-tuned: Available (Valid LoRA)")
                    model_files = os.listdir(FINE_TUNED_DIR)
                    st.info(f"Files: {len(model_files)}")
                else:
                    st.warning("⚠️ Fine-tuned: Directory exists but invalid")
                    st.info("Missing adapter_config.json")
            else:
                st.warning("⚠️ Fine-tuned: Not found")

    def data_processing_controls(self):
        """Data processing control panel"""
        st.subheader("📊 Data Processing Controls")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Current Data Status:**")
            if os.path.exists(DATA_DIR):
                try:
                    train_file = os.path.join(DATA_DIR, "train_data.json")
                    val_file = os.path.join(DATA_DIR, "val_data.json")
                    test_file = os.path.join(DATA_DIR, "test_data.json")
                    
                    with open(train_file, 'r') as f:
                        train_data = json.load(f)
                    with open(val_file, 'r') as f:
                        val_data = json.load(f)
                    with open(test_file, 'r') as f:
                        test_data = json.load(f)
                    
                    st.success(f"✅ Train: {len(train_data)} samples")
                    st.success(f"✅ Validation: {len(val_data)} samples")
                    st.success(f"✅ Test: {len(test_data)} samples")
                    
                    # Show sample data
                    if st.button("👀 View Sample Data"):
                        st.json(train_data[0] if train_data else {})
                        
                except Exception as e:
                    st.error(f"❌ Error reading data: {e}")
            else:
                st.warning("⚠️ No processed data found")
        
        with col2:
            st.markdown("**Data Processing Actions:**")
            
            if st.button("🔄 Reprocess Data"):
                with st.spinner("Processing data..."):
                    try:
                        # Run data processing
                        from src.data_processor import DataProcessor
                        processor = DataProcessor()
                        processor.create_dataset()
                        st.success("✅ Data reprocessed successfully!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"❌ Data processing failed: {e}")
            
            if st.button("📁 View Raw Data"):
                raw_files = os.listdir("data") if os.path.exists("data") else []
                st.write("**Raw Data Files:**")
                for file in raw_files:
                    st.write(f"- {file}")

    def model_selection_controls(self):
        """Model selection and configuration controls"""
        st.subheader("🤖 Model Selection & Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Model Selection:**")
            
            # Model selection
            selected_model = st.selectbox(
                "Choose Base Model:",
                list(self.available_models.keys()),
                index=0,
                help="Select the base model for fine-tuning"
            )
            
            st.info(f"**Description:** {self.available_models[selected_model]}")
            
            # Model info
            if st.button("ℹ️ Get Model Info"):
                try:
                    tokenizer = AutoTokenizer.from_pretrained(selected_model)
                    model = AutoModelForCausalLM.from_pretrained(selected_model)
                    
                    st.success("✅ Model loaded successfully!")
                    st.info(f"**Vocabulary Size:** {tokenizer.vocab_size}")
                    st.info(f"**Model Parameters:** {sum(p.numel() for p in model.parameters()):,}")
                    
                    # Clean up
                    del model, tokenizer
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None
                    
                except Exception as e:
                    st.error(f"❌ Failed to load model: {e}")
        
        with col2:
            st.markdown("**LoRA Configuration:**")
            
            # LoRA parameters
            lora_r = st.slider("LoRA Rank (r):", 4, 64, 8, help="Higher = more parameters, better quality")
            lora_alpha = st.slider("LoRA Alpha:", 8, 128, 16, help="Scaling factor for LoRA")
            lora_dropout = st.slider("LoRA Dropout:", 0.0, 0.5, 0.05, help="Dropout rate for regularization")
            
            # Save LoRA config
            self.lora_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
            )
            
            st.info(f"**Trainable Parameters:** ~{lora_r * lora_alpha * 2:,} (estimated)")

    def training_controls(self):
        """Training configuration and control panel"""
        st.subheader("🚀 Training Controls")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Training Parameters:**")
            
            # Basic training params
            epochs = st.slider("Training Epochs:", 1, 10, 1, help="Number of complete passes through the dataset")
            batch_size = st.slider("Batch Size:", 1, 8, 1, help="Larger = faster but more memory")
            learning_rate = st.selectbox("Learning Rate:", [1e-5, 5e-5, 1e-4, 5e-4, 1e-3], index=2)
            
            # Advanced params
            warmup_ratio = st.slider("Warmup Ratio:", 0.0, 0.3, 0.1, help="Fraction of training for learning rate warmup")
            weight_decay = st.slider("Weight Decay:", 0.0, 0.01, 0.001, help="L2 regularization")
            max_grad_norm = st.slider("Max Gradient Norm:", 0.1, 1.0, 0.3, help="Gradient clipping")
            
            # Save training config
            self.training_config = {
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "warmup_ratio": warmup_ratio,
                "weight_decay": weight_decay,
                "max_grad_norm": max_grad_norm
            }
        
        with col2:
            st.markdown("**Training Actions:**")
            
            # Training status
            if os.path.exists(FINE_TUNED_DIR):
                adapter_config_path = os.path.join(FINE_TUNED_DIR, "adapter_config.json")
                if os.path.exists(adapter_config_path):
                    st.success("✅ Fine-tuned model exists")
                    
                    if st.button("🔄 Retrain Model"):
                        st.warning("This will overwrite the existing fine-tuned model!")
                        if st.button("⚠️ Confirm Overwrite"):
                            self.start_training()
                else:
                    st.warning("⚠️ Fine-tuned directory exists but is invalid")
                    if st.button("🗑️ Clear Invalid Model"):
                        import shutil
                        shutil.rmtree(FINE_TUNED_DIR)
                        st.success("✅ Invalid model cleared")
                        st.rerun()
            else:
                st.info("No fine-tuned model found")
                
                if st.button("🚀 Start Training"):
                    self.start_training()
            
            # Training progress
            if 'training_status' in st.session_state:
                st.info(f"Training Status: {st.session_state.training_status}")
            
            # View training logs
            if st.button("📋 View Training Logs"):
                self.show_training_logs()
        
        # Alternative manual training option
        st.markdown("---")
        st.subheader("🔧 Alternative: Manual Fine-tuning")
        st.info("💡 If you encounter accelerate compatibility issues, use this manual approach:")
        
        if st.button("⚙️ Run Manual Fine-tuning Script", type="secondary"):
            try:
                import subprocess
                st.info("🚀 Running manual fine-tuning script...")
                
                # Run the manual script
                result = subprocess.run([
                    sys.executable, "src/finetune_manual.py"
                ], capture_output=True, text=True)
                
                if result.returncode == 0:
                    st.success("🎉 Manual fine-tuning completed successfully!")
                    st.info("✅ You can now test the fine-tuned model")
                else:
                    st.error("❌ Manual fine-tuning failed")
                    st.code(result.stderr)
                    
            except Exception as e:
                st.error(f"❌ Failed to run manual script: {e}")

    def qlora_model_selection_controls(self):
        """QLoRA model selection and configuration controls"""
        st.subheader("🤖 QLoRA Model Selection & Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**QLoRA Model Selection:**")
            
            # QLoRA model selection
            qlora_model_key = st.selectbox(
                "Choose QLoRA Model:",
                ["dialo-small", "dialo-medium", "dialo-large", "gpt2", "distilgpt2", "gpt-neo-125m", "gpt-neo-350m"],
                index=0,
                help="Select the model for QLoRA fine-tuning"
            )
            
            # Show model info
            model_info = {
                "dialo-small": {"name": "microsoft/DialoGPT-small", "size": "117M", "description": "Small, fast, good for testing"},
                "dialo-medium": {"name": "microsoft/DialoGPT-medium", "size": "345M", "description": "Medium size, balanced performance"},
                "dialo-large": {"name": "microsoft/DialoGPT-large", "size": "774M", "description": "Large, better quality, slower"},
                "gpt2": {"name": "gpt2", "size": "124M", "description": "Original GPT-2, versatile"},
                "distilgpt2": {"name": "distilgpt2", "size": "82M", "description": "Distilled GPT-2, fastest"},
                "gpt-neo-125m": {"name": "EleutherAI/gpt-neo-125M", "size": "125M", "description": "GPT-Neo small, good performance"},
                "gpt-neo-350m": {"name": "EleutherAI/gpt-neo-350M", "size": "350M", "description": "GPT-Neo medium, better quality"}
            }
            
            selected_info = model_info[qlora_model_key]
            st.info(f"**Model:** {selected_info['name']}")
            st.info(f"**Size:** {selected_info['size']}")
            st.info(f"**Description:** {selected_info['description']}")
            
            # QLoRA model info
            if st.button("ℹ️ Get QLoRA Model Info"):
                try:
                    tokenizer = AutoTokenizer.from_pretrained(selected_info['name'])
                    model = AutoModelForCausalLM.from_pretrained(selected_info['name'])
                    
                    st.success("✅ QLoRA model loaded successfully!")
                    st.info(f"**Vocabulary Size:** {tokenizer.vocab_size}")
                    st.info(f"**Model Parameters:** {sum(p.numel() for p in model.parameters()):,}")
                    
                    # Clean up
                    del model, tokenizer
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None
                    
                except Exception as e:
                    st.error(f"❌ Failed to load QLoRA model: {e}")
        
        with col2:
            st.markdown("**QLoRA Configuration:**")
            
            # QLoRA parameters
            qlora_r = st.slider("QLoRA Rank (r):", 4, 64, 8, help="Higher = more parameters, better quality")
            qlora_alpha = st.slider("QLoRA Alpha:", 8, 128, 16, help="Scaling factor for QLoRA")
            qlora_dropout = st.slider("QLoRA Dropout:", 0.0, 0.5, 0.05, help="Dropout rate for regularization")
            
            # Save QLoRA config
            self.qlora_config = LoraConfig(
                r=qlora_r,
                lora_alpha=qlora_alpha,
                lora_dropout=qlora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
            )
            
            st.info(f"**Trainable Parameters:** ~{qlora_r * qlora_alpha * 2:,} (estimated)")

    def qlora_training_controls(self):
        """QLoRA training configuration and control panel"""
        st.subheader("🚀 QLoRA Training Controls")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**QLoRA Training Parameters:**")
            
            # Basic QLoRA training params
            qlora_epochs = st.slider("QLoRA Training Epochs:", 1, 10, 1, help="Number of complete passes through the dataset")
            qlora_batch_size = st.slider("QLoRA Batch Size:", 1, 8, 1, help="Larger = faster but more memory")
            qlora_learning_rate = st.selectbox("QLoRA Learning Rate:", [1e-5, 5e-5, 1e-4, 5e-4, 1e-3], index=2)
            
            # Advanced QLoRA params
            qlora_warmup_ratio = st.slider("QLoRA Warmup Ratio:", 0.0, 0.3, 0.1, help="Fraction of training for learning rate warmup")
            qlora_weight_decay = st.slider("QLoRA Weight Decay:", 0.0, 0.01, 0.001, help="L2 regularization")
            qlora_max_grad_norm = st.slider("QLoRA Max Gradient Norm:", 0.1, 1.0, 0.3, help="Gradient clipping")
            
            # Save QLoRA training config
            self.qlora_training_config = {
                "epochs": qlora_epochs,
                "batch_size": qlora_batch_size,
                "learning_rate": qlora_learning_rate,
                "warmup_ratio": qlora_warmup_ratio,
                "weight_decay": qlora_weight_decay,
                "max_grad_norm": qlora_max_grad_norm
            }
        
        with col2:
            st.markdown("**QLoRA Training Actions:**")
            
            # QLoRA training status
            qlora_output_dir = "fine_tuned_qlora_dialo-small"  # Default directory
            if os.path.exists(qlora_output_dir):
                adapter_config_path = os.path.join(qlora_output_dir, "adapter_config.json")
                if os.path.exists(adapter_config_path):
                    st.success("✅ QLoRA fine-tuned model exists")
                    
                    if st.button("🔄 Retrain QLoRA Model"):
                        st.warning("This will overwrite the existing QLoRA fine-tuned model!")
                        if st.button("⚠️ Confirm Overwrite"):
                            self.start_qlora_training()
                else:
                    st.warning("⚠️ QLoRA fine-tuned directory exists but is invalid")
                    if st.button("🗑️ Clear Invalid QLoRA Model"):
                        import shutil
                        shutil.rmtree(qlora_output_dir)
                        st.success("✅ Invalid QLoRA model cleared")
                        st.rerun()
            else:
                st.info("No QLoRA fine-tuned model found")
                
                if st.button("🚀 Start QLoRA Training"):
                    self.start_qlora_training()
            
            # QLoRA training progress
            if 'qlora_training_status' in st.session_state:
                st.info(f"QLoRA Training Status: {st.session_state.qlora_training_status}")
            
            # View QLoRA training logs
            if st.button("📋 View QLoRA Training Logs"):
                self.show_qlora_training_logs()
        
        # Alternative QLoRA manual training option
        st.markdown("---")
        st.subheader("🔧 Alternative: Manual QLoRA Fine-tuning")
        st.info("💡 If you encounter accelerate compatibility issues, use this manual QLoRA approach:")
        
        # QLoRA model selection for manual training
        qlora_model_key = st.selectbox(
            "Choose QLoRA Model:",
            ["dialo-small", "dialo-medium", "dialo-large", "gpt2", "distilgpt2", "gpt-neo-125m", "gpt-neo-350m"],
            index=0,
            help="Select the model for manual QLoRA fine-tuning"
        )
        
        # QLoRA parameters for manual training
        col1, col2, col3 = st.columns(3)
        with col1:
            manual_qlora_r = st.slider("Manual QLoRA Rank:", 4, 64, 8)
        with col2:
            manual_qlora_alpha = st.slider("Manual QLoRA Alpha:", 8, 128, 16)
        with col3:
            manual_qlora_epochs = st.slider("Manual QLoRA Epochs:", 1, 5, 1)
        
        if st.button("⚙️ Run Manual QLoRA Fine-tuning Script", type="secondary"):
            try:
                import subprocess
                st.info(f"🚀 Running manual QLoRA fine-tuning for {qlora_model_key}...")
                
                # Run the QLoRA script
                result = subprocess.run([
                    sys.executable, "src/finetune_qlora.py",
                    "--model", qlora_model_key,
                    "--epochs", str(manual_qlora_epochs),
                    "--lora-r", str(manual_qlora_r),
                    "--lora-alpha", str(manual_qlora_alpha),
                    "--lora-dropout", "0.05"
                ], capture_output=True, text=True)
                
                if result.returncode == 0:
                    st.success("🎉 Manual QLoRA fine-tuning completed successfully!")
                    st.info(f"✅ QLoRA model saved to fine_tuned_qlora_{qlora_model_key}")
                    st.info("✅ You can now test the QLoRA fine-tuned model")
                else:
                    st.error("❌ Manual QLoRA fine-tuning failed")
                    st.code(result.stderr)
                    
            except Exception as e:
                st.error(f"❌ Failed to run QLoRA script: {e}")

    def start_training(self):
        """Start the fine-tuning process"""
        try:
            st.info("🚀 Starting fine-tuning process...")
            
            # Create training arguments with minimal, compatible settings to avoid accelerate issues
            training_args = TrainingArguments(
                output_dir=FINE_TUNED_DIR,
                num_train_epochs=self.training_config["epochs"],
                per_device_train_batch_size=self.training_config["batch_size"],
                per_device_eval_batch_size=self.training_config["batch_size"],
                gradient_accumulation_steps=4,
                optim="adamw_torch",
                save_steps=100,
                logging_steps=10,
                learning_rate=self.training_config["learning_rate"],
                weight_decay=self.training_config["weight_decay"],
                fp16=False,
                bf16=False,
                max_grad_norm=self.training_config["max_grad_norm"],
                warmup_ratio=self.training_config["warmup_ratio"],
                group_by_length=True,
                lr_scheduler_type="constant",  # Use constant to avoid issues
                eval_strategy="steps",  # Use eval_strategy (correct parameter name)
                eval_steps=100,
                load_best_model_at_end=True,
                metric_for_best_model="eval_loss",
                greater_is_better=False,
                remove_unused_columns=False,
                dataloader_pin_memory=False,  # Important for CPU
                # Remove ALL problematic accelerate settings
                ddp_find_unused_parameters=False,
                dataloader_num_workers=0,
                # Add these to avoid accelerate issues
                report_to=None,  # Disable reporting
                run_name=None,   # Disable run naming
                # Minimal evaluation settings
                eval_accumulation_steps=1,
                # Disable problematic features
                deepspeed=None,
                local_rank=-1,
                place_model_on_device=False,
            )
            
            # Start training in background
            st.session_state.training_status = "Starting..."
            
            # Run training
            self.run_training(training_args)
            
        except Exception as e:
            st.error(f"❌ Training failed to start: {e}")

    def run_training(self, training_args):
        """Run the actual training"""
        try:
            # Load model and tokenizer
            model_name = list(self.available_models.keys())[0]  # Use selected model
            
            with st.spinner("Loading base model..."):
                model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype=torch.float32,
                    device_map="cpu"
                )
                
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                tokenizer.pad_token = tokenizer.eos_token
                tokenizer.padding_side = "right"
                
                # Apply LoRA
                model = get_peft_model(model, self.lora_config)
                st.success("✅ Model loaded and LoRA applied")
            
            with st.spinner("Loading dataset..."):
                # Load dataset
                train_dataset = load_dataset('json', data_files=os.path.join(DATA_DIR, "train_data.json"), split='train')
                val_dataset = load_dataset('json', data_files=os.path.join(DATA_DIR, "val_data.json"), split='train')
                
                # Tokenize function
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
                st.success(f"✅ Dataset loaded: {len(tokenized_train)} train, {len(tokenized_val)} val")
            
            with st.spinner("Setting up trainer..."):
                # Data collator
                data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
                
                # Trainer
                trainer = Trainer(
                    model=model,
                    args=training_args,
                    train_dataset=tokenized_train,
                    eval_dataset=tokenized_val,
                    data_collator=data_collator,
                )
                st.success("✅ Trainer configured")
            
            # Train
            st.session_state.training_status = "Training in progress..."
            st.info("🚀 Training started! This may take a while on CPU...")
            
            trainer.train()
            
            # Save model
            st.info("💾 Saving fine-tuned model...")
            trainer.save_model(FINE_TUNED_DIR)
            tokenizer.save_pretrained(FINE_TUNED_DIR)
            
            st.session_state.training_status = "Completed!"
            st.success("🎉 Fine-tuning completed successfully!")
            st.info(f"✅ Model saved to {FINE_TUNED_DIR}")
            
        except Exception as e:
            st.error(f"❌ Training failed: {e}")
            st.session_state.training_status = "Failed"
            
            # Provide helpful error information
            if "parallelism_config" in str(e):
                st.error("🚨 Accelerate compatibility issue detected!")
                st.info("💡 This is a known issue with newer versions of the accelerate library.")
                st.info("💡 Try updating your dependencies or use the working fine-tuning script.")
            elif "CUDA" in str(e):
                st.error("🚨 GPU/CUDA issue detected!")
                st.info("💡 The training is configured for CPU. GPU issues shouldn't occur.")
            else:
                st.error("🚨 Unknown training error!")
                st.info("💡 Check the error details above and try again.")

    def start_qlora_training(self):
        """Start the QLoRA fine-tuning process"""
        try:
            st.info("🚀 Starting QLoRA fine-tuning process...")
            
            # Create training arguments with minimal, compatible settings to avoid accelerate issues
            qlora_training_args = TrainingArguments(
                output_dir=FINE_TUNED_DIR,
                num_train_epochs=self.qlora_training_config["epochs"],
                per_device_train_batch_size=self.qlora_training_config["batch_size"],
                per_device_eval_batch_size=self.qlora_training_config["batch_size"],
                gradient_accumulation_steps=4,
                optim="adamw_torch",
                save_steps=100,
                logging_steps=10,
                learning_rate=self.qlora_training_config["learning_rate"],
                weight_decay=self.qlora_training_config["weight_decay"],
                fp16=False,
                bf16=False,
                max_grad_norm=self.qlora_training_config["max_grad_norm"],
                warmup_ratio=self.qlora_training_config["warmup_ratio"],
                group_by_length=True,
                lr_scheduler_type="constant",  # Use constant to avoid issues
                eval_strategy="steps",  # Use eval_strategy (correct parameter name)
                eval_steps=100,
                load_best_model_at_end=True,
                metric_for_best_model="eval_loss",
                greater_is_better=False,
                remove_unused_columns=False,
                dataloader_pin_memory=False,  # Important for CPU
                # Remove ALL problematic accelerate settings
                ddp_find_unused_parameters=False,
                dataloader_num_workers=0,
                # Add these to avoid accelerate issues
                report_to=None,  # Disable reporting
                run_name=None,   # Disable run naming
                # Minimal evaluation settings
                eval_accumulation_steps=1,
                # Disable problematic features
                deepspeed=None,
                local_rank=-1,
            )
            
            # Start training in background
            st.session_state.qlora_training_status = "Starting..."
            
            # Run training
            self.run_qlora_training(qlora_training_args)
            
        except Exception as e:
            st.error(f"❌ QLoRA training failed to start: {e}")

    def run_qlora_training(self, qlora_training_args):
        """Run the actual QLoRA training"""
        try:
            # Load model and tokenizer
            qlora_model_name = "microsoft/DialoGPT-small" # QLoRA uses a specific base model
            
            with st.spinner("Loading QLoRA base model..."):
                model = AutoModelForCausalLM.from_pretrained(
                    qlora_model_name,
                    torch_dtype=torch.float32,
                    device_map="cpu"
                )
                
                tokenizer = AutoTokenizer.from_pretrained(qlora_model_name)
                tokenizer.pad_token = tokenizer.eos_token
                tokenizer.padding_side = "right"
                
                # Apply QLoRA
                model = get_peft_model(model, self.qlora_config)
                st.success("✅ QLoRA model loaded and applied")
            
            with st.spinner("Loading dataset..."):
                # Load dataset
                train_dataset = load_dataset('json', data_files=os.path.join(DATA_DIR, "train_data.json"), split='train')
                val_dataset = load_dataset('json', data_files=os.path.join(DATA_DIR, "val_data.json"), split='train')
                
                # Tokenize function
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
                st.success(f"✅ Dataset loaded: {len(tokenized_train)} train, {len(tokenized_val)} val")
            
            with st.spinner("Setting up trainer..."):
                # Data collator
                data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
                
                # Trainer
                trainer = Trainer(
                    model=model,
                    args=qlora_training_args,
                    train_dataset=tokenized_train,
                    eval_dataset=tokenized_val,
                    data_collator=data_collator,
                )
                st.success("✅ QLoRA Trainer configured")
            
            # Train
            st.session_state.qlora_training_status = "Training in progress..."
            st.info("🚀 QLoRA Training started! This may take a while on CPU...")
            
            trainer.train()
            
            # Save model
            st.info("💾 Saving QLoRA fine-tuned model...")
            trainer.save_model(FINE_TUNED_DIR)
            tokenizer.save_pretrained(FINE_TUNED_DIR)
            
            st.session_state.qlora_training_status = "Completed!"
            st.success("🎉 QLoRA fine-tuning completed successfully!")
            st.info(f"✅ QLoRA model saved to {FINE_TUNED_DIR}")
            
        except Exception as e:
            st.error(f"❌ QLoRA training failed: {e}")
            st.session_state.qlora_training_status = "Failed"
            
            # Provide helpful error information
            if "parallelism_config" in str(e):
                st.error("🚨 Accelerate compatibility issue detected!")
                st.info("💡 This is a known issue with newer versions of the accelerate library.")
                st.info("💡 Try updating your dependencies or use the working fine-tuning script.")
            elif "CUDA" in str(e):
                st.error("🚨 GPU/CUDA issue detected!")
                st.info("💡 The training is configured for CPU. GPU issues shouldn't occur.")
            else:
                st.error("🚨 Unknown QLoRA training error!")
                st.info("💡 Check the error details above and try again.")

    def inference_testing_controls(self):
        """Inference and testing control panel"""
        st.subheader("🧪 Inference & Testing Controls")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Model Loading:**")
            
            # Model selection for inference
            inference_model = st.selectbox(
                "Select Model for Inference:",
                ["Base Model", "Fine-tuned Model", "Both (Compare)"],
                index=0
            )
            
            # Load models
            if st.button("📥 Load Selected Model(s)"):
                self.load_models_for_inference(inference_model)
        
        with col2:
            st.markdown("**Testing Interface:**")
            
            # Test input
            test_question = st.text_input(
                "Enter test question:",
                value="What is machine learning?",
                help="Ask a question to test the model(s)"
            )
            
            if st.button("🚀 Generate Response"):
                if 'base_model' in st.session_state or 'finetuned_model' in st.session_state:
                    self.generate_test_response(test_question, inference_model)
                else:
                    st.warning("⚠️ Please load models first!")

    def load_models_for_inference(self, model_type):
        """Load models for inference"""
        try:
            if model_type in ["Base Model", "Both (Compare)"]:
                with st.spinner("Loading base model..."):
                    base_model_name = list(self.available_models.keys())[0]
                    st.session_state.base_model = AutoModelForCausalLM.from_pretrained(
                        base_model_name,
                        torch_dtype=torch.float32,
                        device_map="cpu"
                    )
                    st.session_state.base_tokenizer = AutoTokenizer.from_pretrained(base_model_name)
                    st.session_state.base_tokenizer.pad_token = st.session_state.base_tokenizer.eos_token
                    st.success("✅ Base model loaded")
            
            if model_type in ["Fine-tuned Model", "Both (Compare)"]:
                if os.path.exists(FINE_TUNED_DIR):
                    # Check if it's a proper LoRA model
                    adapter_config_path = os.path.join(FINE_TUNED_DIR, "adapter_config.json")
                    if not os.path.exists(adapter_config_path):
                        st.error("❌ Fine-tuned model directory exists but is not a valid LoRA model")
                        st.info("💡 This usually means training hasn't completed or failed")
                        st.info("💡 Try running the training first, or check the training logs")
                        return
                    
                    with st.spinner("Loading fine-tuned model..."):
                        try:
                            # Load base model first
                            base_model_name = list(self.available_models.keys())[0]
                            base_model = AutoModelForCausalLM.from_pretrained(
                                base_model_name,
                                torch_dtype=torch.float32,
                                device_map="cpu"
                            )
                            
                            # Load fine-tuned adapter
                            st.session_state.finetuned_model = PeftModel.from_pretrained(base_model, FINE_TUNED_DIR)
                            st.session_state.finetuned_model = st.session_state.finetuned_model.merge_and_unload()
                            
                            # Load tokenizer
                            st.session_state.finetuned_tokenizer = AutoTokenizer.from_pretrained(FINE_TUNED_DIR)
                            st.session_state.finetuned_tokenizer.pad_token = st.session_state.finetuned_tokenizer.eos_token
                            
                            st.success("✅ Fine-tuned model loaded successfully!")
                            
                        except Exception as e:
                            st.error(f"❌ Failed to load fine-tuned model: {e}")
                            st.info("💡 This might indicate the model files are corrupted")
                            st.info("💡 Try retraining the model")
                            return
                else:
                    st.error("❌ No fine-tuned model found")
                    st.info("💡 You need to train a model first before testing it")
                    st.info("💡 Go to the 'Model & Training' tab to start training")
                    return
                    
        except Exception as e:
            st.error(f"❌ Failed to load models: {e}")
            st.info("💡 Check the error details above and try again")

    def generate_test_response(self, question, model_type):
        """Generate test response"""
        try:
            prompt = f"Instruction: {question}\nResponse:"
            
            if model_type == "Base Model" and 'base_model' in st.session_state:
                self.generate_single_response(
                    st.session_state.base_model, 
                    st.session_state.base_tokenizer, 
                    prompt, 
                    "Base Model"
                )
                
            elif model_type == "Fine-tuned Model" and 'finetuned_model' in st.session_state:
                self.generate_single_response(
                    st.session_state.finetuned_model, 
                    st.session_state.finetuned_tokenizer, 
                    prompt, 
                    "Fine-tuned Model"
                )
                
            elif model_type == "Both (Compare)":
                col1, col2 = st.columns(2)
                
                with col1:
                    if 'base_model' in st.session_state:
                        self.generate_single_response(
                            st.session_state.base_model, 
                            st.session_state.base_tokenizer, 
                            prompt, 
                            "Base Model"
                        )
                
                with col2:
                    if 'finetuned_model' in st.session_state:
                        self.generate_single_response(
                            st.session_state.finetuned_model, 
                            st.session_state.finetuned_tokenizer, 
                            prompt, 
                            "Fine-tuned Model"
                        )
                        
        except Exception as e:
            st.error(f"❌ Response generation failed: {e}")

    def generate_single_response(self, model, tokenizer, prompt, model_name):
        """Generate response from a single model"""
        try:
            with st.spinner(f"Generating {model_name} response..."):
                inputs = tokenizer(prompt, return_tensors="pt", max_length=128, truncation=True)
                
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=100,
                        num_return_sequences=1,
                        do_sample=True,
                        top_k=50,
                        top_p=0.95,
                        temperature=0.7,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                
                response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
                
                st.subheader(f"🤖 {model_name} Response")
                st.write(f"**Question:** {prompt.replace('Instruction: ', '').replace('\nResponse:', '')}")
                st.write(f"**Response:** {response.strip()}")
                
        except Exception as e:
            st.error(f"❌ {model_name} generation failed: {e}")

    def show_training_logs(self):
        """Show training logs if available"""
        st.subheader("📋 Training Logs")
        
        if os.path.exists(FINE_TUNED_DIR):
            log_files = [f for f in os.listdir(FINE_TUNED_DIR) if f.endswith('.log')]
            if log_files:
                for log_file in log_files:
                    with open(os.path.join(FINE_TUNED_DIR, log_file), 'r') as f:
                        st.text_area(f"Log: {log_file}", f.read(), height=200)
            else:
                st.info("No log files found")
        else:
            st.warning("No fine-tuned model directory found")

    def show_qlora_training_logs(self):
        """Show QLoRA training logs if available"""
        st.subheader("📋 QLoRA Training Logs")
        
        # Check for QLoRA model directories
        qlora_dirs = [d for d in os.listdir(".") if d.startswith("fine_tuned_qlora_")]
        
        if qlora_dirs:
            selected_dir = st.selectbox("Select QLoRA Model:", qlora_dirs)
            
            if os.path.exists(selected_dir):
                # Check for model info
                model_info_path = os.path.join(selected_dir, "model_info.json")
                if os.path.exists(model_info_path):
                    with open(model_info_path, 'r') as f:
                        model_info = json.load(f)
                    
                    st.json(model_info)
                
                # Check for log files
                log_files = [f for f in os.listdir(selected_dir) if f.endswith('.log')]
                if log_files:
                    for log_file in log_files:
                        with open(os.path.join(selected_dir, log_file), 'r') as f:
                            st.text_area(f"Log: {log_file}", f.read(), height=200)
                else:
                    st.info("No log files found")
        else:
            st.warning("No QLoRA fine-tuned model directories found")

    def advanced_controls(self):
        """Advanced configuration and controls"""
        st.subheader("⚙️ Advanced Controls")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Configuration Management:**")
            
            # Save current config
            if st.button("💾 Save Current Configuration"):
                self.save_config()
            
            # Export model
            if os.path.exists(FINE_TUNED_DIR):
                if st.button("📤 Export Fine-tuned Model"):
                    st.info("Model export functionality would go here")
            
            # Clear models from memory
            if st.button("🗑️ Clear Models from Memory"):
                if 'base_model' in st.session_state:
                    del st.session_state.base_model
                if 'finetuned_model' in st.session_state:
                    del st.session_state.finetuned_model
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                st.success("✅ Models cleared from memory")
        
        with col2:
            st.markdown("**System Controls:**")
            
            # Check memory usage
            if st.button("💾 Check Memory Usage"):
                try:
                    if torch.cuda.is_available():
                        st.info(f"GPU Memory: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
                        st.info(f"GPU Memory Cached: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
                    else:
                        st.info("Running on CPU - no GPU memory to check")
                except:
                    st.warning("Could not check memory usage")
            
            # System info
            if st.button("ℹ️ System Information"):
                st.info(f"**PyTorch Version:** {torch.__version__}")
                st.info(f"**CUDA Available:** {torch.cuda.is_available()}")
                st.info(f"**Device:** {'CUDA' if torch.cuda.is_available() else 'CPU'}")

def main():
    st.set_page_config(
        page_title="Master Control Panel - Educational AI Pipeline",
        page_icon="🎛️",
        layout="wide"
    )
    
    st.title("🎛️ Master Control Panel - Educational AI Pipeline")
    st.markdown("""
    **Complete control over your fine-tuning pipeline:**
    - 📊 Data processing and management
    - 🤖 Model selection and configuration  
    - 🚀 Training controls and monitoring
    - 🧪 Inference testing and comparison
    - ⚙️ Advanced settings and system controls
    """)
    
    # Initialize control panel
    control_panel = MasterControlPanel()
    
    # Create tabs for different control sections
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "🔍 System Status", 
        "📊 Data Controls", 
        "🤖 LoRA Fine-tuning", 
        "🔧 QLoRA Fine-tuning",
        "🧪 Inference Testing", 
        "⚙️ Advanced"
    ])
    
    with tab1:
        control_panel.check_system_status()
    
    with tab2:
        control_panel.data_processing_controls()
    
    with tab3:
        control_panel.model_selection_controls()
        control_panel.training_controls()
    
    with tab4:
        control_panel.qlora_model_selection_controls()
        control_panel.qlora_training_controls()
    
    with tab5:
        control_panel.inference_testing_controls()
    
    with tab6:
        control_panel.advanced_controls()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    **🎯 Quick Actions:**
    - **Start Training:** Go to Model & Training tab
    - **Test Models:** Go to Inference Testing tab  
    - **View Data:** Go to Data Controls tab
    - **System Info:** Go to System Status tab
    """)

if __name__ == "__main__":
    main()
