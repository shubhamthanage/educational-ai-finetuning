#!/usr/bin/env python3
"""
Main execution script for the Educational AI Fine-tuning Demo
Provides a complete end-to-end pipeline demonstration
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def check_requirements():
    """Check if all requirements are installed"""
    try:
        import streamlit
        import torch
        import transformers
        import webvtt
        logger.info("✅ All required packages are available")
        return True
    except ImportError as e:
        logger.error(f"❌ Missing required package: {e}")
        logger.error("Please run: pip install -r requirements.txt")
        return False

def setup_directories():
    """Create necessary directories"""
    directories = ['data', 'results', 'models', 'logs']
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        logger.info(f"📁 Created/verified directory: {directory}")

def run_data_processing():
    """Run data processing pipeline"""
    logger.info("🔄 Starting data processing...")
    
    try:
        from src.data_processor import DataProcessor
        
        processor = DataProcessor()
        samples = processor.process_all_files()
        
        if not samples:
            logger.warning("⚠️ No samples processed. Please ensure VTT and chat files are in the 'data' directory")
            return False
        
        # Create splits
        train_samples, val_samples, test_samples = processor.create_training_splits(samples)
        
        # Save processed data
        processor.save_processed_data(train_samples, "train_data.json")
        processor.save_processed_data(val_samples, "val_data.json")
        processor.save_processed_data(test_samples, "test_data.json")
        
        logger.info(f"✅ Data processing completed!")
        logger.info(f"📊 Train: {len(train_samples)}, Val: {len(val_samples)}, Test: {len(test_samples)}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Data processing failed: {e}")
        return False

def run_training(quick_demo=False):
    """Run model training"""
    logger.info("🚀 Starting model training...")
    
    if not os.path.exists("train_data.json"):
        logger.error("❌ Training data not found. Please run data processing first.")
        return False
    
    try:
        # Update config for quick demo if requested
        if quick_demo:
            import yaml
            with open("config.yaml", 'r') as f:
                config = yaml.safe_load(f)
            
            # Reduce training for demo
            config['training']['num_train_epochs'] = 1
            config['training']['max_steps'] = 10
            config['training']['save_steps'] = 5
            config['training']['logging_steps'] = 1
            
            with open("config_demo.yaml", 'w') as f:
                yaml.dump(config, f)
            
            config_file = "config_demo.yaml"
        else:
            config_file = "config.yaml"
        
        # Run training
        cmd = [
            sys.executable, "src/trainer.py",
            "--config", config_file,
            "--train-file", "train_data.json",
            "--val-file", "val_data.json",
            "--test-file", "test_data.json"
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            logger.info("✅ Training completed successfully!")
            return True
        else:
            logger.error(f"❌ Training failed: {result.stderr}")
            return False
            
    except Exception as e:
        logger.error(f"❌ Training failed: {e}")
        return False

def run_evaluation():
    """Run model evaluation"""
    logger.info("📊 Starting model evaluation...")
    
    if not os.path.exists("test_data.json"):
        logger.error("❌ Test data not found.")
        return False
    
    try:
        cmd = [
            sys.executable, "src/trainer.py",
            "--evaluate-only",
            "--test-file", "test_data.json"
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            logger.info("✅ Evaluation completed!")
            return True
        else:
            logger.error(f"❌ Evaluation failed: {result.stderr}")
            return False
            
    except Exception as e:
        logger.error(f"❌ Evaluation failed: {e}")
        return False

def run_demo_app():
    """Launch the Streamlit demo application"""
    logger.info("🌐 Launching demo application...")
    
    try:
        cmd = [
            "streamlit", "run", "src/demo_app.py",
            "--server.port", "8501",
            "--server.address", "0.0.0.0"
        ]
        
        subprocess.run(cmd)
        
    except KeyboardInterrupt:
        logger.info("Demo application stopped by user")
    except Exception as e:
        logger.error(f"❌ Demo application failed: {e}")

def run_h100_pipeline():
    """Run H100 distributed training pipeline"""
    logger.info("🏭 Setting up H100 pipeline...")
    
    try:
        from src.h100_pipeline import H100Pipeline
        
        pipeline = H100Pipeline()
        
        # Estimate training time
        with open("train_data.json", 'r') as f:
            import json
            train_data = json.load(f)
        
        estimate = pipeline.estimate_training_time(
            num_samples=len(train_data),
            batch_size=8,
            num_epochs=3
        )
        
        logger.info("📊 H100 Training Estimate:")
        logger.info(f"   Training time: {estimate['training_time_hours']:.1f} hours")
        logger.info(f"   Estimated cost: ${estimate['estimated_cost_usd']:.2f}")
        
        # Create SLURM script
        script_path = pipeline.create_slurm_script("educational-ai-demo")
        logger.info(f"✅ SLURM script created: {script_path}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ H100 pipeline setup failed: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Educational AI Fine-tuning Demo")
    parser.add_argument("--mode", choices=[
        "full", "data-only", "train-only", "demo-only", "h100", "quick-demo"
    ], default="demo-only", help="Execution mode")
    
    args = parser.parse_args()
    
    logger.info("🎓 Educational AI Fine-tuning Demo Starting...")
    
    # Check requirements
    if not check_requirements():
        sys.exit(1)
    
    # Setup directories
    setup_directories()
    
    if args.mode == "full":
        # Full pipeline
        logger.info("🔄 Running full pipeline...")
        
        if not run_data_processing():
            sys.exit(1)
        
        if not run_training():
            sys.exit(1)
        
        if not run_evaluation():
            sys.exit(1)
        
        logger.info("✅ Full pipeline completed!")
        
        # Launch demo
        run_demo_app()
        
    elif args.mode == "data-only":
        # Data processing only
        if not run_data_processing():
            sys.exit(1)
        
    elif args.mode == "train-only":
        # Training only
        if not run_training():
            sys.exit(1)
        
        if not run_evaluation():
            sys.exit(1)
    
    elif args.mode == "quick-demo":
        # Quick demo with minimal training
        logger.info("🚀 Running quick demo...")
        
        if not run_data_processing():
            logger.warning("⚠️ Data processing failed, using demo mode without real data")
        
        if not run_training(quick_demo=True):
            logger.warning("⚠️ Training failed, demo will show simulated results")
        
        # Launch demo
        run_demo_app()
        
    elif args.mode == "h100":
        # H100 pipeline setup
        if not run_h100_pipeline():
            sys.exit(1)
    
    elif args.mode == "demo-only":
        # Demo application only
        run_demo_app()
    
    logger.info("🎉 Demo completed!")

if __name__ == "__main__":
    main()
