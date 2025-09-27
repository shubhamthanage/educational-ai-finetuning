"""
H100 GPU Cluster Pipeline for Large-Scale Fine-tuning
Distributed training setup with multi-GPU support and optimizations
"""

import os
import json
import yaml
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import subprocess
from pathlib import Path
from typing import Dict, List, Optional
import logging
from datetime import datetime

import transformers
from transformers import TrainingArguments
from accelerate import Accelerator, DeepSpeedPlugin
from deepspeed import zero
import wandb

from trainer import EducationalTrainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class H100Pipeline:
    """Scalable pipeline for H100 GPU cluster deployment"""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.config = self._load_config(config_path)
        self.accelerator = None
        self.world_size = None
        self.local_rank = None
        self.global_rank = None
        
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration with H100 optimizations"""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # Apply H100-specific optimizations
        h100_config = config.get('hardware', {}).get('h100', {})
        
        # Update training config for H100
        config['training'].update({
            'per_device_train_batch_size': 8,  # Larger batch size for H100
            'per_device_eval_batch_size': 8,
            'gradient_accumulation_steps': 2,
            'dataloader_num_workers': 8,
            'bf16': True,  # Use BF16 for H100
            'tf32': True,  # Enable TF32 for better performance
            'optim': 'adamw_torch_fused',  # Fused optimizer
            'group_by_length': True,
            'dataloader_pin_memory': True,
        })
        
        # DeepSpeed configuration
        config['deepspeed'] = {
            'zero_stage': 3,
            'offload_optimizer': False,  # H100 has enough memory
            'offload_param': False,
            'overlap_comm': True,
            'contiguous_gradients': True,
            'sub_group_size': 1e9,
            'reduce_bucket_size': 5e8,
            'stage3_prefetch_bucket_size': 5e7,
            'stage3_param_persistence_threshold': 1e6,
        }
        
        return config
    
    def setup_distributed(self):
        """Setup distributed training environment"""
        # Initialize distributed training
        if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
            self.global_rank = int(os.environ['RANK'])
            self.local_rank = int(os.environ['LOCAL_RANK'])
            self.world_size = int(os.environ['WORLD_SIZE'])
        else:
            logger.info("Setting up single-node training")
            self.global_rank = 0
            self.local_rank = 0
            self.world_size = torch.cuda.device_count()
        
        # Set device
        torch.cuda.set_device(self.local_rank)
        
        # Initialize process group
        if self.world_size > 1:
            dist.init_process_group(
                backend=self.config['hardware']['h100']['distributed_backend'],
                rank=self.global_rank,
                world_size=self.world_size
            )
        
        logger.info(f"Distributed setup complete. Rank: {self.global_rank}, World size: {self.world_size}")
    
    def setup_accelerator(self):
        """Setup Accelerate with DeepSpeed"""
        # DeepSpeed plugin configuration
        deepspeed_plugin = DeepSpeedPlugin(
            zero_stage=self.config['deepspeed']['zero_stage'],
            offload_optimizer_device='none',
            offload_param_device='none',
            zero3_init_flag=True,
            zero3_save_16bit_model=True,
        )
        
        # Initialize accelerator
        self.accelerator = Accelerator(
            deepspeed_plugin=deepspeed_plugin,
            mixed_precision=self.config['hardware']['h100']['mixed_precision'],
            gradient_accumulation_steps=self.config['training']['gradient_accumulation_steps'],
            log_with="wandb" if self.config['training']['report_to'] == 'wandb' else None,
        )
        
        # Initialize wandb for main process only
        if self.accelerator.is_main_process and self.config['training']['report_to'] == 'wandb':
            wandb.init(
                project="educational-ai-h100",
                name=f"h100-distributed-{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                config=self.config
            )
        
        logger.info("Accelerator setup complete with DeepSpeed")
    
    def optimize_model_for_h100(self, model):
        """Apply H100-specific optimizations to the model"""
        # Enable Flash Attention if available
        try:
            from flash_attn import flash_attn_func
            logger.info("Flash Attention available - will be used automatically")
        except ImportError:
            logger.warning("Flash Attention not available - consider installing for better performance")
        
        # Compile model for better performance (PyTorch 2.0+)
        if hasattr(torch, 'compile'):
            try:
                model = torch.compile(model, mode='max-autotune')
                logger.info("Model compiled with torch.compile for better performance")
            except Exception as e:
                logger.warning(f"Model compilation failed: {e}")
        
        # Enable TensorFloat-32 for better performance
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        
        return model
    
    def create_distributed_trainer(self, model, tokenizer, train_dataset, eval_dataset=None):
        """Create distributed trainer with H100 optimizations"""
        training_config = self.config['training']
        
        # Adjust batch size for distributed training
        per_device_batch_size = training_config['per_device_train_batch_size']
        total_batch_size = per_device_batch_size * self.world_size * training_config['gradient_accumulation_steps']
        
        logger.info(f"Total effective batch size: {total_batch_size}")
        
        # Training arguments with H100 optimizations
        training_args = TrainingArguments(
            output_dir=training_config['output_dir'],
            num_train_epochs=training_config['num_train_epochs'],
            per_device_train_batch_size=per_device_batch_size,
            per_device_eval_batch_size=training_config.get('per_device_eval_batch_size', per_device_batch_size),
            gradient_accumulation_steps=training_config['gradient_accumulation_steps'],
            learning_rate=training_config['learning_rate'],
            weight_decay=training_config['weight_decay'],
            optim=training_config['optim'],
            bf16=training_config.get('bf16', True),
            tf32=training_config.get('tf32', True),
            max_grad_norm=training_config['max_grad_norm'],
            warmup_ratio=training_config['warmup_ratio'],
            lr_scheduler_type=training_config['lr_scheduler_type'],
            save_steps=training_config['save_steps'],
            logging_steps=training_config['logging_steps'],
            evaluation_strategy="steps" if eval_dataset else "no",
            eval_steps=training_config['save_steps'] if eval_dataset else None,
            save_total_limit=3,
            load_best_model_at_end=True if eval_dataset else False,
            metric_for_best_model="eval_loss" if eval_dataset else None,
            report_to=training_config.get('report_to', 'none'),
            
            # Distributed training settings
            local_rank=self.local_rank,
            ddp_find_unused_parameters=False,
            ddp_bucket_cap_mb=25,
            ddp_broadcast_buffers=False,
            
            # Performance optimizations
            dataloader_num_workers=training_config.get('dataloader_num_workers', 8),
            dataloader_pin_memory=training_config.get('dataloader_pin_memory', True),
            group_by_length=training_config.get('group_by_length', True),
            
            # DeepSpeed integration
            deepspeed=self._create_deepspeed_config(),
            
            # Logging and monitoring
            run_name=f"h100-educational-ai-{self.global_rank}",
            logging_first_step=True,
            logging_nan_inf_filter=True,
        )
        
        # Use SFTTrainer with distributed support
        from trl import SFTTrainer
        
        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=tokenizer,
            max_seq_length=self.config['model']['max_seq_length'],
        )
        
        return trainer
    
    def _create_deepspeed_config(self) -> str:
        """Create DeepSpeed configuration file"""
        deepspeed_config = {
            "fp16": {
                "enabled": False
            },
            "bf16": {
                "enabled": True
            },
            "zero_optimization": {
                "stage": self.config['deepspeed']['zero_stage'],
                "offload_optimizer": {
                    "device": "none"
                },
                "offload_param": {
                    "device": "none"
                },
                "overlap_comm": self.config['deepspeed']['overlap_comm'],
                "contiguous_gradients": self.config['deepspeed']['contiguous_gradients'],
                "sub_group_size": int(self.config['deepspeed']['sub_group_size']),
                "reduce_bucket_size": int(self.config['deepspeed']['reduce_bucket_size']),
                "stage3_prefetch_bucket_size": int(self.config['deepspeed']['stage3_prefetch_bucket_size']),
                "stage3_param_persistence_threshold": int(self.config['deepspeed']['stage3_param_persistence_threshold']),
                "stage3_max_live_parameters": 1e9,
                "stage3_max_reuse_distance": 1e9,
                "gather_16bit_weights_on_model_save": True
            },
            "gradient_accumulation_steps": self.config['training']['gradient_accumulation_steps'],
            "gradient_clipping": self.config['training']['max_grad_norm'],
            "steps_per_print": self.config['training']['logging_steps'],
            "train_batch_size": "auto",
            "train_micro_batch_size_per_gpu": "auto",
            "wall_clock_breakdown": False,
            "comms_logger": {
                "enabled": False
            }
        }
        
        # Save config file
        config_path = "deepspeed_config.json"
        with open(config_path, 'w') as f:
            json.dump(deepspeed_config, f, indent=2)
        
        return config_path
    
    def monitor_gpu_utilization(self):
        """Monitor H100 GPU utilization"""
        try:
            result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu', 
                                   '--format=csv,noheader,nounits'], capture_output=True, text=True)
            
            if result.returncode == 0:
                lines = result.stdout.strip().split('\n')
                gpu_stats = []
                
                for i, line in enumerate(lines):
                    parts = line.split(', ')
                    if len(parts) >= 4:
                        gpu_stats.append({
                            'gpu_id': i,
                            'utilization': float(parts[0]),
                            'memory_used': float(parts[1]),
                            'memory_total': float(parts[2]),
                            'temperature': float(parts[3])
                        })
                
                return gpu_stats
        except Exception as e:
            logger.warning(f"Failed to get GPU stats: {e}")
        
        return []
    
    def run_distributed_training(self, train_file: str, val_file: str = None, test_file: str = None):
        """Run distributed training on H100 cluster"""
        logger.info("Starting H100 distributed training pipeline")
        
        # Setup distributed environment
        self.setup_distributed()
        self.setup_accelerator()
        
        # Initialize trainer
        trainer = EducationalTrainer(config_path="config.yaml")
        
        # Load model and tokenizer
        trainer.load_model_and_tokenizer()
        
        # Optimize model for H100
        trainer.model = self.optimize_model_for_h100(trainer.model)
        
        # Load datasets
        train_dataset, val_dataset = trainer.load_dataset(train_file, val_file)
        
        # Create distributed trainer
        distributed_trainer = self.create_distributed_trainer(
            trainer.model, trainer.tokenizer, train_dataset, val_dataset
        )
        
        # Start training with monitoring
        logger.info("Starting distributed training...")
        
        # Monitor GPU utilization during training
        if self.accelerator.is_main_process:
            self._start_gpu_monitoring()
        
        # Train the model
        distributed_trainer.train()
        
        # Save model (only on main process)
        if self.accelerator.is_main_process:
            logger.info("Saving final model...")
            distributed_trainer.save_model()
            
            # Evaluate if test data provided
            if test_file and os.path.exists(test_file):
                logger.info("Running final evaluation...")
                results = trainer.evaluate_model(test_file)
                
                # Log results to wandb
                if self.config['training']['report_to'] == 'wandb':
                    wandb.log(results)
        
        # Cleanup
        if self.world_size > 1:
            dist.destroy_process_group()
        
        logger.info("H100 distributed training completed!")
    
    def _start_gpu_monitoring(self):
        """Start GPU monitoring in a separate thread"""
        import threading
        import time
        
        def monitor():
            while True:
                stats = self.monitor_gpu_utilization()
                if stats and self.config['training']['report_to'] == 'wandb':
                    # Log GPU stats to wandb
                    gpu_metrics = {}
                    for stat in stats:
                        gpu_id = stat['gpu_id']
                        gpu_metrics[f'gpu_{gpu_id}_utilization'] = stat['utilization']
                        gpu_metrics[f'gpu_{gpu_id}_memory_used'] = stat['memory_used']
                        gpu_metrics[f'gpu_{gpu_id}_temperature'] = stat['temperature']
                    
                    wandb.log(gpu_metrics)
                
                time.sleep(30)  # Monitor every 30 seconds
        
        monitoring_thread = threading.Thread(target=monitor, daemon=True)
        monitoring_thread.start()
    
    def estimate_training_time(self, num_samples: int, batch_size: int, num_epochs: int) -> Dict:
        """Estimate training time on H100 cluster"""
        # H100 performance estimates (tokens per second per GPU)
        h100_tokens_per_second = 15000  # Approximate for Llama 8B
        
        # Calculate total tokens
        avg_sequence_length = self.config['model']['max_seq_length']
        total_tokens = num_samples * avg_sequence_length * num_epochs
        
        # Calculate time with distributed training
        effective_throughput = h100_tokens_per_second * self.world_size
        training_time_seconds = total_tokens / effective_throughput
        
        return {
            'total_tokens': total_tokens,
            'training_time_hours': training_time_seconds / 3600,
            'tokens_per_second_per_gpu': h100_tokens_per_second,
            'effective_throughput': effective_throughput,
            'estimated_cost_usd': (training_time_seconds / 3600) * self.world_size * 4.0  # $4/hour per H100
        }
    
    def create_slurm_script(self, job_name: str, num_nodes: int = 1, gpus_per_node: int = 8) -> str:
        """Create SLURM script for H100 cluster deployment"""
        slurm_script = f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --nodes={num_nodes}
#SBATCH --ntasks-per-node={gpus_per_node}
#SBATCH --gres=gpu:{gpus_per_node}
#SBATCH --cpus-per-task=8
#SBATCH --mem=480GB
#SBATCH --time=24:00:00
#SBATCH --partition=h100

# Load modules
module load cuda/12.1
module load python/3.10

# Set environment variables
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NCCL_DEBUG=INFO
export NCCL_TREE_THRESHOLD=0

# Install dependencies
pip install -r requirements.txt

# Run distributed training
torchrun \\
    --nproc_per_node={gpus_per_node} \\
    --nnodes={num_nodes} \\
    --master_addr=$SLURM_LAUNCH_NODE_IPADDR \\
    --master_port=29500 \\
    src/h100_pipeline.py \\
    --train-file train_data.json \\
    --val-file val_data.json \\
    --test-file test_data.json
"""
        
        # Save script
        script_path = f"{job_name}_slurm.sh"
        with open(script_path, 'w') as f:
            f.write(slurm_script)
        
        # Make executable
        os.chmod(script_path, 0o755)
        
        logger.info(f"SLURM script created: {script_path}")
        return script_path
    
    def deploy_to_cluster(self, job_name: str, num_nodes: int = 1, gpus_per_node: int = 8):
        """Deploy training job to H100 cluster"""
        # Create SLURM script
        script_path = self.create_slurm_script(job_name, num_nodes, gpus_per_node)
        
        # Submit job
        try:
            result = subprocess.run(['sbatch', script_path], capture_output=True, text=True)
            if result.returncode == 0:
                job_id = result.stdout.strip().split()[-1]
                logger.info(f"Job submitted successfully. Job ID: {job_id}")
                return job_id
            else:
                logger.error(f"Failed to submit job: {result.stderr}")
                return None
        except Exception as e:
            logger.error(f"Error submitting job: {e}")
            return None


def main():
    """Main function for H100 pipeline"""
    import argparse
    
    parser = argparse.ArgumentParser(description="H100 Distributed Training Pipeline")
    parser.add_argument("--train-file", required=True, help="Training data file")
    parser.add_argument("--val-file", help="Validation data file")
    parser.add_argument("--test-file", help="Test data file")
    parser.add_argument("--job-name", default="educational-ai-h100", help="Job name")
    parser.add_argument("--num-nodes", type=int, default=1, help="Number of nodes")
    parser.add_argument("--gpus-per-node", type=int, default=8, help="GPUs per node")
    parser.add_argument("--estimate-only", action="store_true", help="Only estimate training time")
    parser.add_argument("--deploy-only", action="store_true", help="Only create and deploy job")
    
    args = parser.parse_args()
    
    # Initialize H100 pipeline
    pipeline = H100Pipeline()
    
    if args.estimate_only:
        # Load data to estimate
        with open(args.train_file, 'r') as f:
            train_data = json.load(f)
        
        estimate = pipeline.estimate_training_time(
            num_samples=len(train_data),
            batch_size=pipeline.config['training']['per_device_train_batch_size'],
            num_epochs=pipeline.config['training']['num_train_epochs']
        )
        
        print("Training Time Estimation:")
        print(json.dumps(estimate, indent=2))
        
    elif args.deploy_only:
        # Deploy to cluster
        job_id = pipeline.deploy_to_cluster(args.job_name, args.num_nodes, args.gpus_per_node)
        if job_id:
            print(f"Job deployed successfully. Job ID: {job_id}")
        else:
            print("Failed to deploy job")
    
    else:
        # Run distributed training
        pipeline.run_distributed_training(args.train_file, args.val_file, args.test_file)


if __name__ == "__main__":
    main()
