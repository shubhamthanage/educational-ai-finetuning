# 🎓 Educational AI Fine-tuning Pipeline

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-green.svg)](https://streamlit.io/)
[![macOS](https://img.shields.io/badge/macOS-Compatible-lightgrey.svg)](https://www.apple.com/macos/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A comprehensive end-to-end pipeline for fine-tuning large language models on educational content, featuring real-time monitoring, distributed training support, and interactive demonstrations.

## 🚀 Features

### 🔧 Core Capabilities
- **Advanced Data Processing**: Automated parsing of VTT transcripts and chat logs
- **Optimized Fine-tuning**: LoRA/QLoRA with Unsloth optimizations for Llama 3.1 8B
- **Real-time Monitoring**: Live training metrics with Weights & Biases integration
- **Interactive Demo**: Streamlit-based interface with model comparison
- **H100 Scalability**: Distributed training support for GPU clusters
- **Comprehensive Evaluation**: Multiple metrics including ROUGE, BLEU, BERTScore

### 📊 Data Pipeline
- **Multi-format Support**: VTT transcripts, chat logs, Q&A pairs
- **Quality Filtering**: Automated quality scoring and filtering
- **Smart Segmentation**: Topic-based content organization
- **Context Preservation**: Maintains temporal and conversational context

### 🤖 Model Architecture
- **Base Model**: Llama 3.1 8B Instruct (optimized 4-bit quantization)
- **Fine-tuning Method**: LoRA with rank-64 adaptation
- **Memory Optimization**: 4-bit quantization with BitsAndBytes
- **Performance**: ~8GB VRAM for local training, scalable to H100 clusters

## 📦 Installation

### Prerequisites
- Python 3.10+
- CUDA 12.1+ (for GPU training on NVIDIA)
- 16GB+ RAM recommended
- 8GB+ VRAM for local GPU training
- **macOS Support**: Apple Silicon compatible (M1/M2/M3)

### Quick Setup
```bash
# Clone the repository
git clone https://github.com/shubhamthanage/educational-ai-finetuning.git
cd educational-ai-finetuning

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Setup directories and run demo
python run_demo_macos.py  # For macOS users
# OR
python run_demo.py --mode demo-only  # For GPU users
```

### Development Setup
```bash
# Install development dependencies
pip install -r requirements.txt

# Install additional evaluation packages
pip install rouge-score bert-score nltk sentence-transformers

# Download NLTK data
python -c "import nltk; nltk.download('punkt')"
```

## 🗂️ Data Structure

Place your lecture data in the `data/` directory:

```
data/
├── GMT20250802-032914_Recording.cc.vtt          # VTT transcript
├── GMT20250802-032914_RecordingnewChat.txt      # Chat log
├── GMT20250803-033052_Recording.cc.vtt          # More transcripts...
└── GMT20250803-033052_RecordingnewChat.txt      # More chats...
```

### Supported Formats

**VTT Transcripts** (WebVTT format):
```
WEBVTT

00:01:25.000 --> 00:01:33.000
Welcome to today's lecture on generative AI...

00:01:33.000 --> 00:01:45.000
We'll be covering the fundamentals of large language models...
```

**Chat Logs** (Tab-separated format):
```
00:01:13	sudhanshu kumar:	Hi Everyone
00:01:58	Student Name:	What is the difference between AI and ML?
00:02:15	sudhanshu kumar:	Great question! Let me explain...
```

## 🚀 Quick Start

### 🍎 macOS Users (Apple Silicon)
```bash
# Use the macOS-compatible launcher
python run_demo_macos.py
```
- Automatically detects macOS and runs compatible demo
- Uses CPU-optimized models (DialoGPT-small)
- No GPU dependencies required
- Perfect for learning and experimentation

### 🖥️ GPU Users (NVIDIA/Intel)
```bash
python run_demo.py --mode demo-only
```
Launches the interactive demo with simulated data.

### 2. Quick Training Demo
```bash
python run_demo.py --mode quick-demo
```
Processes your data and runs minimal training for demonstration.

### 3. Full Pipeline
```bash
python run_demo.py --mode full
```
Complete pipeline: data processing → training → evaluation → demo.

### 4. Individual Components

**Data Processing Only:**
```bash
python run_demo.py --mode data-only
```

**Training Only:**
```bash
python run_demo.py --mode train-only
```

**H100 Pipeline Setup:**
```bash
python run_demo.py --mode h100
```

## 📊 Interactive Demo

The Streamlit demo provides:

### 🏠 Overview Dashboard
- System architecture visualization
- Real-time pipeline status
- Resource utilization metrics
- Data quality indicators

### 📊 Data Processing
- File upload and validation
- Processing configuration
- Quality metrics visualization
- Sample data preview

### 🚀 Fine-tuning Interface
- Training parameter configuration
- Real-time loss curves
- GPU utilization monitoring
- Training log streaming

### 🤖 Model Comparison
- Side-by-side response comparison
- Performance benchmarking
- Quality metrics visualization
- Interactive Q&A testing

### 📈 Analytics Dashboard
- Training convergence analysis
- Data distribution insights
- Performance benchmarks
- Comprehensive reporting

## ⚙️ Configuration

### Basic Configuration (`config.yaml`)
```yaml
model:
  name: "unsloth/llama-3.1-8b-bnb-4bit"
  max_seq_length: 2048

training:
  num_train_epochs: 3
  per_device_train_batch_size: 2
  learning_rate: 2e-4
  
lora:
  r: 64
  lora_alpha: 16
  lora_dropout: 0.1
```

### Advanced Training Options
- **Batch Size**: Adjust based on VRAM (1-8)
- **Learning Rate**: 1e-4 to 5e-4 for educational content
- **LoRA Rank**: 16-128 (higher = more parameters)
- **Sequence Length**: 1024-4096 (longer = more context)

## 🏭 H100 Cluster Deployment

### Prerequisites
- SLURM cluster with H100 GPUs
- Shared filesystem access
- InfiniBand networking (recommended)

### Setup
```bash
# Generate SLURM script
python run_demo.py --mode h100

# Submit job
sbatch educational-ai-demo_slurm.sh

# Monitor job
squeue -u $USER
```

### Performance Estimates
- **Single H100**: ~2 hours for 1000 samples, 3 epochs
- **8x H100**: ~15 minutes for 1000 samples, 3 epochs
- **Memory Usage**: ~40GB per H100 with DeepSpeed ZeRO-3
- **Cost Estimate**: ~$4/hour per H100

### Distributed Training Features
- **DeepSpeed ZeRO-3**: Parameter sharding across GPUs
- **Gradient Compression**: Reduced communication overhead
- **Dynamic Loss Scaling**: Automatic mixed precision
- **Fault Tolerance**: Checkpoint resumption support

## 📈 Evaluation Metrics

### Language Quality
- **ROUGE-1/2/L**: N-gram overlap with references
- **BLEU**: Translation quality metric
- **BERTScore**: Semantic similarity using BERT

### Educational Quality
- **Educational Content**: Domain-specific terminology usage
- **Clarity**: Structural indicators and transitions
- **Completeness**: Response comprehensiveness
- **Instruction Following**: Adherence to question requirements

### Response Quality
- **Coherence**: Logical flow and structure
- **Fluency**: Grammar and readability
- **Informativeness**: Content density and relevance

## 🔧 Advanced Usage

### Custom Data Processing
```python
from src.data_processor import DataProcessor

processor = DataProcessor()
samples = processor.process_all_files()

# Custom quality filtering
high_quality = [s for s in samples if s.quality_score > 0.8]

# Custom data splits
train, val, test = processor.create_training_splits(high_quality)
```

### Manual Training
```python
from src.trainer import EducationalTrainer

trainer = EducationalTrainer("config.yaml")
trainer.load_model_and_tokenizer()

train_dataset, val_dataset = trainer.load_dataset("train_data.json", "val_data.json")
trainer.train(train_dataset, val_dataset)
```

### Custom Evaluation
```python
from src.evaluator import EducationalEvaluator

evaluator = EducationalEvaluator()
results = evaluator.evaluate_model_predictions(predictions, test_data)

# Generate report
report = evaluator.generate_evaluation_report(results, "My Model")
```

## 📊 Monitoring & Logging

### Weights & Biases Integration
```bash
# Setup wandb
wandb login

# Configure in config.yaml
training:
  report_to: "wandb"
```

### Local Monitoring
- Training metrics saved to `results/training_metrics.json`
- Evaluation results in `results/evaluation_results.json`
- Model checkpoints in `results/checkpoint-*/`

### GPU Monitoring
```bash
# Real-time GPU stats
watch -n 1 nvidia-smi

# Memory usage tracking
python -c "from src.h100_pipeline import H100Pipeline; print(H100Pipeline().monitor_gpu_utilization())"
```

## 🐛 Troubleshooting

### Common Issues

**macOS Compatibility Issues:**
```bash
# If you get unsloth errors on macOS, use the macOS-compatible version
python run_demo_macos.py

# For torch_dtype deprecation warnings, update your code to use:
# dtype=torch.float32 instead of torch_dtype=torch.float32
```

**CUDA Out of Memory:**
```bash
# Reduce batch size
per_device_train_batch_size: 1
gradient_accumulation_steps: 8

# Use gradient checkpointing
use_gradient_checkpointing: true
```

**Slow Training:**
```bash
# Enable optimizations
bf16: true
tf32: true
dataloader_num_workers: 4
group_by_length: true
```

**Model Loading Issues:**
```bash
# Clear cache
rm -rf ~/.cache/huggingface/

# Reinstall transformers
pip install --upgrade transformers accelerate
```

### Performance Optimization

**Local Training:**
- Use `unsloth` for 2x speedup
- Enable Flash Attention if available
- Optimize batch size for your GPU

**Distributed Training:**
- Use DeepSpeed ZeRO for memory efficiency
- Enable gradient compression
- Tune communication backends

## 📚 Educational Applications

### Use Cases
- **Lecture Assistant**: Answer student questions based on course content
- **Content Summarization**: Generate lecture summaries and key points
- **Interactive Q&A**: Create educational chatbots for specific domains
- **Assessment Generation**: Generate questions and explanations

### Domain Adaptation
- **Computer Science**: Programming, algorithms, data structures
- **Mathematics**: Problem-solving, theorem explanations
- **Sciences**: Concept explanations, experimental procedures
- **Languages**: Grammar, literature analysis, writing assistance

## 🤝 Contributing

### Development Workflow
1. Fork the repository
2. Create feature branch: `git checkout -b feature/amazing-feature`
3. Commit changes: `git commit -m 'Add amazing feature'`
4. Push to branch: `git push origin feature/amazing-feature`
5. Open pull request

### Code Standards
- Follow PEP 8 style guide
- Add type hints for functions
- Include docstrings for classes and methods
- Write unit tests for new features

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Unsloth**: For optimized fine-tuning implementations
- **Hugging Face**: For transformer models and datasets
- **Meta**: For Llama 3.1 base models
- **DeepSpeed**: For distributed training optimizations
- **Educational Community**: For inspiring this project

## 📞 Support

- **Issues**: GitHub Issues for bug reports
- **Discussions**: GitHub Discussions for questions
- **Documentation**: Check the `/docs` folder for detailed guides
- **Examples**: See `/examples` for usage patterns

---

**Built with ❤️ for the educational AI community**
