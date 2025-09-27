"""
macOS-Compatible Real-time Fine-tuning Demo Application
Interactive Streamlit app showing fine-tuning progress and model comparison
Works on macOS without unsloth dependency
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import json
import os
import time
import threading
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Educational AI Fine-tuning Demo (macOS)",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    .status-success {
        background-color: #d4edda;
        color: #155724;
        padding: 0.75rem;
        border-radius: 0.375rem;
        border: 1px solid #c3e6cb;
    }
    .status-error {
        background-color: #f8d7da;
        color: #721c24;
        padding: 0.75rem;
        border-radius: 0.375rem;
        border: 1px solid #f5c6cb;
    }
    .status-warning {
        background-color: #fff3cd;
        color: #856404;
        padding: 0.75rem;
        border-radius: 0.375rem;
        border: 1px solid #ffeaa7;
    }
</style>
""", unsafe_allow_html=True)

class MacOSCompatibleTrainer:
    """Simple trainer for macOS without unsloth dependency"""
    
    def __init__(self):
        self.model_name = "microsoft/DialoGPT-small"
        self.model = None
        self.tokenizer = None
        self.training_history = []
        
    def load_model(self):
        """Load a small model compatible with macOS"""
        try:
            st.info("Loading model for macOS compatibility...")
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                dtype=torch.float32,
                device_map="cpu"
            )
            
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            
            # Properly set up padding token to avoid attention mask warnings
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            self.tokenizer.padding_side = "right"
            
            st.success("✅ Model loaded successfully!")
            return True
            
        except Exception as e:
            st.error(f"❌ Failed to load model: {e}")
            return False
    
    def simulate_training(self, num_epochs=3):
        """Simulate training process for demo"""
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for epoch in range(num_epochs):
            for step in range(10):  # 10 steps per epoch
                # Simulate training step
                time.sleep(0.5)
                
                # Update progress
                total_steps = num_epochs * 10
                current_step = epoch * 10 + step + 1
                progress = current_step / total_steps
                
                progress_bar.progress(progress)
                status_text.text(f"Epoch {epoch + 1}/{num_epochs}, Step {step + 1}/10")
                
                # Simulate metrics
                loss = 2.5 - (epoch * 0.5) - (step * 0.02) + (0.1 * (step % 3))
                self.training_history.append({
                    'epoch': epoch + 1,
                    'step': current_step,
                    'loss': loss,
                    'timestamp': datetime.now()
                })
        
        progress_bar.progress(1.0)
        status_text.text("Training completed!")
        st.success("🎉 Training simulation completed!")
        
        return self.training_history
    
    def generate_response(self, prompt, max_length=50):
        """Generate a response using the model"""
        if not self.model or not self.tokenizer:
            return "Model not loaded. Please load the model first."
        
        try:
            # Encode with attention mask to avoid warnings
            inputs = self.tokenizer(
                prompt, 
                return_tensors="pt", 
                padding=True, 
                truncation=True
            )
            
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs.input_ids,
                    attention_mask=inputs.attention_mask,
                    max_length=max_length,
                    num_return_sequences=1,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            return response[len(prompt):].strip()
            
        except Exception as e:
            return f"Error generating response: {e}"

def load_sample_data():
    """Load sample data for demonstration"""
    try:
        data_files = [
            "processed_data/train_data.json",
            "train_data.json",
            "val_data.json"
        ]
        
        for file_path in data_files:
            if os.path.exists(file_path):
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                return data[:5]  # Return first 5 samples
        
        # Return mock data if no files found
        return [
            {
                "instruction": "What is machine learning?",
                "output": "Machine learning is a subset of artificial intelligence that enables computers to learn and improve from experience without being explicitly programmed."
            },
            {
                "instruction": "Explain neural networks",
                "output": "Neural networks are computing systems inspired by biological neural networks. They consist of interconnected nodes (neurons) that process information."
            },
            {
                "instruction": "What is deep learning?",
                "output": "Deep learning is a subset of machine learning that uses neural networks with multiple layers to model and understand complex patterns in data."
            }
        ]
        
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        return []

def create_training_plot(history):
    """Create a plot of training progress"""
    if not history:
        return go.Figure()
    
    df = pd.DataFrame(history)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df['step'],
        y=df['loss'],
        mode='lines+markers',
        name='Training Loss',
        line=dict(color='#1f77b4', width=2),
        marker=dict(size=6)
    ))
    
    fig.update_layout(
        title="Training Progress",
        xaxis_title="Training Steps",
        yaxis_title="Loss",
        template="plotly_white",
        height=400
    )
    
    return fig

def main():
    """Main application"""
    
    # Header
    st.markdown('<h1 class="main-header">🎓 Educational AI Fine-tuning Demo</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; color: #666;">macOS Compatible Version</p>', unsafe_allow_html=True)
    
    # Initialize session state
    if 'trainer' not in st.session_state:
        st.session_state.trainer = MacOSCompatibleTrainer()
    
    if 'training_completed' not in st.session_state:
        st.session_state.training_completed = False
    
    # Sidebar
    with st.sidebar:
        st.header("🎛️ Controls")
        
        st.subheader("Model Management")
        if st.button("Load Model", type="primary"):
            with st.spinner("Loading model..."):
                success = st.session_state.trainer.load_model()
                if success:
                    st.session_state.model_loaded = True
        
        if st.session_state.trainer.model:
            st.markdown('<div class="status-success">✅ Model Loaded</div>', unsafe_allow_html=True)
        
        st.subheader("Training")
        if st.button("Start Training Simulation"):
            if st.session_state.trainer.model:
                st.session_state.training_completed = True
                history = st.session_state.trainer.simulate_training()
                st.session_state.training_history = history
            else:
                st.warning("Please load the model first!")
        
        st.subheader("System Info")
        st.info(f"""
        **Platform**: macOS (Apple Silicon Compatible)
        **Python**: {sys.version.split()[0]}
        **PyTorch**: {torch.__version__}
        **Device**: CPU
        """)
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("📊 Training Dashboard")
        
        if st.session_state.trainer.model:
            st.markdown('<div class="status-success">🚀 Model Ready for Training</div>', unsafe_allow_html=True)
            
            # Training progress
            if st.session_state.training_completed and 'training_history' in st.session_state:
                st.subheader("Training Progress")
                fig = create_training_plot(st.session_state.training_history)
                st.plotly_chart(fig, use_container_width=True)
                
                # Metrics
                history = st.session_state.training_history
                if history:
                    final_loss = history[-1]['loss']
                    initial_loss = history[0]['loss']
                    improvement = ((initial_loss - final_loss) / initial_loss) * 100
                    
                    col_metric1, col_metric2, col_metric3 = st.columns(3)
                    with col_metric1:
                        st.metric("Final Loss", f"{final_loss:.3f}")
                    with col_metric2:
                        st.metric("Improvement", f"{improvement:.1f}%")
                    with col_metric3:
                        st.metric("Training Steps", len(history))
            else:
                st.info("Start training to see progress charts and metrics.")
        else:
            st.markdown('<div class="status-warning">⚠️ Please load a model to begin</div>', unsafe_allow_html=True)
        
        # Model Testing
        if st.session_state.trainer.model:
            st.header("🤖 Model Testing")
            
            test_prompt = st.text_input("Enter a prompt to test the model:", "What is artificial intelligence?")
            
            if st.button("Generate Response"):
                with st.spinner("Generating response..."):
                    response = st.session_state.trainer.generate_response(test_prompt)
                    st.text_area("Model Response:", response, height=100)
    
    with col2:
        st.header("📈 Sample Data")
        
        sample_data = load_sample_data()
        if sample_data:
            st.success(f"✅ Loaded {len(sample_data)} samples")
            
            for i, sample in enumerate(sample_data[:3]):
                with st.expander(f"Sample {i+1}"):
                    st.write("**Instruction:**", sample.get('instruction', 'N/A'))
                    st.write("**Output:**", sample.get('output', 'N/A'))
        else:
            st.warning("No sample data found")
        
        st.header("🔧 Quick Actions")
        
        if st.button("Process Data"):
            st.info("Data processing would run here (simplified for demo)")
        
        if st.button("Evaluate Model"):
            st.info("Model evaluation would run here (simplified for demo)")
        
        if st.button("Export Results"):
            st.info("Results would be exported here (simplified for demo)")

if __name__ == "__main__":
    main()
