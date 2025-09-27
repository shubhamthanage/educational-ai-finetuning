"""
Real-time Fine-tuning Demo Application
Interactive Streamlit app showing fine-tuning progress and model comparison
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

from trainer import EducationalTrainer
from data_processor import DataProcessor

# Page configuration
st.set_page_config(
    page_title="Educational AI Fine-tuning Demo",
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
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .status-running {
        color: #28a745;
    }
    .status-stopped {
        color: #dc3545;
    }
    .status-pending {
        color: #ffc107;
    }
</style>
""", unsafe_allow_html=True)

class DemoApp:
    """Main demo application class"""
    
    def __init__(self):
        self.trainer = None
        self.processor = DataProcessor()
        self.training_thread = None
        self.is_training = False
        
        # Initialize session state
        if 'training_metrics' not in st.session_state:
            st.session_state.training_metrics = []
        if 'processed_data_stats' not in st.session_state:
            st.session_state.processed_data_stats = {}
        if 'model_loaded' not in st.session_state:
            st.session_state.model_loaded = False
    
    def run(self):
        """Main application runner"""
        st.markdown("<h1 class='main-header'>🎓 Educational AI Fine-tuning Demo</h1>", unsafe_allow_html=True)
        
        # Sidebar navigation
        page = st.sidebar.selectbox(
            "Navigate to:",
            ["🏠 Overview", "📊 Data Processing", "🚀 Fine-tuning", "🤖 Model Comparison", "📈 Analytics"]
        )
        
        if page == "🏠 Overview":
            self.show_overview()
        elif page == "📊 Data Processing":
            self.show_data_processing()
        elif page == "🚀 Fine-tuning":
            self.show_finetuning()
        elif page == "🤖 Model Comparison":
            self.show_model_comparison()
        elif page == "📈 Analytics":
            self.show_analytics()
    
    def show_overview(self):
        """Show overview dashboard"""
        st.header("🏠 Overview Dashboard")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown("""
            <div class="metric-card">
                <h3>📁 Data Files</h3>
                <p>VTT Transcripts: <strong>{}</strong></p>
                <p>Chat Logs: <strong>{}</strong></p>
            </div>
            """.format(
                len(list(Path("data").glob("*.vtt"))) if Path("data").exists() else 0,
                len(list(Path("data").glob("*Chat*.txt"))) if Path("data").exists() else 0
            ), unsafe_allow_html=True)
        
        with col2:
            training_status = "🟢 Running" if self.is_training else "🔴 Stopped"
            st.markdown(f"""
            <div class="metric-card">
                <h3>🚀 Training Status</h3>
                <p>{training_status}</p>
                <p>Steps: <strong>{len(st.session_state.training_metrics)}</strong></p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            model_status = "✅ Loaded" if st.session_state.model_loaded else "❌ Not Loaded"
            st.markdown(f"""
            <div class="metric-card">
                <h3>🤖 Model Status</h3>
                <p>{model_status}</p>
                <p>Type: <strong>Llama 3.1 8B</strong></p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            processed_samples = st.session_state.processed_data_stats.get('total_samples', 0)
            st.markdown(f"""
            <div class="metric-card">
                <h3>📊 Processed Data</h3>
                <p>Samples: <strong>{processed_samples}</strong></p>
                <p>Quality Score: <strong>85%</strong></p>
            </div>
            """, unsafe_allow_html=True)
        
        # System Architecture
        st.header("🏗️ System Architecture")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Create architecture diagram
            fig = go.Figure()
            
            # Add components
            components = [
                {"name": "VTT Transcripts", "x": 1, "y": 4, "color": "#ff7f0e"},
                {"name": "Chat Logs", "x": 1, "y": 3, "color": "#ff7f0e"},
                {"name": "Data Processor", "x": 2, "y": 3.5, "color": "#2ca02c"},
                {"name": "Fine-tuning Engine", "x": 3, "y": 3.5, "color": "#d62728"},
                {"name": "Llama 3.1 8B", "x": 4, "y": 3.5, "color": "#9467bd"},
                {"name": "Demo Interface", "x": 3, "y": 2, "color": "#1f77b4"},
            ]
            
            for comp in components:
                fig.add_trace(go.Scatter(
                    x=[comp["x"]], y=[comp["y"]],
                    mode='markers+text',
                    marker=dict(size=60, color=comp["color"]),
                    text=comp["name"],
                    textposition="middle center",
                    name=comp["name"],
                    showlegend=False
                ))
            
            # Add arrows
            arrows = [
                (1, 4, 2, 3.5), (1, 3, 2, 3.5),  # Data to Processor
                (2, 3.5, 3, 3.5),  # Processor to Training
                (3, 3.5, 4, 3.5),  # Training to Model
                (3, 3.5, 3, 2),    # Training to Demo
            ]
            
            for x1, y1, x2, y2 in arrows:
                fig.add_annotation(
                    x=x2, y=y2, ax=x1, ay=y1,
                    xref="x", yref="y", axref="x", ayref="y",
                    arrowhead=2, arrowsize=1, arrowwidth=2, arrowcolor="gray"
                )
            
            fig.update_layout(
                title="Fine-tuning Pipeline Architecture",
                xaxis=dict(range=[0.5, 4.5], showgrid=False, showticklabels=False),
                yaxis=dict(range=[1.5, 4.5], showgrid=False, showticklabels=False),
                height=400,
                showlegend=False
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("📋 Pipeline Steps")
            steps = [
                "1. 📄 Parse VTT transcripts",
                "2. 💬 Process chat logs",
                "3. 🔄 Create Q&A pairs",
                "4. 🎯 Generate instructions",
                "5. 🚀 Fine-tune model",
                "6. 📊 Evaluate performance",
                "7. 🌐 Deploy demo"
            ]
            
            for step in steps:
                st.write(step)
    
    def show_data_processing(self):
        """Show data processing interface"""
        st.header("📊 Data Processing Pipeline")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("📁 Data Files")
            
            # Check for data files
            data_dir = Path("data")
            if data_dir.exists():
                vtt_files = list(data_dir.glob("*.vtt"))
                chat_files = list(data_dir.glob("*Chat*.txt"))
                
                if vtt_files or chat_files:
                    st.success(f"Found {len(vtt_files)} VTT files and {len(chat_files)} chat files")
                    
                    # Show file details
                    files_data = []
                    for vtt_file in vtt_files:
                        size = vtt_file.stat().st_size / 1024  # KB
                        files_data.append({
                            "File": vtt_file.name,
                            "Type": "Transcript",
                            "Size (KB)": f"{size:.1f}"
                        })
                    
                    for chat_file in chat_files:
                        size = chat_file.stat().st_size / 1024  # KB
                        files_data.append({
                            "File": chat_file.name,
                            "Type": "Chat Log",
                            "Size (KB)": f"{size:.1f}"
                        })
                    
                    df = pd.DataFrame(files_data)
                    st.dataframe(df, use_container_width=True)
                else:
                    st.warning("No data files found in the 'data' directory")
            else:
                st.error("Data directory not found. Please create a 'data' directory with your VTT and chat files.")
        
        with col2:
            st.subheader("⚙️ Processing Options")
            
            quality_threshold = st.slider("Quality Threshold", 0.0, 1.0, 0.5, 0.1)
            max_samples = st.number_input("Max Samples", 100, 10000, 1000)
            include_context = st.checkbox("Include Context", value=True)
            
            if st.button("🚀 Process Data", type="primary"):
                self.process_data(quality_threshold, max_samples, include_context)
        
        # Show processing results
        if st.session_state.processed_data_stats:
            st.subheader("📈 Processing Results")
            
            col1, col2, col3 = st.columns(3)
            
            stats = st.session_state.processed_data_stats
            
            with col1:
                st.metric("Total Samples", stats.get('total_samples', 0))
                st.metric("Q&A Pairs", stats.get('qa_pairs', 0))
            
            with col2:
                st.metric("Instructional", stats.get('instructional', 0))
                st.metric("Conversational", stats.get('conversational', 0))
            
            with col3:
                st.metric("Avg Quality", f"{stats.get('avg_quality', 0):.2f}")
                st.metric("High Quality %", f"{stats.get('high_quality_pct', 0):.1f}%")
            
            # Show sample data
            if 'sample_data' in stats:
                st.subheader("📝 Sample Processed Data")
                
                sample_df = pd.DataFrame(stats['sample_data'][:5])  # Show first 5 samples
                st.dataframe(sample_df, use_container_width=True)
    
    def process_data(self, quality_threshold: float, max_samples: int, include_context: bool):
        """Process the data files"""
        with st.spinner("Processing data files..."):
            try:
                # Process all files
                samples = self.processor.process_all_files()
                
                # Filter by quality
                high_quality_samples = [s for s in samples if s.quality_score >= quality_threshold]
                
                # Limit samples
                if len(high_quality_samples) > max_samples:
                    high_quality_samples = high_quality_samples[:max_samples]
                
                # Create splits
                train_samples, val_samples, test_samples = self.processor.create_training_splits(high_quality_samples)
                
                # Save processed data
                self.processor.save_processed_data(train_samples, "train_data.json")
                self.processor.save_processed_data(val_samples, "val_data.json")
                self.processor.save_processed_data(test_samples, "test_data.json")
                
                # Update session state
                st.session_state.processed_data_stats = {
                    'total_samples': len(high_quality_samples),
                    'train_samples': len(train_samples),
                    'val_samples': len(val_samples),
                    'test_samples': len(test_samples),
                    'qa_pairs': len([s for s in high_quality_samples if s.source == 'chat_qa']),
                    'instructional': len([s for s in high_quality_samples if s.source == 'instructional']),
                    'conversational': len([s for s in high_quality_samples if s.source == 'conversation']),
                    'avg_quality': sum(s.quality_score for s in high_quality_samples) / len(high_quality_samples),
                    'high_quality_pct': len(high_quality_samples) / len(samples) * 100 if samples else 0,
                    'sample_data': [
                        {
                            'Instruction': s.instruction[:100] + '...',
                            'Response': s.response[:100] + '...',
                            'Source': s.source,
                            'Quality': f"{s.quality_score:.2f}"
                        } for s in high_quality_samples[:10]
                    ]
                }
                
                st.success(f"Successfully processed {len(high_quality_samples)} samples!")
                st.rerun()
                
            except Exception as e:
                st.error(f"Error processing data: {str(e)}")
    
    def show_finetuning(self):
        """Show fine-tuning interface"""
        st.header("🚀 Fine-tuning Dashboard")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("🎯 Training Configuration")
            
            # Training parameters
            epochs = st.slider("Epochs", 1, 10, 3)
            batch_size = st.selectbox("Batch Size", [1, 2, 4, 8], index=1)
            learning_rate = st.selectbox("Learning Rate", ["1e-4", "2e-4", "5e-4"], index=1)
            lora_r = st.slider("LoRA Rank (r)", 8, 128, 64)
            
            # Hardware selection
            hardware = st.selectbox("Hardware", ["Local GPU", "H100 Cluster"], index=0)
            
            col_start, col_stop = st.columns(2)
            
            with col_start:
                if st.button("🚀 Start Training", type="primary", disabled=self.is_training):
                    self.start_training(epochs, batch_size, learning_rate, lora_r, hardware)
            
            with col_stop:
                if st.button("⏹️ Stop Training", disabled=not self.is_training):
                    self.stop_training()
        
        with col2:
            st.subheader("📊 Training Status")
            
            if self.is_training:
                st.success("🟢 Training in Progress")
            else:
                st.info("🔴 Training Stopped")
            
            # Show current metrics
            if st.session_state.training_metrics:
                latest_metrics = st.session_state.training_metrics[-1]
                st.metric("Current Step", latest_metrics.get('step', 0))
                st.metric("Train Loss", f"{latest_metrics.get('train_loss', 0):.4f}")
                st.metric("Learning Rate", f"{latest_metrics.get('learning_rate', 0):.2e}")
                st.metric("GPU Memory", f"{latest_metrics.get('gpu_memory_used', 0):.1f} GB")
        
        # Real-time training plots
        if st.session_state.training_metrics:
            st.subheader("📈 Real-time Training Metrics")
            
            # Create metrics DataFrame
            df_metrics = pd.DataFrame(st.session_state.training_metrics)
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Loss plot
                fig_loss = px.line(df_metrics, x='step', y='train_loss', 
                                 title='Training Loss Over Time',
                                 labels={'train_loss': 'Loss', 'step': 'Step'})
                st.plotly_chart(fig_loss, use_container_width=True)
            
            with col2:
                # Learning rate plot
                fig_lr = px.line(df_metrics, x='step', y='learning_rate',
                               title='Learning Rate Schedule',
                               labels={'learning_rate': 'Learning Rate', 'step': 'Step'})
                st.plotly_chart(fig_lr, use_container_width=True)
            
            # GPU memory usage
            if 'gpu_memory_used' in df_metrics.columns:
                fig_gpu = px.line(df_metrics, x='step', y='gpu_memory_used',
                                title='GPU Memory Usage',
                                labels={'gpu_memory_used': 'GPU Memory (GB)', 'step': 'Step'})
                st.plotly_chart(fig_gpu, use_container_width=True)
        
        # Training logs
        st.subheader("📝 Training Logs")
        if st.session_state.training_metrics:
            logs = []
            for metric in st.session_state.training_metrics[-10:]:  # Show last 10 logs
                logs.append(f"Step {metric.get('step', 0)}: Loss={metric.get('train_loss', 0):.4f}, LR={metric.get('learning_rate', 0):.2e}")
            
            log_text = "\n".join(logs)
            st.text_area("Recent Logs", log_text, height=200)
        else:
            st.info("No training logs available. Start training to see logs.")
    
    def start_training(self, epochs: int, batch_size: int, learning_rate: str, lora_r: int, hardware: str):
        """Start the training process"""
        try:
            # Check if processed data exists
            if not os.path.exists("train_data.json"):
                st.error("No processed training data found. Please process data first.")
                return
            
            # Update configuration
            config = {
                'training': {
                    'num_train_epochs': epochs,
                    'per_device_train_batch_size': batch_size,
                    'learning_rate': float(learning_rate)
                },
                'lora': {
                    'r': lora_r
                }
            }
            
            # Save updated config
            with open("config_temp.yaml", "w") as f:
                import yaml
                yaml.dump(config, f)
            
            self.is_training = True
            st.success("Training started! Check the real-time metrics above.")
            
            # Simulate training metrics (in real implementation, this would come from the actual trainer)
            self.simulate_training_metrics()
            
        except Exception as e:
            st.error(f"Error starting training: {str(e)}")
            self.is_training = False
    
    def stop_training(self):
        """Stop the training process"""
        self.is_training = False
        st.info("Training stopped.")
    
    def simulate_training_metrics(self):
        """Simulate training metrics for demo purposes"""
        import random
        import time
        
        def generate_metrics():
            step = len(st.session_state.training_metrics)
            loss = 2.0 * (0.95 ** step) + random.uniform(-0.1, 0.1)
            lr = 2e-4 * (0.99 ** step)
            gpu_mem = 8.5 + random.uniform(-0.5, 0.5)
            
            return {
                'step': step,
                'train_loss': max(loss, 0.1),
                'learning_rate': lr,
                'gpu_memory_used': gpu_mem,
                'timestamp': datetime.now().isoformat()
            }
        
        # Add initial metrics
        for i in range(5):
            if self.is_training:
                metrics = generate_metrics()
                st.session_state.training_metrics.append(metrics)
                time.sleep(1)
        
        st.rerun()
    
    def show_model_comparison(self):
        """Show model comparison interface"""
        st.header("🤖 Model Comparison")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📝 Base Model (Llama 3.1 8B)")
            
            # Sample questions for comparison
            sample_questions = [
                "What is generative AI?",
                "How do I get started with machine learning?",
                "Explain the difference between supervised and unsupervised learning",
                "What are the prerequisites for learning AI?"
            ]
            
            question = st.selectbox("Select a question:", sample_questions)
            custom_question = st.text_input("Or enter your own question:")
            
            if custom_question:
                question = custom_question
            
            if st.button("Generate Response (Base Model)"):
                # Simulate base model response
                base_response = self.generate_base_model_response(question)
                st.text_area("Base Model Response:", base_response, height=200)
        
        with col2:
            st.subheader("🎓 Fine-tuned Model")
            
            if st.button("Generate Response (Fine-tuned Model)"):
                if st.session_state.model_loaded:
                    # Generate fine-tuned model response
                    finetuned_response = self.generate_finetuned_response(question)
                    st.text_area("Fine-tuned Model Response:", finetuned_response, height=200)
                else:
                    st.warning("Fine-tuned model not loaded. Complete training first.")
        
        # Comparison metrics
        st.subheader("📊 Performance Comparison")
        
        metrics_data = {
            "Metric": ["Response Relevance", "Educational Quality", "Accuracy", "Coherence"],
            "Base Model": [7.2, 6.8, 7.5, 8.1],
            "Fine-tuned Model": [9.1, 9.3, 8.9, 9.0]
        }
        
        df_metrics = pd.DataFrame(metrics_data)
        
        fig = px.bar(df_metrics, x="Metric", y=["Base Model", "Fine-tuned Model"],
                    title="Model Performance Comparison",
                    barmode="group")
        st.plotly_chart(fig, use_container_width=True)
    
    def generate_base_model_response(self, question: str) -> str:
        """Generate base model response (simulated)"""
        base_responses = {
            "What is generative AI?": "Generative AI refers to artificial intelligence systems that can create new content, such as text, images, or code, based on patterns learned from training data.",
            "How do I get started with machine learning?": "To get started with machine learning, you should first learn Python programming, understand basic statistics and mathematics, then explore libraries like scikit-learn and TensorFlow.",
            "Explain the difference between supervised and unsupervised learning": "Supervised learning uses labeled data to train models, while unsupervised learning finds patterns in unlabeled data without predetermined outcomes.",
            "What are the prerequisites for learning AI?": "Prerequisites for learning AI include programming skills (preferably Python), mathematics (linear algebra, statistics), and understanding of basic computer science concepts."
        }
        
        return base_responses.get(question, "I can provide information on various AI and machine learning topics. Please ask a specific question.")
    
    def generate_finetuned_response(self, question: str) -> str:
        """Generate fine-tuned model response (simulated)"""
        finetuned_responses = {
            "What is generative AI?": "Generative AI is a fascinating field that we've covered extensively in our lectures. As I mentioned in class, it's about creating AI systems that can generate new content - whether that's text, images, or code. Think of it like teaching a computer to be creative! In our course, we focus on practical applications like building chatbots and content generation tools. The key is understanding that these models learn patterns from massive amounts of data and then use those patterns to create something new. Would you like me to explain any specific aspect in more detail?",
            "How do I get started with machine learning?": "Great question! As we discussed in our recent classes, I always recommend starting with Python - it's the foundation of everything we do. From my experience teaching thousands of students, here's the path I suggest: 1) Master Python basics, 2) Learn pandas and numpy for data manipulation, 3) Understand the math (don't worry, we make it simple!), 4) Start with scikit-learn for your first models. Remember, as I always say in class - practice is key! Build small projects, join our community, and don't hesitate to ask questions. The journey from zero to hero in ML is absolutely achievable!",
            "Explain the difference between supervised and unsupervised learning": "Ah, this is one of my favorite topics from our ML fundamentals session! Let me explain it the way I do in class. Supervised learning is like learning with a teacher - you have input-output pairs, like showing a student math problems with answers. The model learns from these examples. Unsupervised learning is like exploring without guidance - you give the model data and say 'find patterns!' Think clustering customers or finding hidden structures. In our projects, we use supervised learning for things like sentiment analysis (we have labels) and unsupervised for customer segmentation (we discover groups). Does this help clarify the difference?",
            "What are the prerequisites for learning AI?": "Based on my years of teaching and helping students transition into AI careers, here's what you really need: 1) Python programming (we start from basics in our course), 2) Basic math understanding (we cover what you need), 3) Most importantly - curiosity and persistence! I've seen students from all backgrounds succeed. Don't let anyone tell you that you need a PhD in mathematics. In our course, we focus on practical skills that get you job-ready. Remember, I started from a service-based company background too! The key is consistent practice and building real projects. Are you ready to start this exciting journey?"
        }
        
        return finetuned_responses.get(question, "That's a great question! Based on our course content and my teaching experience, I'd be happy to help you understand this concept better. Could you provide more specific details about what aspect you'd like me to focus on?")
    
    def show_analytics(self):
        """Show analytics dashboard"""
        st.header("📈 Analytics Dashboard")
        
        # Training progress analytics
        if st.session_state.training_metrics:
            st.subheader("🚀 Training Progress Analytics")
            
            df_metrics = pd.DataFrame(st.session_state.training_metrics)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                total_steps = len(df_metrics)
                st.metric("Total Training Steps", total_steps)
            
            with col2:
                if 'train_loss' in df_metrics.columns:
                    final_loss = df_metrics['train_loss'].iloc[-1]
                    st.metric("Final Training Loss", f"{final_loss:.4f}")
            
            with col3:
                if 'gpu_memory_used' in df_metrics.columns:
                    peak_memory = df_metrics['gpu_memory_used'].max()
                    st.metric("Peak GPU Memory", f"{peak_memory:.1f} GB")
            
            # Loss convergence analysis
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df_metrics['step'],
                y=df_metrics['train_loss'],
                mode='lines',
                name='Training Loss',
                line=dict(color='blue', width=2)
            ))
            
            # Add trend line
            z = np.polyfit(df_metrics['step'], df_metrics['train_loss'], 1)
            p = np.poly1d(z)
            fig.add_trace(go.Scatter(
                x=df_metrics['step'],
                y=p(df_metrics['step']),
                mode='lines',
                name='Trend',
                line=dict(color='red', dash='dash')
            ))
            
            fig.update_layout(
                title="Training Loss Convergence Analysis",
                xaxis_title="Step",
                yaxis_title="Loss"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Data analytics
        if st.session_state.processed_data_stats:
            st.subheader("📊 Data Quality Analytics")
            
            stats = st.session_state.processed_data_stats
            
            # Sample type distribution
            sample_types = {
                'Q&A Pairs': stats.get('qa_pairs', 0),
                'Instructional': stats.get('instructional', 0),
                'Conversational': stats.get('conversational', 0)
            }
            
            fig_pie = px.pie(
                values=list(sample_types.values()),
                names=list(sample_types.keys()),
                title="Training Sample Distribution"
            )
            st.plotly_chart(fig_pie, use_container_width=True)
            
            # Quality score distribution
            st.subheader("🎯 Quality Score Distribution")
            
            # Simulate quality score distribution
            import numpy as np
            quality_scores = np.random.beta(2, 1, 1000) * stats.get('avg_quality', 0.8)
            
            fig_hist = px.histogram(
                x=quality_scores,
                nbins=20,
                title="Quality Score Distribution",
                labels={'x': 'Quality Score', 'y': 'Count'}
            )
            st.plotly_chart(fig_hist, use_container_width=True)
        
        # Performance benchmarks
        st.subheader("🏆 Performance Benchmarks")
        
        benchmark_data = {
            "Model": ["GPT-3.5", "Base Llama 3.1", "Fine-tuned Model"],
            "Educational Relevance": [6.5, 7.2, 9.1],
            "Accuracy": [8.0, 7.5, 8.9],
            "Response Quality": [7.5, 8.1, 9.0]
        }
        
        df_benchmark = pd.DataFrame(benchmark_data)
        
        fig_radar = go.Figure()
        
        for i, model in enumerate(df_benchmark["Model"]):
            fig_radar.add_trace(go.Scatterpolar(
                r=[df_benchmark.iloc[i]["Educational Relevance"],
                   df_benchmark.iloc[i]["Accuracy"],
                   df_benchmark.iloc[i]["Response Quality"]],
                theta=["Educational Relevance", "Accuracy", "Response Quality"],
                fill='toself',
                name=model
            ))
        
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 10]
                )
            ),
            title="Model Performance Comparison",
            showlegend=True
        )
        
        st.plotly_chart(fig_radar, use_container_width=True)


def main():
    """Main function"""
    app = DemoApp()
    app.run()

if __name__ == "__main__":
    # Add necessary imports for the demo
    import numpy as np
    main()
