import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load configuration
MODEL_NAME = "microsoft/DialoGPT-small"  # Small model for CPU testing
DATA_DIR = "processed_data"

@st.cache_resource
def load_model():
    """Load the model and tokenizer"""
    try:
        logger.info(f"Loading model: {MODEL_NAME}")
        
        # Load model for CPU
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            dtype=torch.float32,
            device_map="cpu"
        )
        
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        
        # Properly set up padding token to avoid attention mask warnings
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        tokenizer.padding_side = "right"
        
        logger.info("Model loaded successfully!")
        return model, tokenizer
        
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        st.error(f"Failed to load model: {e}")
        return None, None

def load_sample_data():
    """Load sample data for demonstration"""
    try:
        train_file = os.path.join(DATA_DIR, "train_data.json")
        with open(train_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data[:10]  # Return first 10 samples
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        return []

def generate_response(model, tokenizer, prompt, max_length=100):
    """Generate response using the model"""
    try:
        # Tokenize input
        inputs = tokenizer(prompt, return_tensors="pt", max_length=128, truncation=True)
        
        # Generate response
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_length,
                num_return_sequences=1,
                do_sample=True,
                top_k=50,
                top_p=0.95,
                temperature=0.7,
                pad_token_id=tokenizer.eos_token_id,
            )
        
        # Decode response
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        return response.strip()
        
    except Exception as e:
        logger.error(f"Error generating response: {e}")
        return f"Error: {e}"

def main():
    st.set_page_config(
        page_title="Educational AI Assistant Demo",
        page_icon="📚",
        layout="wide"
    )
    
    st.title("📚 Educational AI Assistant Demo")
    st.markdown("""
    This demo shows the fine-tuning pipeline for educational content.
    
    **Features:**
    - Loads a pre-trained language model
    - Demonstrates data processing capabilities
    - Shows model inference on educational content
    """)
    
    # Load model
    with st.spinner("Loading model..."):
        model, tokenizer = load_model()
    
    if model is None or tokenizer is None:
        st.error("Failed to load model. Please check the logs.")
        return
    
    st.success("✅ Model loaded successfully!")
    
    # Load sample data
    with st.spinner("Loading sample data..."):
        sample_data = load_sample_data()
    
    if not sample_data:
        st.error("Failed to load sample data.")
        return
    
    st.success(f"✅ Loaded {len(sample_data)} sample records")
    
    # Display sample data
    st.subheader("📊 Sample Training Data")
    with st.expander("View Sample Data"):
        for i, sample in enumerate(sample_data[:5]):
            st.write(f"**Sample {i+1}:**")
            st.write(f"**Instruction:** {sample['instruction']}")
            st.write(f"**Output:** {sample['output'][:200]}...")
            st.write("---")
    
    # Interactive chat interface
    st.subheader("💬 Interactive Chat")
    st.markdown("Ask questions and see how the model responds!")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask a question about the lectures..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Generating response..."):
                # Format prompt for the model
                formatted_prompt = f"Instruction: {prompt}\nResponse:"
                response = generate_response(model, tokenizer, formatted_prompt)
                
                if response.startswith("Error:"):
                    st.error(response)
                else:
                    st.markdown(response)
        
        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": response})
    
    # Sidebar with controls
    st.sidebar.header("🎛️ Demo Controls")
    
    # Model information
    st.sidebar.subheader("Model Info")
    st.sidebar.info(f"**Model:** {MODEL_NAME}")
    st.sidebar.info(f"**Device:** CPU")
    st.sidebar.info(f"**Data Samples:** {len(sample_data)}")
    
    # Clear chat button
    if st.sidebar.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()
    
    # Sample questions
    st.sidebar.subheader("💡 Sample Questions")
    sample_questions = [
        "What is machine learning?",
        "Explain the concept of AI",
        "How do neural networks work?",
        "What is deep learning?",
        "Explain transformers in AI"
    ]
    
    for question in sample_questions:
        if st.sidebar.button(question, key=question):
            # Simulate user input
            st.session_state.messages.append({"role": "user", "content": question})
            st.rerun()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    **Note:** This is a demonstration of the fine-tuning pipeline. 
    The model responses are generated using the base pre-trained model, not a fine-tuned version.
    """)

if __name__ == "__main__":
    main()
