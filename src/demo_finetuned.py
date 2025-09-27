import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import json
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
BASE_MODEL_NAME = "microsoft/DialoGPT-small"
FINE_TUNED_DIR = "fine_tuned_model"
DATA_DIR = "processed_data"

@st.cache_resource
def load_base_model():
    """Load the base model"""
    try:
        logger.info(f"Loading base model: {BASE_MODEL_NAME}")
        
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_NAME,
            torch_dtype=torch.float32,
            device_map="cpu"
        )
        
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        
        logger.info("Base model loaded successfully!")
        return model, tokenizer
        
    except Exception as e:
        logger.error(f"Error loading base model: {e}")
        st.error(f"Failed to load base model: {e}")
        return None, None

@st.cache_resource
def load_finetuned_model():
    """Load the fine-tuned model if it exists"""
    try:
        if not os.path.exists(FINE_TUNED_DIR):
            logger.warning("Fine-tuned model directory not found")
            return None, None
            
        logger.info(f"Loading fine-tuned model from {FINE_TUNED_DIR}")
        
        # Load base model first
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_NAME,
            torch_dtype=torch.float32,
            device_map="cpu"
        )
        
        # Load fine-tuned adapter
        model = PeftModel.from_pretrained(base_model, FINE_TUNED_DIR)
        model = model.merge_and_unload()  # Merge LoRA layers
        
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(FINE_TUNED_DIR)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        
        logger.info("Fine-tuned model loaded successfully!")
        return model, tokenizer
        
    except Exception as e:
        logger.error(f"Error loading fine-tuned model: {e}")
        st.warning(f"Could not load fine-tuned model: {e}")
        return None, None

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

def load_sample_data():
    """Load sample data for demonstration"""
    try:
        train_file = os.path.join(DATA_DIR, "train_data.json")
        with open(train_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data[:5]  # Return first 5 samples
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        return []

def main():
    st.set_page_config(
        page_title="Fine-tuned vs Base Model Comparison",
        page_icon="🤖",
        layout="wide"
    )
    
    st.title("🤖 Fine-tuned vs Base Model Comparison")
    st.markdown("""
    Compare responses from the base model vs. your fine-tuned model on educational content!
    
    **How it works:**
    1. **Base Model**: Original pre-trained model (generic responses)
    2. **Fine-tuned Model**: Model trained on your lecture data (domain-specific responses)
    """)
    
    # Check if fine-tuned model exists
    has_finetuned = os.path.exists(FINE_TUNED_DIR)
    
    if has_finetuned:
        st.success("✅ Fine-tuned model found! You can compare both models.")
    else:
        st.warning("⚠️ No fine-tuned model found. Run fine-tuning first to see the difference!")
    
    # Load models
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🔧 Loading Models...")
        with st.spinner("Loading base model..."):
            base_model, base_tokenizer = load_base_model()
        
        if base_model and base_tokenizer:
            st.success("✅ Base model loaded")
        else:
            st.error("❌ Base model failed to load")
            return
    
    with col2:
        if has_finetuned:
            with st.spinner("Loading fine-tuned model..."):
                finetuned_model, finetuned_tokenizer = load_finetuned_model()
            
            if finetuned_model and finetuned_tokenizer:
                st.success("✅ Fine-tuned model loaded")
            else:
                st.warning("⚠️ Fine-tuned model failed to load")
                has_finetuned = False
        else:
            st.info("No fine-tuned model to load")
    
    # Load sample data
    sample_data = load_sample_data()
    if not sample_data:
        st.error("Failed to load sample data.")
        return
    
    # Display sample data
    st.subheader("📊 Sample Training Data")
    with st.expander("View Sample Data"):
        for i, sample in enumerate(sample_data):
            st.write(f"**Sample {i+1}:**")
            st.write(f"**Instruction:** {sample['instruction']}")
            st.write(f"**Expected Output:** {sample['output'][:150]}...")
            st.write("---")
    
    # Interactive testing
    st.subheader("🧪 Model Testing")
    
    # Test input
    test_prompt = st.text_input(
        "Enter a test question:",
        value="What is machine learning?",
        help="Ask a question to test both models"
    )
    
    if st.button("🚀 Test Both Models"):
        if not test_prompt:
            st.warning("Please enter a test question.")
            return
        
        # Format prompt
        formatted_prompt = f"Instruction: {test_prompt}\nResponse:"
        
        # Generate responses
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🤖 Base Model Response")
            with st.spinner("Generating base model response..."):
                base_response = generate_response(base_model, base_tokenizer, formatted_prompt)
                st.write(f"**Question:** {test_prompt}")
                st.write(f"**Response:** {base_response}")
        
        with col2:
            if has_finetuned and finetuned_model and finetuned_tokenizer:
                st.subheader("🎯 Fine-tuned Model Response")
                with st.spinner("Generating fine-tuned response..."):
                    finetuned_response = generate_response(finetuned_model, finetuned_tokenizer, formatted_prompt)
                    st.write(f"**Question:** {test_prompt}")
                    st.write(f"**Response:** {finetuned_response}")
                
                # Compare responses
                st.subheader("📊 Comparison")
                if base_response and finetuned_response:
                    st.write("**Base Model:** Generic, pre-trained knowledge")
                    st.write("**Fine-tuned Model:** Specialized for your lecture content")
            else:
                st.subheader("🎯 Fine-tuned Model Response")
                st.warning("No fine-tuned model available")
    
    # Sidebar controls
    st.sidebar.header("🎛️ Controls")
    
    # Model status
    st.sidebar.subheader("Model Status")
    st.sidebar.info(f"**Base Model:** ✅ Loaded")
    if has_finetuned:
        st.sidebar.success(f"**Fine-tuned Model:** ✅ Available")
    else:
        st.sidebar.warning(f"**Fine-tuned Model:** ❌ Not found")
    
    # Sample questions
    st.sidebar.subheader("💡 Sample Questions")
    sample_questions = [
        "What is machine learning?",
        "Explain neural networks",
        "How does AI work?",
        "What is deep learning?",
        "Explain transformers in AI"
    ]
    
    for question in sample_questions:
        if st.sidebar.button(question, key=f"sample_{question}"):
            st.session_state.test_question = question
            st.rerun()
    
    # Fine-tuning instructions
    if not has_finetuned:
        st.sidebar.subheader("🔧 Create Fine-tuned Model")
        st.sidebar.markdown("""
        To create a fine-tuned model:
        
        1. Run the fine-tuning script:
        ```bash
        python src/finetune_working.py
        ```
        
        2. Wait for training to complete
        3. Refresh this page to test it!
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    **Note:** The fine-tuned model will give responses more relevant to your lecture content,
    while the base model gives generic AI responses.
    """)

if __name__ == "__main__":
    main()
