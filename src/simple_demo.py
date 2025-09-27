import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s:%(message)s')

class SimpleDemo:
    def __init__(self):
        # Use a small model for CPU testing
        self.model_name = "microsoft/DialoGPT-small"
        self.data_output_dir = "processed_data"
        self.train_file = os.path.join(self.data_output_dir, "train_data.json")
        
    def load_model_and_tokenizer(self):
        """Load a small model for testing"""
        logging.info(f"Loading model: {self.model_name}")
        
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,
                device_map="cpu"
            )
            
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = "right"
            
            logging.info("Model and tokenizer loaded successfully!")
            return True
            
        except Exception as e:
            logging.error(f"Error loading model: {e}")
            return False
    
    def load_sample_data(self):
        """Load a few samples from the processed data"""
        logging.info(f"Loading sample data from {self.train_file}")
        
        try:
            with open(self.train_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Take first 5 samples
            sample_data = data[:5]
            logging.info(f"Loaded {len(sample_data)} sample records")
            
            for i, sample in enumerate(sample_data):
                logging.info(f"Sample {i+1}:")
                logging.info(f"  Instruction: {sample['instruction'][:100]}...")
                logging.info(f"  Output: {sample['output'][:100]}...")
                logging.info("---")
            
            return sample_data
            
        except Exception as e:
            logging.error(f"Error loading data: {e}")
            return []
    
    def test_model_inference(self, sample_data):
        """Test basic model inference on sample data"""
        logging.info("Testing model inference...")
        
        if not sample_data:
            logging.warning("No sample data to test with")
            return
        
        # Test with first sample
        sample = sample_data[0]
        instruction = sample['instruction']
        
        # Create a simple prompt
        prompt = f"Instruction: {instruction}\nResponse:"
        
        try:
            # Tokenize input
            inputs = self.tokenizer(prompt, return_tensors="pt", max_length=128, truncation=True)
            
            # Generate response
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=50,
                    num_return_sequences=1,
                    do_sample=True,
                    top_k=50,
                    top_p=0.95,
                    temperature=0.7,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            
            # Decode response
            response = self.tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            
            logging.info("Model inference test successful!")
            logging.info(f"Input prompt: {prompt}")
            logging.info(f"Generated response: {response}")
            
        except Exception as e:
            logging.error(f"Error during inference: {e}")
    
    def run_demo(self):
        """Run the complete demo"""
        logging.info("Starting Simple Demo...")
        
        # Step 1: Load model
        if not self.load_model_and_tokenizer():
            logging.error("Failed to load model. Demo cannot continue.")
            return
        
        # Step 2: Load sample data
        sample_data = self.load_sample_data()
        if not sample_data:
            logging.error("Failed to load sample data. Demo cannot continue.")
            return
        
        # Step 3: Test model inference
        self.test_model_inference(sample_data)
        
        logging.info("Demo completed successfully!")

if __name__ == "__main__":
    demo = SimpleDemo()
    demo.run_demo()
