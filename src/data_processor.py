"""
Advanced Data Preprocessing Pipeline for Educational Content Fine-tuning
Handles VTT transcripts and chat logs to create high-quality training data
"""

import os
import re
import json
import webvtt
import pandas as pd
from sklearn.model_selection import train_test_split
import logging
import yaml

logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s:%(message)s')

class DataProcessor:
    def __init__(self, config_path='config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Create processed_data directory
        self.output_dir = "processed_data"
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Set data file paths
        self.train_file = os.path.join(self.output_dir, "train_data.json")
        self.val_file = os.path.join(self.output_dir, "val_data.json")
        self.test_file = os.path.join(self.output_dir, "test_data.json")

    def clean_text(self, text):
        text = re.sub(r'\[.*?\]', '', text)  # Remove text in brackets (e.g., [Music])
        text = re.sub(r'\s+', ' ', text).strip() # Remove extra spaces
        return text

    def parse_vtt(self, vtt_file_path):
        captions = webvtt.read(vtt_file_path)
        transcript = []
        for caption in captions:
            text = self.clean_text(caption.text)
            if text:
                transcript.append({
                    'start': caption.start,
                    'end': caption.end,
                    'text': text
                })
        return transcript

    def parse_chat(self, chat_file_path):
        chat_data = []
        with open(chat_file_path, 'r', encoding='utf-8') as f:
            for line in f:
                match = re.match(r'(\d{2}:\d{2}:\d{2})\t(.*?):\t(.*)', line)
                if match:
                    timestamp, speaker, message = match.groups()
                    chat_data.append({
                        'timestamp': timestamp,
                        'speaker': speaker.strip(),
                        'message': self.clean_text(message)
                    })
        return chat_data

    def generate_qa_pairs(self, transcript, chat_data):
        qa_pairs = []
        # Simple heuristic: treat chat messages as questions and subsequent transcript as answers
        for chat_entry in chat_data:
            question = chat_entry['message']
            # Find relevant transcript segments after the chat message
            chat_time_seconds = sum(x * int(t) for x, t in zip([3600, 60, 1], chat_entry['timestamp'].split(':')))
            
            potential_answers = []
            for t_entry in transcript:
                t_start_seconds = sum(x * int(t) for x, t in zip([3600, 60, 1], t_entry['start'].split(':')))
                if t_start_seconds > chat_time_seconds and len(potential_answers) < 3:
                    potential_answers.append(t_entry['text'])
                elif len(potential_answers) >= 3:
                    break
            
            if potential_answers:
                answer = " ".join(potential_answers)
                qa_pairs.append({
                    "instruction": question,
                    "input": "",
                    "output": answer
                })
        return qa_pairs

    def generate_instructional_samples(self, transcript):
        instructional_samples = []
        # Create instructional prompts from lecture content
        for i in range(0, len(transcript) - 1, 5):
            if i + 1 < len(transcript):
                instruction = f"Explain the concept of '{transcript[i]['text'].split(' ')[0]}'"
                response = transcript[i+1]['text']
                instructional_samples.append({
                    "instruction": instruction,
                    "input": "",
                    "output": response
                })
        return instructional_samples

    def generate_conversational_samples(self, chat_data):
        conversational_samples = []
        # Create conversational turns from chat data
        for i in range(len(chat_data) - 1):
            user_message = chat_data[i]['message']
            assistant_response = chat_data[i+1]['message']
            conversational_samples.append({
                "instruction": user_message,
                "input": "",
                "output": assistant_response
            })
        return conversational_samples

    def process_lecture_data(self, vtt_file, chat_file):
        logging.info(f"Processing {vtt_file}")
        transcript = self.parse_vtt(os.path.join("data", vtt_file))
        chat_data = self.parse_chat(os.path.join("data", chat_file))

        qa_pairs = self.generate_qa_pairs(transcript, chat_data)
        instructional_samples = self.generate_instructional_samples(transcript)
        conversational_samples = self.generate_conversational_samples(chat_data)

        logging.info(f"Created {len(qa_pairs)} Q&A pairs, {len(instructional_samples)} instructional samples, {len(conversational_samples)} conversational samples")
        return qa_pairs + instructional_samples + conversational_samples

    def create_dataset(self):
        all_samples = []
        lecture_files = [f for f in os.listdir("data") if f.endswith('.vtt')]
        
        for vtt_file in lecture_files:
            chat_file = vtt_file.replace('.vtt', '.txt')
            if os.path.exists(os.path.join("data", chat_file)):
                samples = self.process_lecture_data(vtt_file, chat_file)
                all_samples.extend(samples)
            else:
                logging.warning(f"Chat file {chat_file} not found for {vtt_file}. Skipping chat processing for this lecture.")
                transcript = self.parse_vtt(os.path.join("data", vtt_file))
                instructional_samples = self.generate_instructional_samples(transcript)
                all_samples.extend(instructional_samples)

        # Filter for high-quality samples
        high_quality_samples = [s for s in all_samples if len(s['instruction']) > 10 and len(s['output']) > 20]
        logging.info(f"Total samples: {len(all_samples)}, High quality: {len(high_quality_samples)}")

        # Split into train, validation, test
        train_val_samples, test_samples = train_test_split(high_quality_samples, test_size=0.1, random_state=42)
        train_samples, val_samples = train_test_split(train_val_samples, test_size=0.1, random_state=42)

        # Save to processed_data directory
        with open(self.train_file, 'w', encoding='utf-8') as f:
            json.dump(train_samples, f, indent=2, ensure_ascii=False)
        with open(self.val_file, 'w', encoding='utf-8') as f:
            json.dump(val_samples, f, indent=2, ensure_ascii=False)
        with open(self.test_file, 'w', encoding='utf-8') as f:
            json.dump(test_samples, f, indent=2, ensure_ascii=False)

        logging.info("Data processing complete!")
        logging.info(f"Train samples: {len(train_samples)}")
        logging.info(f"Validation samples: {len(val_samples)}")
        logging.info(f"Test samples: {len(test_samples)}")

if __name__ == "__main__":
    processor = DataProcessor()
    processor.create_dataset()
