import json
import requests
import re
import time
import os
from dotenv import load_dotenv
from seqeval.metrics import classification_report

# ==========================================
# CONFIGURATION & CONSTANTS
# ==========================================

# 1. Load Environment Variables
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Define label mapping based on CoNLL-2003 dataset standards
CONLL_LABEL_MAPPING = ['O', 'B-PER', 'I-PER', 'B-ORG', 'I-ORG', 'B-LOC', 'I-LOC', 'B-MISC', 'I-MISC']

# ==========================================
# UTILITY FUNCTIONS
# ==========================================

def fetch_ner_tags_from_llm(input_text: str) -> str:
    """
    Sends a request to the Groq LLM API to perform Named Entity Recognition.
    Handles API rate limiting automatically.
    """
    api_url = "https://api.groq.com/openai/v1/chat/completions"
    request_headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    
    prompt_instruction = f"""
    You are a highly accurate Named Entity Recognition (NER) system. 
    Your task is to identify all entities in the text and classify them strictly into one of these 4 categories: PER (Person), ORG (Organization), LOC (Location), MISC (Miscellaneous).
    
    Instruction: 
    Enclose the EXACT entity words with '@@' at the beginning and '##' at the end, immediately followed by its exact category label.
    
    Example Input: Apple was founded by Steve Jobs in California.
    Example Output: @@Apple##ORG was founded by @@Steve Jobs##PER in @@California##LOC.
    
    DO NOT alter, add, or remove any other words. Return ONLY the fully tagged text.
    
    Text: {input_text}
    """
    
    payload = {
        "model": "llama-3.1-8b-instant",
        "messages": [{"role": "user", "content": prompt_instruction}],
        "temperature": 0.0,
        "max_tokens": 1024 
    }
    
    try:
        response = requests.post(api_url, headers=request_headers, json=payload)
        
        # Handle Rate Limiting (HTTP 429) gracefully
        if response.status_code == 429:
            print("[WARNING] API Rate Limit exceeded. Pausing execution for 10 seconds...")
            time.sleep(10)
            return fetch_ner_tags_from_llm(input_text) # Retry mechanism
            
        response.raise_for_status() 
        return response.json()['choices'][0]['message']['content'].strip()
    except Exception as error:
        print(f"[ERROR] API Request failed: {error}")
        return ""

def parse_tagged_entities(tagged_response: str) -> list:
    """
    Parses the LLM output using Regular Expressions to extract entities and their corresponding labels.
    """
    extracted_matches = re.findall(r'@@(.*?)##([A-Z]+)', tagged_response)
    return [{"entity": entity_name.strip(), "label": entity_label} for entity_name, entity_label in extracted_matches]

# ==========================================
# MAIN EVALUATION PIPELINE
# ==========================================

def run_evaluation():
    """
    Executes the evaluation pipeline on the entire dataset subset and calculates
    Precision, Recall, and F1-Score using seqeval.
    """
    print("[INFO] Initializing GPT-NER Evaluation Process...\n")
    
    dataset_filepath = "dataset_conll_1500.json" 
    
    try:
        # Added utf-8 encoding to prevent Windows charmap errors
        with open(dataset_filepath, "r", encoding="utf-8") as file:
            dataset = json.load(file)
    except FileNotFoundError:
        print(f"[ERROR] Dataset file '{dataset_filepath}' not found. Please verify the filename.")
        return

    # Extract total instances dynamically to ensure >1000 instances requirement is fully met
    total_instances = len(dataset)
    print(f"[INFO] Successfully loaded {total_instances} instances for evaluation.")

    all_ground_truth_tags = []
    all_predicted_tags = []

    for index, instance in enumerate(dataset):
        tokens = instance["tokens"]
        ground_truth_numeric = instance["ner_tags"]
        
        # Convert numerical ground truth labels to BIO format (e.g., 1 -> 'B-PER')
        ground_truth_bio = [CONLL_LABEL_MAPPING[tag] for tag in ground_truth_numeric]
        
        # Reconstruct the sentence for LLM processing
        input_sentence = " ".join(tokens)
        
        # Execute LLM Inference and Regex Parsing
        llm_output = fetch_ner_tags_from_llm(input_sentence)
        extracted_entities = parse_tagged_entities(llm_output)
        
        # Initialize predicted tags with 'O' (Outside) default tag
        predicted_bio_tags = ['O'] * len(tokens)
        tokens_lowercase = [token.lower() for token in tokens]
        
        # Token Alignment Algorithm
        for entity in extracted_entities:
            entity_words = entity['entity'].lower().split()
            entity_label = entity['label']
            
            # Validate label against CoNLL standard categories
            if entity_label not in ['PER', 'ORG', 'LOC', 'MISC']:
                continue
                
            # Search for entity position within the original token list
            for i in range(len(tokens_lowercase) - len(entity_words) + 1):
                if tokens_lowercase[i:i+len(entity_words)] == entity_words:
                    # Prevent overwriting if the token is already assigned an entity
                    if predicted_bio_tags[i] == 'O':
                        predicted_bio_tags[i] = f"B-{entity_label}"
                        for j in range(1, len(entity_words)):
                            if i + j < len(predicted_bio_tags):
                                predicted_bio_tags[i+j] = f"I-{entity_label}"
                    break # Proceed to the next extracted entity
                    
        all_ground_truth_tags.append(ground_truth_bio)
        all_predicted_tags.append(predicted_bio_tags)
        
        # Enforce optimized delay to comply with API rate limits
        time.sleep(1.5)
        print(f"[INFO] Processed instance {index + 1}/{total_instances} successfully.")

    # ------------------------------------------
    # METRICS CALCULATION
    # ------------------------------------------
    print("\n" + "="*60)
    print(" EVALUATION RESULTS: NAMED ENTITY RECOGNITION (GPT-NER)")
    print("="*60)
    
    evaluation_report = classification_report(all_ground_truth_tags, all_predicted_tags)
    print(evaluation_report)

    # Save results to an output file for presentation purposes
    output_filepath = "evaluation_results.txt"
    with open(output_filepath, "w", encoding="utf-8") as output_file:
        output_file.write("GPT-NER Evaluation Results:\n\n")
        output_file.write(evaluation_report)
        
    print(f"\n[SUCCESS] Evaluation report successfully saved to '{output_filepath}'.")

if __name__ == "__main__":
    run_evaluation()