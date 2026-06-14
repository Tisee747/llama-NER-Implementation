import streamlit as st
import requests
import json
import re
import os
from dotenv import load_dotenv

# 1. Load Environment Variables (API Key)
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# 2. Function to interact with Groq API (Llama-3 Model)
def fetch_ner_from_llm(input_text):
    """
    Sends the input text to the Groq API and instructs the model 
    to perform Named Entity Recognition based on the GPT-NER paper approach.
    """
    url = "https://api.groq.com/openai/v1/chat/completions"
    
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    
    # Prompt formulation based on GPT-NER methodology dengan Few-Shot Example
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
    
    # FORMAT PAYLOAD YANG DIREVISI KHUSUS UNTUK GROQ
    payload = {
        "model": "llama-3.1-8b-instant", 
        "messages": [
            {
                "role": "system",
                "content": "You are a helpful assistant that strictly follows instructions."
            },
            {
                "role": "user",
                "content": prompt_instruction
            }
        ],
        "temperature": 0.0,
        "max_tokens": 1024 
    }
    
    try:
        response = requests.post(url, headers=headers, json=payload)
        
        # Tambahan baris ini biar kita tau persis pesannya apa kalau masih error 400
        if response.status_code != 200:
             return f"API Error Detail: {response.text}"
             
        response.raise_for_status() 
        return response.json()['choices'][0]['message']['content'].strip()
    except Exception as error:
        return f"API Error: {str(error)}"

# 3. Regular Expression Function to Extract Tagged Entities
def extract_tagged_entities(tagged_text):
    """
    Extracts entities and their labels formatted as @@Entity##LABEL.
    """
    # Regex baru untuk nangkep Nama Entitas dan Labelnya sekaligus
    extracted_entities = re.findall(r'@@(.*?)##([A-Z]+)', tagged_text)
    
    # Ubah formatnya jadi JSON list of dictionary biar gampang dibaca
    formatted_list = [{"entity": ent.strip(), "label": lbl} for ent, lbl in extracted_entities]
    return formatted_list

# 4. Streamlit User Interface Construction
st.set_page_config(page_title="GPT-NER Implementation", page_icon="🔍", layout="centered")

st.title("Named Entity Recognition via Prompting")
st.markdown("An implementation of the **GPT-NER approach** utilizing the **Groq Llama-3 API** and **Regex Extraction**.")

st.divider()

# User Input Section
user_input_text = st.text_area(
    "Enter English Text for Entity Extraction:", 
    height=150, 
    placeholder="Example: Barack Obama was born in Hawaii and previously served as the President of the United States."
)

# Execution Trigger
if st.button("Run NER Extraction", type="primary"):
    if not user_input_text.strip():
        st.warning("Input text cannot be empty. Please provide a valid sentence.")
    else:
        with st.spinner("Processing text through Groq LLM API..."):
            
            # Step A: Retrieve tagged output from LLM
            llm_tagged_output = fetch_ner_from_llm(user_input_text)
            
            st.subheader("1. Raw Output from LLM (Tagged Format)")
            st.code(llm_tagged_output, language="text")
            
            # Step B: Process the tagged output using Regex
            if "API Error:" not in llm_tagged_output:
                final_extracted_list = extract_tagged_entities(llm_tagged_output)
                
                st.subheader("2. Extracted Entities (JSON List)")
                st.json(final_extracted_list)
                
                if not final_extracted_list:
                    st.info("No named entities were found in the provided text.")