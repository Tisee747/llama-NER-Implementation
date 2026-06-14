import json
from datasets import load_dataset

print("Downloading dataset CoNLL-2003...")

# 1. Import dataset
dataset = load_dataset("eriktks/conll2003")
small_dataset = dataset['train'].select(range(1500))

# 2. Extract text and label
data_to_save = []
for item in small_dataset:
    data_to_save.append({
        "tokens": item["tokens"],
        "ner_tags": item["ner_tags"]
    })

# 3. Save to JSON
with open("dataset_conll_1500.json", "w") as f:
    json.dump(data_to_save, f)

print(f"Download complete! {len(small_dataset)} rows of data successfully saved to 'dataset_conll_1500.json'")