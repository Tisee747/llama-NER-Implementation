import pandas as pd
import json

print("Converting JSON to CSV...")

# 1. Read the JSON file
with open("dataset.json", "r") as f:
    data = json.load(f)

# 2. Arrange data
csv_data = []
for item in data:
    csv_data.append({
        "text": " ".join(item["tokens"]),
        "ner_tags": str(item["ner_tags"])
    })

# 3. Convert to CSV and save
df = pd.DataFrame(csv_data)
df.to_csv("dataset.csv", index=False)

print("Done! File 'dataset.csv' is ready")