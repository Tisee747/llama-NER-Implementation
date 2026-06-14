import pandas as pd
import json

print("Converting JSON to CSV...")

# 1. Baca file dataset.json lu
with open("dataset.json", "r") as f:
    data = json.load(f)

# 2. Rangkai token jadi kalimat utuh biar rapi di Excel
csv_data = []
for item in data:
    csv_data.append({
        "text": " ".join(item["tokens"]),
        "ner_tags": str(item["ner_tags"])
    })

# 3. Ubah ke CSV dan simpan
df = pd.DataFrame(csv_data)
df.to_csv("dataset.csv", index=False)

print("Done! File 'dataset.csv' is ready for your lecturer.")