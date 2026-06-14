import json
from datasets import load_dataset

print("Mulai mengunduh dataset CoNLL-2003...")

# 1. Tarik dataset menggunakan nama repository yang baru (eriktks/conll2003)
dataset = load_dataset("eriktks/conll2003")
small_dataset = dataset['train'].select(range(1500))

# 2. Ekstrak teks dan label aslinya
data_to_save = []
for item in small_dataset:
    data_to_save.append({
        "tokens": item["tokens"],
        "ner_tags": item["ner_tags"]
    })

# 3. Simpan ke file JSON lokal
with open("dataset_conll_1500.json", "w") as f:
    json.dump(data_to_save, f)

print(f"Selesai! {len(small_dataset)} baris data berhasil disimpan ke 'dataset_conll_1500.json'")