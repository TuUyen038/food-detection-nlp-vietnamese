#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import random
import json
from datasets import DatasetDict, Dataset

# ---------- Dictionaries ----------
QUANTITIES = ["1", "2", "3", "5", "10", "50", "100", "120", "150", "200", "300", "500"]
UNITS = ["g", "gram", "kg", "miếng", "túi", "lát"]
INGREDIENTS = ["thịt heo", "thịt lợn", "thịt bò", "thịt gà"]
PREFIXES = ["khoảng", "dùng", "nấu", "dùng khoảng", "khoảng chừng", "khoảng tầm", "khoảng cỡ", "khoảng độ", ""]

# ---------- Labels ----------
label2id = {
    "O": 0,
    "B-INGREDIENT": 1, "I-INGREDIENT": 2,
    "B-QUANTITY": 3, "I-QUANTITY": 4,
    "B-UNIT": 5, "I-UNIT": 6
}

id2label = {v: k for k, v in label2id.items()}

def bio_tag(tokens, label_type):
    """Gắn nhãn B/I cho token list"""
    return [f"B-{label_type}" if i == 0 else f"I-{label_type}" for i, t in enumerate(tokens)]

# ---------- Sample creation ----------
def create_sample():
    quantity = random.choice(QUANTITIES)
    unit = random.choice(UNITS)
    ingredient = random.choice(INGREDIENTS)
    prefix = random.choice(PREFIXES)
    
    tokens, labels = [], []
    
    # thêm prefix nếu có
    if prefix:
        prefix_tokens = prefix.split()
        tokens.extend(prefix_tokens)
        labels.extend(["O"] * len(prefix_tokens))
    
    # luôn tạo QUANTITY → UNIT → INGREDIENT
    q_tokens = [quantity]
    u_tokens = [unit] 
    i_tokens = ingredient.split()
    
    tokens += q_tokens + u_tokens + i_tokens
    labels += bio_tag(q_tokens, "QUANTITY") + bio_tag(u_tokens, "UNIT") + bio_tag(i_tokens, "INGREDIENT")
    
    return tokens, [label2id[l] for l in labels]

# ---------- Dataset generation ----------
def generate_dataset(n_samples=2000, train_ratio=0.8):
    train_tokens, train_labels = [], []
    val_tokens, val_labels = [], []
    train_json, val_json = [], []
    
    for _ in range(n_samples):  # Fixed: for _ in range(n_samples)
        tokens, labels = create_sample()
        sample_dict = {"tokens": tokens, "ner_tags": labels}
        
        if random.random() < train_ratio:
            train_tokens.append(tokens)
            train_labels.append(labels)
            train_json.append(sample_dict)
        else:
            val_tokens.append(tokens)
            val_labels.append(labels)
            val_json.append(sample_dict)
    
    # HuggingFace dataset
    dataset = DatasetDict({
        "train": Dataset.from_dict({"tokens": train_tokens, "ner_tags": train_labels}),
        "validation": Dataset.from_dict({"tokens": val_tokens, "ner_tags": val_labels})
    })
    
    # Lưu JSON để kiểm tra
    with open("dataset_train.json", "w", encoding="utf-8") as f:
        json.dump(train_json, f, ensure_ascii=False, indent=2)
    with open("dataset_val.json", "w", encoding="utf-8") as f:
        json.dump(val_json, f, ensure_ascii=False, indent=2)
    
    return dataset

if __name__ == "__main__":
    dataset = generate_dataset(n_samples=2000)
    dataset.save_to_disk("dataset")
    
    # In thống kê
    print("✅ Dataset tạo xong, lưu HuggingFace & JSON")
    print(f"Train samples: {len(dataset['train'])}")
    print(f"Validation samples: {len(dataset['validation'])}")
    
    # In vài ví dụ
    print("\n--- Ví dụ train samples ---")
    for i in range(3):
        tokens = dataset['train'][i]['tokens']
        labels = dataset['train'][i]['ner_tags']
        label_names = [id2label[l] for l in labels]
        print(f"Tokens: {tokens}")
        print(f"Labels: {label_names}")
        print()