#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import random
import json
from datasets import DatasetDict, Dataset

# Từ điển cơ bản
# QUANTITIES = ["1", "2", "3", "100", "200", "500",'150','120','5','300']
QUANTITIES = ["15", "20", "30", "1000", "210", "500",'400','170','50','3500']

UNITS = ["g", "gram", "kg", "ml", "muỗng", "thìa", "bó", "củ",'tép','quả','chai','lon','gói','miếng','túi','viên','cây','bát','chén','lít','hộp','tá']
INGREDIENTS = ["gà", "thịt bò", "cà rốt", "hành lá", "tỏi", "rau muống", "dầu ăn", "muối",'thịt gà', 'thịt heo',
               'mực', 'bạch tuộc', 'nấm hương', 'nấm rơm', 'nấm mèo', 'hành tây', 'ớt chuông', 'dầu hào',
               'nước mắm', 'đường', 'bột ngọt', 'tiêu', 'gừng', 'sả', 'lá chanh', 'chanh', 'quất', 'nước cốt dừa',
               'bơ', 'phô mai', 'sữa tươi', 'sữa đặc', 'bánh mì', 'bún', 'phở', 'mì tôm', 'mì ống', 'gạo', 'đậu phụ', 'cải xanh',
               'cải thảo', 'su hào', 'bí đỏ', 'bí xanh', 'khoai tây', 'khoai lang', 'ngô', 'đậu xanh', 'đậu đen', 'đậu đỏ','đậu nành',
               'hạt nêm', 'tương ớt', 'tương cà', 'xì dầu', 'giấm', 'mật ong', 'dưa leo', 'cà chua', 'dưa hấu','cá hồi', 'cá basa', 'cá ngừ', 'cá trích'
               ,'cá', 'tôm', 'cua', 'ghẹ', 'ốc', 'hến', 'ngao','rau cải cúc', 'rau mồng tơi', 'rau ngót', 'rau dền','rau bí','măng tây','măng','bắp cải','su su','củ đậu','củ cải trắng','củ cải đỏ'
               ,'rau mồng tơi', 'rau ngót', 'rau dền','bột mì', 'bột gạo', 'bột năng', 'bột bắp','bột cà ri', 'bột nghệ', 'bột quế', 'bột ca cao',
               'hạt điều', 'hạt bí', 'hạt hướng dương', 'hạt chia', 'hạt óc chó', 'hạnh nhân','đậu phộng','lạc','trứng gà','trứng vịt','trứng cút',
               'nước hầm xương','hành khô','tỏi khô', 'ớt bột', 'lá húng quế', 'lá ngò', 'ngò gai', 'ngò rí', 'rau mùi', 'rau thơm', 'rau răm','lá bạc hà','lá tía tô',
               ]

label2id = {
    "O": 0,
    "B-INGREDIENT": 1, "I-INGREDIENT": 2,
    "B-QUANTITY": 3, "I-QUANTITY": 4,
    "B-UNIT": 5, "I-UNIT": 6
}

def bio_tag(tokens, label_type):
    tags = []
    for i, t in enumerate(tokens):
        if i == 0:
            tags.append(f"B-{label_type}")
        else:
            tags.append(f"I-{label_type}")
    return tags

def create_sample():
    quantity = random.choice(QUANTITIES)
    unit = random.choice(UNITS)
    ingredient = random.choice(INGREDIENTS)

    tokens, labels = [], []

    # số lượng
    q_tokens = [quantity]
    tokens.extend(q_tokens)
    labels.extend(bio_tag(q_tokens, "QUANTITY"))

    # đơn vị
    u_tokens = [unit]
    tokens.extend(u_tokens)
    labels.extend(bio_tag(u_tokens, "UNIT"))

    # nguyên liệu
    i_tokens = ingredient.split()
    tokens.extend(i_tokens)
    labels.extend(bio_tag(i_tokens, "INGREDIENT"))

    return tokens, [label2id[l] for l in labels]

def generate_dataset(n_samples=2000, train_ratio=0.8):
    train_tokens, train_labels = [], []
    val_tokens, val_labels = [], []

    for _ in range(n_samples):
        tokens, labels = create_sample()
        if random.random() < train_ratio:
            train_tokens.append(tokens)
            train_labels.append(labels)
        else:
            val_tokens.append(tokens)
            val_labels.append(labels)

    dataset = DatasetDict({
        "train": Dataset.from_dict({"tokens": train_tokens, "ner_tags": train_labels}),
        "validation": Dataset.from_dict({"tokens": val_tokens, "ner_tags": val_labels}),
    })
    return dataset
if __name__ == "__main__":
    dataset = generate_dataset(n_samples=4000)

    # Lưu ra dạng HuggingFace binary (khuyên dùng)
    dataset.save_to_disk("dataset")   # sau này load_from_disk("dataset")
    print("✅ Dataset đã tạo xong và lưu ở folder 'dataset'")

