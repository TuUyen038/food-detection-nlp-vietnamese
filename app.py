#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForTokenClassification
import re
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------- Config ----------
MODEL_DIR = "ner_cooking_model"
PORT = 8000

app = FastAPI(title="Recipe NER Inference")

# ---------- Load model & tokenizer (manual approach) ----------
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    logger.info(f"Model loaded successfully on {device}")
except Exception as e:
    logger.error(f"Error loading model: {e}")
    raise

id2label = {0:"O", 1:"B-INGREDIENT", 2:"I-INGREDIENT", 3:"B-QUANTITY", 4:"I-QUANTITY", 5:"B-UNIT", 6:"I-UNIT"}

# Preprocessing
_RE_NUM_UNIT = re.compile(r"(\d+)([A-Za-zÀ-ỹ%]+)", flags=re.UNICODE)

def normalize_numbers_units(text: str) -> str:
    prev = None
    out = text
    for _ in range(3):
        prev = out
        out = _RE_NUM_UNIT.sub(r"\1 \2", out)
        if out == prev:
            break
    return out

# ---------- Manual NER prediction (match training logic) ----------
def predict_ner(text: str):
    """
    Predict NER với cùng tokenization logic như training
    """
    try:
        # Normalize text
        text = normalize_numbers_units(text)
        
        # Split by spaces (giống như training data)
        original_tokens = text.split()
        
        if not original_tokens:
            return []
        
        # Tokenize từng word riêng (giống training)
        all_subtokens = []
        token_to_subtoken_map = []
        
        for i, token in enumerate(original_tokens):
            subtokens = tokenizer.tokenize(str(token))
            if not subtokens:  # Skip empty
                continue
            all_subtokens.extend(subtokens)
            token_to_subtoken_map.extend([i] * len(subtokens))
        
        if not all_subtokens:
            return []
        
        # Add special tokens
        input_tokens = [tokenizer.cls_token] + all_subtokens + [tokenizer.sep_token]
        input_ids = tokenizer.convert_tokens_to_ids(input_tokens)
        
        # Create attention mask
        attention_mask = [1] * len(input_ids)
        
        # Convert to tensors
        input_ids = torch.tensor([input_ids]).to(device)
        attention_mask = torch.tensor([attention_mask]).to(device)
        
        # Predict
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            predictions = torch.argmax(outputs.logits, dim=-1)
            scores = torch.softmax(outputs.logits, dim=-1)
        
        # Convert to CPU and numpy
        predictions = predictions.cpu().numpy()[0][1:-1]  # Remove CLS/SEP
        scores = scores.cpu().numpy()[0][1:-1]  # Remove CLS/SEP
        
        # Aggregate by original tokens
        results = []
        current_token_idx = -1
        current_pred = None
        current_score = 0.0
        
        for i, (pred_id, score_dist) in enumerate(zip(predictions, scores)):
            if i < len(token_to_subtoken_map):
                token_idx = token_to_subtoken_map[i]
                
                # New token
                if token_idx != current_token_idx:
                    if current_token_idx >= 0 and current_pred is not None:  # Save previous
                        results.append({
                            "word": original_tokens[current_token_idx],
                            "entity": id2label.get(int(current_pred), "O"),
                            "score": float(current_score)
                        })
                    
                    current_token_idx = token_idx
                    current_pred = int(pred_id)
                    current_score = float(score_dist[pred_id])
                else:
                    # Same token, take max confidence
                    if float(score_dist[pred_id]) > current_score:
                        current_pred = int(pred_id)
                        current_score = float(score_dist[pred_id])
        
        # Add last token
        if current_token_idx >= 0 and current_pred is not None:
            results.append({
                "word": original_tokens[current_token_idx],
                "entity": id2label.get(int(current_pred), "O"),
                "score": float(current_score)
            })
        
        return results
        
    except Exception as e:
        logger.error(f"Error in predict_ner: {e}")
        logger.error(f"Text: {text}")
        raise e

# ---------- Extract entities ----------
def extract_entities(ner_results):
    entities = []
    current = {"ingredient": "", "quantity": "", "unit": "", "score": 0.0}

    def append_current():
        if any([current["ingredient"], current["quantity"], current["unit"]]):
            entities.append(current.copy())

    for ent in ner_results:
        token = ent["word"]
        label = ent["entity"]
        score = float(ent.get("score", 0.0))

        if label.endswith("QUANTITY") or label == "B-QUANTITY":
            append_current()
            current = {"ingredient": "", "quantity": token, "unit": "", "score": score}
        elif label.endswith("UNIT") or label == "B-UNIT":
            if current["unit"]:
                current["unit"] = f"{current['unit']} {token}".strip()
            else:
                current["unit"] = token
            current["score"] = max(current["score"], score)
        elif label.endswith("INGREDIENT") or "INGREDIENT" in label:
            if current["ingredient"]:
                current["ingredient"] = f"{current['ingredient']} {token}".strip()
            else:
                current["ingredient"] = token
            current["score"] = max(current["score"], score)
        else:  # "O" or other
            append_current()
            current = {"ingredient": "", "quantity": "", "unit": "", "score": 0.0}

    append_current()
    return entities

# ---------- API models ----------
class RecipeRequest(BaseModel):
    text: str

# ---------- Endpoints ----------
@app.post("/analyze/")
def analyze_recipe(request: RecipeRequest):
    """
    Manual NER prediction -> structured output
    """
    try:
        text = request.text or ""
        
        # 2. Tiền xử lý: loại bỏ dấu câu
        text = re.sub(r"[,\.;]", "", text)
        # 3. Chuẩn hóa số + đơn vị
        text = normalize_numbers_units(text)
        
        raw = predict_ner(text)
        structured = extract_entities(raw)
        return {"text": text, "ingredients": structured}
    except Exception as e:
        logger.error(f"Error in analyze_recipe: {e}")
        return {"error": str(e), "text": text, "ingredients": []}

@app.post("/debug/")
def debug_pipeline(request: RecipeRequest):
    """
    Debug raw NER output
    """
    try:
        text = request.text or ""
        raw = predict_ner(text)
        return {"text": text, "raw": raw}
    except Exception as e:
        logger.error(f"Error in debug_pipeline: {e}")
        return {"error": str(e), "text": text, "raw": []}

# ---------- Test endpoint ----------
@app.get("/test/")
def test_examples():
    """
    Test với một số examples
    """
    test_cases = [
        "2 g thịt lợn",
        "dùng khoảng 3 g thịt heo",
        "100 gram thịt bò",
        "khoảng 50g thịt gà"
    ]
    
    results = []
    for text in test_cases:
        try:
            raw = predict_ner(text)
            structured = extract_entities(raw)
            results.append({
                "input": text,
                "raw": raw,
                "structured": structured
            })
        except Exception as e:
            logger.error(f"Error processing {text}: {e}")
            results.append({
                "input": text,
                "error": str(e),
                "raw": [],
                "structured": []
            })
    
    return {"test_results": results}

@app.get("/")
def root():
    """
    Health check endpoint
    """
    return {"message": "Recipe NER API is running", "status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    print("Fixed inference server!")
    print("Endpoints:")
    print("  GET  /           - Health check")
    print("  GET  /test/      - Test examples") 
    print("  POST /debug/     - Debug raw output")
    print("  POST /analyze/   - Structured analysis")
    print(f"\nStarting server on port {PORT}...")
    uvicorn.run(app, host="0.0.0.0", port=PORT)