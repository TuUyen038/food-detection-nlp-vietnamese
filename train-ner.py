import os, json, random, logging
from typing import List, Optional

import torch
from datasets import Dataset, DatasetDict, concatenate_datasets, load_from_disk
from transformers import (
    AutoTokenizer, AutoModelForTokenClassification,
    Trainer, TrainingArguments, DataCollatorForTokenClassification,
    EarlyStoppingCallback
)
import evaluate

import sys, transformers

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class IncrementalNERTrainer:
    def __init__(self, model_name="vinai/phobert-base", model_dir="ner_cooking_model", replay_size=200):
        self.model_name = model_name
        self.model_dir = model_dir
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Device: {self.device}")
        self.replay_size = replay_size

        self.id2label = {0:"O", 1:"B-INGREDIENT", 2:"I-INGREDIENT", 3:"B-QUANTITY", 4:"I-QUANTITY", 5:"B-UNIT", 6:"I-UNIT"}
        self.label2id = {v:k for k,v in self.id2label.items()}
        self.num_labels = len(self.id2label)

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)
        self.model = self._load_or_create_model()
        self.metric = evaluate.load("seqeval")
        self.replay_buffer = None  # replay buffer từ chunk trước

    def _load_or_create_model(self):
        if os.path.exists(self.model_dir) and os.path.exists(os.path.join(self.model_dir, "config.json")):
            logger.info("Loading existing model...")
            model = AutoModelForTokenClassification.from_pretrained(self.model_dir)
        else:
            logger.info("Creating new model...")
            model = AutoModelForTokenClassification.from_pretrained(
                self.model_name,
                num_labels=self.num_labels,
                id2label=self.id2label,
                label2id=self.label2id,
                ignore_mismatched_sizes=True
            )
            os.makedirs(self.model_dir, exist_ok=True)
        return model.to(self.device)

    def tokenize_align_labels(self, examples, max_len=512):
        input_ids_list, attention_mask_list, labels_list = [], [], []
        for tokens, labels in zip(examples["tokens"], examples["ner_tags"]):
            toks_out, labs_out = [], []
            for t,l in zip(tokens, labels):
                subtoks = self.tokenizer.tokenize(str(t))
                if not subtoks: continue
                toks_out.extend(subtoks)
                labs_out.extend([l]+[-100]*(len(subtoks)-1))
            toks_out = [self.tokenizer.cls_token]+toks_out+[self.tokenizer.sep_token]
            labs_out = [-100]+labs_out+[-100]
            if len(toks_out)>max_len:
                toks_out=toks_out[:max_len]; labs_out=labs_out[:max_len]
            input_ids_list.append(self.tokenizer.convert_tokens_to_ids(toks_out))
            attention_mask_list.append([1]*len(toks_out))
            labels_list.append(labs_out)
        return {"input_ids": input_ids_list, "attention_mask": attention_mask_list, "labels": labels_list}

    def compute_metrics(self, eval_pred):
        logits, labels = eval_pred
        preds = torch.argmax(torch.tensor(logits), dim=2).numpy()
        true_preds, true_labels = [], []
        for p,l in zip(preds, labels):
            tp, tl = [], []
            for pi, li in zip(p,l):
                if li!=-100: tp.append(self.id2label[pi]); tl.append(self.id2label[li])
            true_preds.append(tp); true_labels.append(tl)
        results = self.metric.compute(predictions=true_preds, references=true_labels)
        all_preds = [i for sub in true_preds for i in sub]
        all_labels = [i for sub in true_labels for i in sub]
        acc = sum(p==l for p,l in zip(all_preds, all_labels))/len(all_preds)
        return {"precision": results["overall_precision"], "recall": results["overall_recall"], "f1": results["overall_f1"], "accuracy": acc}

    def create_replay(self, dataset:DatasetDict):
        replay={}
        for split in ["train","validation"]:
            if split in dataset:
                n=min(self.replay_size, len(dataset[split]))
                replay[split]=dataset[split].select(random.sample(range(len(dataset[split])), n))
        return DatasetDict(replay) if replay else None

    def incremental_train(self, chunk:DatasetDict, chunk_name:str="chunk"):
        logger.info(f"Training {chunk_name}")
        train_ds = chunk["train"]
        val_ds = chunk.get("validation")

        if self.replay_buffer:
            train_ds = concatenate_datasets([train_ds, self.replay_buffer["train"]])
            if val_ds and "validation" in self.replay_buffer:
                val_ds = concatenate_datasets([val_ds, self.replay_buffer["validation"]])

        train_ds = train_ds.map(self.tokenize_align_labels, batched=True, remove_columns=train_ds.column_names)
        if val_ds: val_ds = val_ds.map(self.tokenize_align_labels, batched=True, remove_columns=val_ds.column_names)

        collator = DataCollatorForTokenClassification(self.tokenizer, padding=True, label_pad_token_id=-100)
        args = TrainingArguments(
            output_dir=self.model_dir,
            num_train_epochs=2,
            per_device_train_batch_size=4,
            per_device_eval_batch_size=8,
            gradient_accumulation_steps=8,
            learning_rate=2e-5,
            eval_strategy="steps",
            eval_steps=200,
            save_steps=200,
            logging_steps=50,
            save_total_limit=2,
            fp16=torch.cuda.is_available(),
            load_best_model_at_end=True if val_ds else False,
            metric_for_best_model="f1",
            greater_is_better=True,
            report_to=None
        )

        trainer = Trainer(
            model=self.model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            tokenizer=self.tokenizer,
            data_collator=collator,
            compute_metrics=self.compute_metrics if val_ds else None,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)] if val_ds else None
        )

        trainer.train()
        if val_ds:
            eval_res = trainer.evaluate()
            logger.info(f"Validation F1: {eval_res.get('eval_f1',0):.4f}")

        trainer.save_model(self.model_dir)
        self.tokenizer.save_pretrained(self.model_dir)

        # update replay buffer
        self.replay_buffer = self.create_replay(chunk)
        logger.info(f"Chunk {chunk_name} trained. Replay buffer updated.")

if __name__ == "__main__":
    chunk = load_from_disk("dataset")

    trainer = IncrementalNERTrainer()
    trainer.incremental_train(chunk, chunk_name="chunk1")
