from typing import Dict, List
import os
import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class SentimentModel:
    def __init__(self, model_name_or_path: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path)
        self.model.eval()
        self.id2label = self.model.config.id2label or {0: "negative", 1: "neutral", 2: "positive"}
        # Optional custom mapping saved during training
        mapping_path = os.path.join(model_name_or_path, "id2label.json")
        if os.path.exists(mapping_path):
            with open(mapping_path) as f:
                data = json.load(f)
                self.id2label = {int(k): v for k, v in data.items()}

    def predict(self, text: str) -> Dict:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(device)
        with torch.no_grad():
            inputs = self.tokenizer(
                text, return_tensors="pt", truncation=True, max_length=256, padding=True
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = self.model(**inputs)
            logits = outputs.logits.squeeze(0).detach().cpu()
            probs = torch.softmax(logits, dim=-1).tolist()
        label_probs = [
            {"label": self.id2label.get(i, str(i)), "score": float(p)} for i, p in enumerate(probs)
        ]
        label_probs = sorted(label_probs, key=lambda x: x["score"], reverse=True)
        return {
            "top_label": label_probs[0]["label"],
            "top_score": label_probs[0]["score"],
            "all": label_probs,
        }


