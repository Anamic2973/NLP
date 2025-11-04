# Multilingual Code-Switched Sentiment Analysis

Analyze sentiment in multilingual, code-switched text (e.g., Hinglish) using transformer models like XLM-R. Includes Streamlit UI, training scripts, and fairness utilities.

## Features
- XLM-R/mBERT-based sentiment model
- Works on code-switched inputs common in Indian social media
- Streamlit UI for quick analysis
- Training script with class-imbalance handling
- Fairness metrics across language groups using Fairlearn

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the UI
```bash
streamlit run app/streamlit_app.py
```
Environment variable `SENTIMENT_MODEL` can override the model path/name. Defaults to `cardiffnlp/twitter-xlm-roberta-base-sentiment`.

## Training
The generic trainer fine-tunes a multilingual model on a Hugging Face dataset.
```bash
python ml/train.py \
  --model_name xlm-roberta-base \
  --dataset tweet_eval:sentiment \
  --text_column text \
  --label_column label \
  --output_dir models/xlm-r-sentiment \
  --epochs 3 --batch_size 16 --learning_rate 2e-5
```
Then run the UI with:
```bash
SENTIMENT_MODEL=models/xlm-r-sentiment streamlit run app/streamlit_app.py
```

## Fairness/Bias Metrics
Use `ml/fairness.py` to compute disparities across groups (e.g., language tags per example). Example sketch:
```python
from ml.fairness import group_fairness_metrics
metrics = group_fairness_metrics(y_true, y_pred, sensitive_features=langs)
print(metrics)
```

## Notes
- XLM-R handles many Indic languages and code-switching reasonably well.
- For production, consider exporting to TorchScript/ONNX and serving via FastAPI.
- To target specific Indian code-switch datasets, replace `--dataset` with a suitable HF dataset and adjust columns.


