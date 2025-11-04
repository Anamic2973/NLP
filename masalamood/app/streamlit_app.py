import os
import json
from typing import Dict, List, Optional, Tuple

import streamlit as st
import pandas as pd
try:
    from langdetect import detect_langs  # type: ignore
except Exception:  # pragma: no cover
    detect_langs = None  # gracefully degrade if langdetect missing
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


@st.cache_resource(show_spinner=False)
def load_model(model_name_or_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path)
    model.eval()
    return tokenizer, model


def _softmax_probs(logits, temperature: float) -> List[float]:
    if temperature <= 0:
        temperature = 1.0
    probs = torch.softmax(logits / temperature, dim=-1).tolist()
    return probs


def predict_sentiment(
    tokenizer: AutoTokenizer,
    model: AutoModelForSequenceClassification,
    text: str,
    temperature: float = 1.0,
    secondary_model: Optional[Tuple[AutoTokenizer, AutoModelForSequenceClassification]] = None,
    neutral_floor: float = 0.0,
    margin_neutral: float = 0.0,
) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    with torch.no_grad():
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=256,
            padding=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = model(**inputs)
        logits = outputs.logits.squeeze(0).detach().cpu()
        probs = _softmax_probs(logits, temperature)

        # Optional ensemble averaging with a secondary model
        if secondary_model is not None:
            tok2, mod2 = secondary_model
            inputs2 = tok2(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=256,
                padding=True,
            )
            inputs2 = {k: v.to(device) for k, v in inputs2.items()}
            outputs2 = mod2(**inputs2)
            logits2 = outputs2.logits.squeeze(0).detach().cpu()
            probs2 = _softmax_probs(logits2, temperature)
            probs = [(p1 + p2) / 2.0 for p1, p2 in zip(probs, probs2)]

    labels = model.config.id2label
    if not labels:
        # Default to 3-class sentiment if labels are missing
        labels = {0: "negative", 1: "neutral", 2: "positive"}

    label_probs = [
        {"label": labels[i] if i in labels else str(i), "score": float(p)}
        for i, p in enumerate(probs)
    ]
    label_probs = sorted(label_probs, key=lambda x: x["score"], reverse=True)
    top_label = label_probs[0]["label"]
    top_score = float(label_probs[0]["score"])

    # Neutrality controls: enforce neutral if below floor or margin small
    if neutral_floor > 0.0 and top_score < neutral_floor:
        top_label = "neutral"
    elif margin_neutral > 0.0 and len(label_probs) >= 2:
        if (top_score - float(label_probs[1]["score"])) < margin_neutral:
            top_label = "neutral"

    return {"top_label": top_label, "top_score": top_score, "all": label_probs}


def detect_languages(text: str) -> List[Dict[str, float]]:
    if detect_langs is None:
        return []
    try:
        langs = detect_langs(text)
        return [{"lang": l.lang, "prob": l.prob} for l in langs]
    except Exception:
        return []


def render_sidebar():
    st.sidebar.title("Settings")
    default_model = os.environ.get(
        "SENTIMENT_MODEL", "cardiffnlp/twitter-xlm-roberta-base-sentiment"
    )
    model_name = st.sidebar.text_input("Model", value=default_model)
    second_model_name = st.sidebar.text_input(
        "Secondary model (optional, for ensembling)", value=""
    )
    st.sidebar.caption(
        "XLM-R based models work best for multilingual and code-switched inputs."
    )
    temperature = st.sidebar.slider(
        "Probability temperature (calibration)", min_value=0.5, max_value=3.0, value=1.0, step=0.1
    )
    neutral_floor = st.sidebar.slider(
        "Neutral floor (set neutral if max prob below)", min_value=0.0, max_value=0.9, value=0.0, step=0.05
    )
    margin_neutral = st.sidebar.slider(
        "Neutral margin (set neutral if top-2 diff <)", min_value=0.0, max_value=0.9, value=0.0, step=0.05
    )
    normalize = st.sidebar.checkbox("Normalize Hinglish slang", value=True)
    return (
        model_name,
        second_model_name.strip() or None,
        float(temperature),
        float(neutral_floor),
        float(margin_neutral),
        bool(normalize),
    )


def normalize_hinglish(text: str) -> str:
    # Minimal normalizer for common slang/variants; extend as needed
    replacements = {
        "yaar": "friend",
        "bhai": "brother",
        "bahut": "very",
        "bohot": "very",
        "acha": "good",
        "accha": "good",
        "bura": "bad",
        "mast": "awesome",
        "faltu": "useless",
        "bakwas": "nonsense",
        "jhakas": "awesome",
        "thik": "okay",
        "theek": "okay",
        "kya": "what",
        "nah": "no",
        "nai": "no",
        "nahi": "no",
        "haan": "yes",
        "haanji": "yes",
        "paisa": "money",
        "pyaar": "love",
    }
    words = text.split()
    norm = [replacements.get(w.lower(), w) for w in words]
    return " ".join(norm)


def main():
    st.set_page_config(
        page_title="Multilingual Sentiment (Code-Switching)",
        page_icon="🌍",
        layout="centered",
    )

    st.title("🌍 Multilingual Sentiment Analysis (Code-Switching)")
    st.write(
        "Analyze sentiment in texts mixing languages (e.g., Hinglish). Powered by XLM-R."
    )

    model_name, second_model_name, temperature, neutral_floor, margin_neutral, do_normalize = render_sidebar()
    with st.spinner("Loading model..."):
        tokenizer, model = load_model(model_name)
        secondary = None
        if second_model_name:
            try:
                tok2, mod2 = load_model(second_model_name)
                secondary = (tok2, mod2)
            except Exception as e:
                st.sidebar.warning(f"Failed to load secondary model: {e}")

    sample = st.text_area(
        "Enter text (supports English + Indian languages, code-switching):",
        value="Yaar kal ka match bahut awesome tha! Loved it.",
        height=150,
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        run = st.button("Analyze", type="primary")
    with col2:
        clear = st.button("Clear")
    if clear:
        st.experimental_rerun()

    if run and sample.strip():
        preprocessed = normalize_hinglish(sample) if do_normalize else sample
        langs = detect_languages(sample)
        if langs:
            st.subheader("Detected languages")
            st.write(
                [{"language": l["lang"], "probability": round(l["prob"], 3)} for l in langs]
            )

        results = predict_sentiment(
            tokenizer,
            model,
            preprocessed,
            temperature=temperature,
            secondary_model=secondary,
            neutral_floor=neutral_floor,
            margin_neutral=margin_neutral,
        )
        st.subheader("Sentiment")
        top_label = str(results["top_label"]).lower()
        top_score = float(results["top_score"])
        # Arrow/color logic: positive -> green/up; negative -> red/down; neutral -> no arrow/color
        if top_label == "positive":
            delta_val = f"+{top_score:.2f}"
            delta_color = "normal"  # positive is green/up
        elif top_label == "negative":
            delta_val = f"-{top_score:.2f}"
            delta_color = "normal"  # negative shows red/down
        else:
            delta_val = f"{0.00:.2f}"
            delta_color = "off"  # neutral: no arrow/color

        st.metric(
            label="Prediction",
            value=top_label.capitalize(),
            delta=delta_val,
            delta_color=delta_color,
        )

        st.write("Confidence by class:")
        st.bar_chart({r["label"].capitalize(): r["score"] for r in results["all"]})

        with st.expander("Raw output"):
            st.code(json.dumps(results, indent=2))

    st.markdown("---")
    st.subheader("Batch analysis (CSV)")
    uploaded = st.file_uploader("Upload CSV with a 'text' column", type=["csv"])
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            if "text" not in df.columns:
                st.error("CSV must include a 'text' column.")
            else:
                out_rows = []
                for t in df["text"].astype(str).tolist():
                    pre_t = normalize_hinglish(t) if do_normalize else t
                    res = predict_sentiment(
                        tokenizer,
                        model,
                        pre_t,
                        temperature=temperature,
                        secondary_model=secondary,
                        neutral_floor=neutral_floor,
                        margin_neutral=margin_neutral,
                    )
                    out_rows.append(
                        {
                            "text": t,
                            "prediction": res["top_label"],
                            "confidence": res["top_score"],
                            **{f"p_{r['label']}": r["score"] for r in res["all"]},
                        }
                    )
                out_df = pd.DataFrame(out_rows)
                st.dataframe(out_df.head(50))
                st.download_button(
                    "Download results CSV",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="sentiment_results.csv",
                    mime="text/csv",
                )
        except Exception as e:
            st.error(f"Failed to process CSV: {e}")

    st.markdown("---")
    if "history" not in st.session_state:
        st.session_state["history"] = []
    if run and sample.strip():
        st.session_state["history"].append(
            {
                "input": sample,
                "normalized": preprocessed if do_normalize else sample,
                "result": results,
            }
        )
    with st.expander("Session history"):
        for i, item in enumerate(reversed(st.session_state["history"])):
            st.write(f"Example {len(st.session_state['history']) - i}")
            st.write(item["input"])
            st.write(item["result"])

    st.caption(
        "Fairness note: Use the fairness utilities to audit performance across language groups."
    )


if __name__ == "__main__":
    main()


