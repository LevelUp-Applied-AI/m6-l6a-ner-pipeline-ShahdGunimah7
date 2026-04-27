"""
Module 6 Week A — Lab: NER Pipeline

Build and compare Named Entity Recognition pipelines using spaCy
and Hugging Face on climate-related text data.

Run: python ner_pipeline.py
"""

import pandas as pd
import numpy as np
import spacy
import unicodedata
from transformers import pipeline as hf_pipeline


def load_data(filepath="data/climate_articles.csv"):
    return pd.read_csv(filepath)


def explore_data(df):
    word_counts = df["text"].fillna("").apply(lambda x: len(str(x).split()))

    return {
        "shape": df.shape,
        "lang_counts": df["language"].value_counts().to_dict(),
        "category_counts": df["category"].value_counts().to_dict(),
        "text_length_stats": {
            "mean": word_counts.mean(),
            "min": word_counts.min(),
            "max": word_counts.max(),
        },
    }


def preprocess_text(text, nlp):
    text = unicodedata.normalize("NFC", str(text))
    doc = nlp(text)

    tokens = [
        token.lemma_.lower()
        for token in doc
        if not token.is_punct and not token.is_space
    ]

    return tokens


def extract_spacy_entities(df, nlp):
    rows = []

    english_df = df[df["language"] == "en"]

    for _, row in english_df.iterrows():
        text_id = row["id"]
        text = row["text"]

        doc = nlp(str(text))

        for ent in doc.ents:
            rows.append({
                "text_id": text_id,
                "entity_text": ent.text,
                "entity_label": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char,
            })

    return pd.DataFrame(rows)


def extract_hf_entities(df, ner_pipeline):
    rows = []

    english_df = df[df["language"] == "en"]

    for _, row in english_df.iterrows():
        text_id = row["id"]
        text = str(row["text"])

        entities = ner_pipeline(text)

        current_entity = None

        for ent in entities:
            word = ent["word"]
            label = ent["entity"]
            start = ent["start"]
            end = ent["end"]

            # remove B-/I-
            label_clean = label.split("-")[-1]

            # merge subwords
            if word.startswith("##") and current_entity:
                current_entity["entity_text"] += word[2:]
                current_entity["end_char"] = end
            else:
                if current_entity:
                    rows.append(current_entity)

                current_entity = {
                    "text_id": text_id,
                    "entity_text": word,
                    "entity_label": label_clean,
                    "start_char": start,
                    "end_char": end,
                }

        if current_entity:
            rows.append(current_entity)

    return pd.DataFrame(rows)


def compare_ner_outputs(spacy_df, hf_df):
    spacy_counts = spacy_df["entity_label"].value_counts().to_dict()
    hf_counts = hf_df["entity_label"].value_counts().to_dict()

    spacy_set = set(zip(spacy_df["text_id"], spacy_df["entity_text"]))
    hf_set = set(zip(hf_df["text_id"], hf_df["entity_text"]))

    both = spacy_set & hf_set
    spacy_only = spacy_set - hf_set
    hf_only = hf_set - spacy_set

    return {
        "spacy_counts": spacy_counts,
        "hf_counts": hf_counts,
        "total_spacy": len(spacy_df),
        "total_hf": len(hf_df),
        "both": both,
        "spacy_only": spacy_only,
        "hf_only": hf_only,
    }


def evaluate_ner(predicted_df, gold_df):
    predicted_set = set(
        zip(
            predicted_df["text_id"],
            predicted_df["entity_text"],
            predicted_df["entity_label"],
        )
    )

    gold_set = set(
        zip(
            gold_df["text_id"],
            gold_df["entity_text"],
            gold_df["entity_label"],
        )
    )

    tp = len(predicted_set & gold_set)
    fp = len(predicted_set - gold_set)
    fn = len(gold_set - predicted_set)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


if __name__ == "__main__":
    nlp = spacy.load("en_core_web_sm")
    hf_ner = hf_pipeline("ner", model="dslim/bert-base-NER")

    df = load_data()

    summary = explore_data(df)
    print(f"Shape: {summary['shape']}")
    print(f"Languages: {summary['lang_counts']}")
    print(f"Categories: {summary['category_counts']}")
    print(f"Text length (words): {summary['text_length_stats']}")

    sample_row = df[df["language"] == "en"].iloc[0]
    sample_tokens = preprocess_text(sample_row["text"], nlp)
    print(f"\nSample tokens: {sample_tokens[:10]}")

    spacy_entities = extract_spacy_entities(df, nlp)
    print(f"\nspaCy entities: {len(spacy_entities)}")

    hf_entities = extract_hf_entities(df, hf_ner)
    print(f"HF entities: {len(hf_entities)}")

    comparison = compare_ner_outputs(spacy_entities, hf_entities)
    print(f"\nOverlap: {len(comparison['both'])}")
    print(f"spaCy only: {len(comparison['spacy_only'])}")
    print(f"HF only: {len(comparison['hf_only'])}")

    gold = pd.read_csv("data/gold_entities.csv")

    spacy_metrics = evaluate_ner(spacy_entities, gold)
    hf_metrics = evaluate_ner(hf_entities, gold)

    print(f"\nspaCy evaluation: {spacy_metrics}")
    print(f"HF evaluation: {hf_metrics}")