import os
import sys

import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity


try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


MODEL_NAME = "bert-base-multilingual-cased"
DATA_PATH = "data/climate_articles.csv"
OUTPUT_DIR = "outputs"
HEATMAP_PATH = os.path.join(OUTPUT_DIR, "cross_lingual_similarity_heatmap.png")


def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


def shorten(text, max_chars=40):
    text = str(text).replace("\n", " ").strip()
    return text[:max_chars]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    en = df[df["language"] == "en"].head(10).copy()
    ar = df[df["language"] == "ar"].head(10).copy()

    if len(en) < 10 or len(ar) < 10:
        raise ValueError("Need at least 10 English and 10 Arabic texts.")

    texts = list(en["text"]) + list(ar["text"])

    labels = (
        [f"EN {i + 1}: {shorten(t)}" for i, t in enumerate(en["text"])]
        + [f"AR {i + 1}: {shorten(t)}" for i, t in enumerate(ar["text"])]
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.eval()

    embeddings = []

    with torch.no_grad():
        for text in texts:
            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=256,
            )

            outputs = model(**inputs)
            pooled = mean_pool(outputs.last_hidden_state, inputs["attention_mask"])
            embeddings.append(pooled.squeeze().numpy())

    sim_matrix = cosine_similarity(embeddings)

    plt.figure(figsize=(18, 16))
    sns.heatmap(
        sim_matrix,
        xticklabels=labels,
        yticklabels=labels,
        cmap="viridis",
        vmin=0,
        vmax=1,
        annot=False,
    )

    plt.title("Cross-Lingual Similarity: English and Arabic Climate Texts")
    plt.xticks(fontsize=7, rotation=90)
    plt.yticks(fontsize=7)
    plt.tight_layout()
    plt.savefig(HEATMAP_PATH, dpi=300)
    plt.close()

    print(f"\nSaved heatmap to: {HEATMAP_PATH}")

    print("\n=== English vs Arabic Similarities ===")

    cross_scores = []

    for i in range(10):
        for j in range(10):
            score = sim_matrix[i, 10 + j]
            cross_scores.append(score)
            print(f"EN{i + 1} vs AR{j + 1}: {score:.4f}")

    avg_cross = sum(cross_scores) / len(cross_scores)

    print("\nAverage cross-lingual similarity:")
    print(f"{avg_cross:.4f}")

    print("\n=== Highest English vs Arabic Pairs ===")

    ranked_pairs = []

    for i in range(10):
        for j in range(10):
            ranked_pairs.append(
                (
                    sim_matrix[i, 10 + j],
                    f"EN{i + 1}",
                    shorten(en.iloc[i]["text"], 80),
                    f"AR{j + 1}",
                    shorten(ar.iloc[j]["text"], 80),
                )
            )

    ranked_pairs.sort(reverse=True, key=lambda x: x[0])

    for score, en_id, en_text, ar_id, ar_text in ranked_pairs[:10]:
        print(f"{en_id} vs {ar_id}: {score:.4f}")
        print(f"  EN: {en_text}")
        print(f"  AR: {ar_text}")
        print()

    print("Done.")


if __name__ == "__main__":
    main()