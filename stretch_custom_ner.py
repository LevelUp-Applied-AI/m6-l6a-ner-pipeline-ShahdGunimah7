from pathlib import Path
import pandas as pd
import spacy


STANDARD_LABELS = {
    "ORG", "GPE", "DATE", "LAW", "MONEY",
    "PERSON", "QUANTITY", "LOC", "EVENT", "WORK_OF_ART"
}

CUSTOM_LABELS = {
    "CLIMATE_EVENT", "POLICY", "REPORT", "THRESHOLD", "AGREEMENT"
}


CUSTOM_PATTERNS = [
    {"label": "CLIMATE_EVENT", "pattern": "COP28"},
    {"label": "CLIMATE_EVENT", "pattern": "COP27"},
    {"label": "CLIMATE_EVENT", "pattern": "COP26"},

    {"label": "AGREEMENT", "pattern": "Paris Agreement"},
    {"label": "AGREEMENT", "pattern": "Kyoto Protocol"},

    {"label": "REPORT", "pattern": "IPCC AR6"},
    {"label": "REPORT", "pattern": "Sixth Assessment Report"},

    {"label": "POLICY", "pattern": "Nationally Determined Contributions"},
    {"label": "POLICY", "pattern": "NDCs"},
    {"label": "POLICY", "pattern": "carbon pricing"},
    {"label": "POLICY", "pattern": "net zero"},
    {"label": "POLICY", "pattern": "net-zero target"},

    {"label": "THRESHOLD", "pattern": "2 C target"},
    {"label": "THRESHOLD", "pattern": "1.5 C target"},
    {"label": "THRESHOLD", "pattern": "1.5 C pathway"},

    {
        "label": "THRESHOLD",
        "pattern": [
            {"LIKE_NUM": True},
            {"LOWER": "c"},
            {"LOWER": {"IN": ["target", "limit", "threshold", "pathway"]}},
        ],
    },
]


def load_records():
    path = Path("data/climate_articles.csv")

    df = pd.read_csv(path)
    print("Columns:", df.columns.tolist())

    records = [
        {"text_id": row["id"], "text": str(row["text"])}
        for _, row in df.iterrows()
    ]

    return records


def load_gold():
    path = Path("data/gold_entities.csv")

    if not path.exists():
        return None

    gold = pd.read_csv(path)
    print("Gold columns:", gold.columns.tolist())
    return gold


def make_pipeline(position=None):
    nlp = spacy.load("en_core_web_sm")

    if position:
        if position == "before":
            ruler = nlp.add_pipe("entity_ruler", before="ner")
        else:
            ruler = nlp.add_pipe("entity_ruler", after="ner")

        ruler.add_patterns(CUSTOM_PATTERNS)

    return nlp


def extract(nlp, records):
    rows = []

    texts = [r["text"] for r in records]
    ids = [r["text_id"] for r in records]

    for text_id, doc in zip(ids, nlp.pipe(texts)):
        for ent in doc.ents:
            rows.append({
                "text_id": text_id,
                "entity": ent.text,
                "label": ent.label_,
                "start": ent.start_char,
                "end": ent.end_char,
            })

    return pd.DataFrame(rows)


def summarize(df, name):
    print("\n====================")
    print(name)
    print("====================")

    print("Total:", len(df))

    if df.empty:
        return

    print("\nBy label:")
    print(df["label"].value_counts())

    print("\nTop entities:")
    top = df["entity"].value_counts().head(10)

    for e, c in top.items():
        safe = str(e).encode("ascii", errors="ignore").decode()
        print(safe, ":", c)


def evaluate(pred_df, gold_df):
    if gold_df is None:
        return None

    gold = gold_df[gold_df["entity_label"].isin(STANDARD_LABELS)]
    pred = pred_df[pred_df["label"].isin(STANDARD_LABELS)]

    gold_set = set(
        (str(r["text_id"]), int(r["start_char"]), int(r["end_char"]), r["entity_label"])
        for _, r in gold.iterrows()
    )

    pred_set = set(
        (str(r["text_id"]), int(r["start"]), int(r["end"]), r["label"])
        for _, r in pred.iterrows()
    )

    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)

    p = tp / (tp + fp) if tp + fp else 0
    r = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * p * r / (p + r) if p + r else 0

    return tp, fp, fn, p, r, f1


def save_outputs(base_df, before_df, after_df):
    out = Path("outputs")
    out.mkdir(exist_ok=True)

    base_df.to_csv(out / "base_entities.csv", index=False)
    before_df.to_csv(out / "entities_ruler_before_ner.csv", index=False)
    after_df.to_csv(out / "entities_ruler_after_ner.csv", index=False)

    rows = []

    for name, df in [("base", base_df), ("before", before_df), ("after", after_df)]:
        counts = df["label"].value_counts().to_dict()
        row = {"pipeline": name, "total": len(df)}

        for label in STANDARD_LABELS | CUSTOM_LABELS:
            row[label] = counts.get(label, 0)

        rows.append(row)

    comp = pd.DataFrame(rows)
    comp.to_csv(out / "comparison_summary.csv", index=False)

    print("\nCOMPARISON SUMMARY")
    print(comp.to_string(index=False))


def main():
    records = load_records()
    gold = load_gold()

    base = make_pipeline()
    before = make_pipeline("before")
    after = make_pipeline("after")

    base_df = extract(base, records)
    before_df = extract(before, records)
    after_df = extract(after, records)

    summarize(base_df, "BASE")
    summarize(before_df, "BEFORE")
    summarize(after_df, "AFTER")

    save_outputs(base_df, before_df, after_df)

    print("\nEVALUATION")

    for name, df in [("BASE", base_df), ("BEFORE", before_df), ("AFTER", after_df)]:
        res = evaluate(df, gold)
        if res:
            tp, fp, fn, p, r, f1 = res
            print("\n", name)
            print("TP:", tp, "FP:", fp, "FN:", fn)
            print("Precision:", round(p, 3))
            print("Recall:", round(r, 3))
            print("F1:", round(f1, 3))


if __name__ == "__main__":
    main()