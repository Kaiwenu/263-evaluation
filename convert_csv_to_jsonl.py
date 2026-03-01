import pandas as pd
import json

CSV_PATH = r"C:\Users\kaich\Downloads\results.xlsx - Sheet1.csv"
OUTPUT_PATH = "examples.jsonl"

df = pd.read_csv(CSV_PATH)

# Rename columns based on your actual structure
df = df.rename(columns={
    "standard": "standard_title",
    "Unnamed: 2": "standard_rationale",
    "RAG-5G": "pred_title",
    "Unnamed: 4": "pred_rationale",
})

# Drop the first row if it contains subheaders like "Title", "Rationale"
df = df[df["Bug ID"].notna()].copy()

df["Bug ID"] = df["Bug ID"].astype(str).str.strip()

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    for _, row in df.iterrows():
        example = {
            "id": row["Bug ID"],
            "bug_description": "",  # Fill if you have description column
            "ground_truth": {
                "title": str(row.get("standard_title", "")).strip(),
                "rationale": str(row.get("standard_rationale", "")).strip(),
            },
            "predictions": {
                "title": str(row.get("pred_title", "")).strip(),
                "rationale": str(row.get("pred_rationale", "")).strip(),
            }
        }

        f.write(json.dumps(example, ensure_ascii=False) + "\n")

print(f"Conversion complete: {OUTPUT_PATH}")
print(f"Total examples: {len(df)}")