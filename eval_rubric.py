import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import google.generativeai as genai
from tqdm import tqdm


# =========================
# EDIT THESE ONLY
# =========================
INPUT_JSONL = "examples.jsonl"
RUBRIC_FILE = "rubric.txt"          # your rubric text file
TOTAL_POINTS = 10

OUT_CSV = "results/rubric.csv"
OUT_JSONL = "results/rubric.jsonl"  # optional detailed outputs

MODEL_NAME = "gemini-2.5-flash"
FIELDS = ["title", "rationale"]     # grade both; or ["rationale"] only
# =========================


# -----------------------------
# Gemini Setup
# -----------------------------
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))


def safe_str(x: Any) -> str:
    if x is None:
        return ""
    return str(x).strip()


# -----------------------------
# Prompt Builder
# -----------------------------
def build_prompt(
    bug_description: str,
    ground_truth: str,
    predicted: str,
    criteria_text: str,
    total_points: float,
) -> str:
    return f"""
You are an expert grader for 5G telecommunications questions. Grade the predicted answer against the ground truth using the provided rubric.

Bug_description:
{bug_description}

Ground Truth Answer:
{ground_truth}

Predicted Answer:
{predicted}

Scoring Rubric (Total: {total_points} points):
{criteria_text}

Carefully evaluate the predicted answer against each criterion in the rubric. Award points based on:
- Factual correctness compared to ground truth
- Completeness of the answer
- Technical accuracy of terminology
- Whether key points from ground truth are covered

Return ONLY valid JSON in this exact format (no markdown, no extra text):
{{
  "score": number,
  "grading_reasoning": "detailed explanation breaking down points awarded/deducted"
}}

Be strict but fair.
""".strip()


# -----------------------------
# Parse JSON safely (Gemini sometimes wraps JSON)
# -----------------------------
def extract_json(text: str) -> Dict[str, Any]:
    text = text.strip()

    # If it's already pure JSON, great.
    try:
        return json.loads(text)
    except Exception:
        pass

    # Try to find the first {...} block
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        snippet = text[start : end + 1]
        return json.loads(snippet)

    raise ValueError("No JSON object found in model output.")


# -----------------------------
# Single Example Grader
# -----------------------------
def grade_single(model: genai.GenerativeModel, prompt: str, total_points: float) -> Dict[str, Any]:
    resp = model.generate_content(
        prompt,
        generation_config={
            "temperature": 0,
            "response_mime_type": "application/json",
        },
    )

    raw = getattr(resp, "text", "") or ""
    try:
        data = extract_json(raw)
        score = float(data.get("score", 0))
        score = max(0.0, min(score, float(total_points)))
        reasoning = safe_str(data.get("grading_reasoning", ""))

        return {"score": score, "grading_reasoning": reasoning, "raw": raw}
    except Exception as e:
        return {
            "score": 0.0,
            "grading_reasoning": f"Failed to parse JSON output: {e}",
            "raw": raw,
        }


def main():
    # Load rubric
    rubric_text = Path(RUBRIC_FILE).read_text(encoding="utf-8")

    # Load data
    data = []
    with open(INPUT_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))

    model = genai.GenerativeModel(MODEL_NAME)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    flat_rows: List[Dict[str, Any]] = []
    detailed_rows: List[Dict[str, Any]] = []

    for ex in tqdm(data, desc="Rubric grading (Gemini)"):
        ex_id = safe_str(ex.get("id", ""))
        bug_description = safe_str(ex.get("bug_description", ""))

        gt_obj = ex.get("ground_truth", {}) if isinstance(ex.get("ground_truth", {}), dict) else {}
        pred_obj = ex.get("predictions", {}) if isinstance(ex.get("predictions", {}), dict) else {}

        for field in FIELDS:
            gt = safe_str(gt_obj.get(field, ""))
            pred = safe_str(pred_obj.get(field, ""))

            prompt = build_prompt(
                bug_description=bug_description,
                ground_truth=gt,
                predicted=pred,
                criteria_text=rubric_text,
                total_points=TOTAL_POINTS,
            )

            result = grade_single(model, prompt, TOTAL_POINTS)

            flat_rows.append(
                {
                    "id": ex_id,
                    "run_id": run_id,
                    "field": field,
                    "score": result["score"],
                    "total_points": TOTAL_POINTS,
                    "grading_reasoning": result["grading_reasoning"],
                }
            )

            detailed_rows.append(
                {
                    "id": ex_id,
                    "run_id": run_id,
                    "field": field,
                    "bug_description": bug_description,
                    "ground_truth": gt,
                    "prediction": pred,
                    "score": result["score"],
                    "total_points": TOTAL_POINTS,
                    "grading_reasoning": result["grading_reasoning"],
                    "raw_model_output": result["raw"],
                }
            )

    # Write outputs
    Path(OUT_CSV).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(flat_rows).to_csv(OUT_CSV, index=False)

    Path(OUT_JSONL).parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in detailed_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("Saved:", OUT_CSV)
    print("Saved:", OUT_JSONL)


if __name__ == "__main__":
    main()