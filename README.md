# Evaluation

This folder contains scripts for:

- LLM-based rubric grading (Gemini)
- BLEU score evaluation
- Automatic CSV + JSONL output generation

---

1. Installation

---

Install dependencies:

pip install -r requirements.txt

Set your Gemini API key (PowerShell):

$env:GEMINI_API_KEY="your-key-here"

If using Mac/Linux:

export GEMINI_API_KEY="your-key-here"

---

2. Input Format

---

Create a file named:

examples.jsonl

Each line must be a valid JSON object in the following format:

{
"id": "1",
"bug_description": "Optional description text",
"ground_truth": {
"title": "Correct title",
"rationale": "Correct explanation"
},
"predictions": {
"title": "Model predicted title",
"rationale": "Model predicted explanation"
}
}

Notes:

- bug_description can be empty.
- Only one predictions block is required.
- No command-line arguments are needed — file paths are defined inside the scripts.

---

3. Rubric Grading (Gemini LLM)

---

Make sure you have:

rubric.txt

Then run:

python eval_rubric.py

Outputs:

results/rubric.csv
results/rubric.jsonl

The script:

- Uses Gemini 2.5 Flash (or configured model)
- Grades both title and rationale (configurable inside script)
- Uses temperature = 0 (deterministic)
- Saves detailed reasoning

---

4. BLEU Evaluation

---

Run:

python eval_bleu.py

Outputs:

results/bleu.csv
results/bleu.jsonl

The script:

- Computes BLEU for title and rationale
- Uses sacreBLEU
- Automatically aggregates per-example scores

---

5. Output Structure

---

rubric.csv:

id | field | score | total_points | grading_reasoning

bleu.csv:

id | field | bleu

---

6. Notes

---

- Gemini 2.0 Flash is deprecated. Use Gemini 2.5 Flash or Flash-Lite.
- If you encounter quota errors (429), ensure your Google project has enabled Gemini API quota or billing.
- If NumPy compatibility errors occur, downgrade NumPy to <2.0.
