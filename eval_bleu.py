from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from sacrebleu.metrics import BLEU
from tqdm import tqdm

from utils_io import read_jsonl, write_jsonl


# =========================
# EDIT THESE ONLY
# =========================
INPUT_JSONL = r"examples.jsonl"
OUT_JSONL = "results/bleu.jsonl"
OUT_CSV = "results/bleu.csv"
FIELDS = ["title", "rationale"]
# =========================


def safe_str(x: Any) -> str:
    if x is None:
        return ""
    return str(x).strip()


def main():
    bleu = BLEU(effective_order=True)
    rows = read_jsonl(INPUT_JSONL)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_rows: List[Dict[str, Any]] = []
    flat_rows: List[Dict[str, Any]] = []

    for ex in tqdm(rows, desc="BLEU scoring"):
        ex_id = ex.get("id")

        gt = ex.get("ground_truth", {}) if isinstance(ex.get("ground_truth", {}), dict) else {}
        pred = ex.get("predictions", {}) if isinstance(ex.get("predictions", {}), dict) else {}

        ex_out: Dict[str, Any] = {"id": ex_id, "run_id": run_id, "bleu": {}}

        for field in FIELDS:
            ref = safe_str(gt.get(field, ""))
            hyp = safe_str(pred.get(field, ""))

            # sacreBLEU expects list of hypotheses and list-of-list references
            score = bleu.corpus_score([hyp], [[ref]]).score
            ex_out["bleu"][field] = float(score)

            flat_rows.append(
                {
                    "id": ex_id,
                    "run_id": run_id,
                    "field": field,
                    "bleu": float(score),
                }
            )

        out_rows.append(ex_out)

    write_jsonl(OUT_JSONL, out_rows)

    df = pd.DataFrame(flat_rows)
    Path(OUT_CSV).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    print(f"Wrote: {OUT_JSONL}")
    print(f"Wrote: {OUT_CSV}")


if __name__ == "__main__":
    main()