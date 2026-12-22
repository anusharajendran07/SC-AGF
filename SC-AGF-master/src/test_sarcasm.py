"""Evaluate all active loaded models on sarcastic_hard.csv (batch inference, root-anchored)."""
import csv

from ifg.config import get_settings
from ifg.ml.inference import ModelRuntime


def main() -> None:
    settings = get_settings()
    assert settings.data_dir is not None and settings.results_dir is not None

    with open(settings.data_dir / "sarcastic_hard.csv", "r", encoding="utf-8", errors="replace", newline="") as fh:
        rows = list(csv.DictReader(fh))

    rt = ModelRuntime()
    rt.load_all()
    preds = rt.predict_batch([r["TEXT"] for r in rows])

    out_rows = []
    for i, r in enumerate(rows):
        item = dict(r)
        for slot, slot_preds in preds.items():
            item[f"score_{slot}"] = slot_preds[i]["score"]
            item[f"flagged_{slot}"] = slot_preds[i]["smishing"]
        out_rows.append(item)

    out_csv = settings.results_dir / "sarcasm_hard_preds_v2.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    for slot in preds:
        flagged = sum(1 for x in preds[slot] if x["smishing"])
        print(f"{slot}: wrongly flagged {flagged} of {len(rows)}")


if __name__ == "__main__":
    main()
