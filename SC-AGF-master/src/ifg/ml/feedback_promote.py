"""Export accepted, human-reviewed feedback records into a versioned candidate training dataset."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ifg.api.db import FeedbackReport, create_session_factory, init_db
from ifg.config import get_model_config, get_settings
from ifg.data.text_processing import dedup_key, preprocess_text
from ifg.data.validate import validate_labeled_split


def promote_accepted_feedback(version_tag: str | None = None, output_dir: Path | None = None) -> dict[str, Any]:
    settings = get_settings()
    cfg = get_model_config()
    assert settings.data_dir is not None
    out_dir = Path(output_dir) if output_dir is not None else settings.data_dir / "candidates"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = version_tag or datetime.now(timezone.utc).strftime("cand_%Y%m%dT%H%M%SZ")

    engine, SessionLocal = create_session_factory(settings.database_url)
    try:
        init_db(engine)

        rows: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        label_map_3 = cfg["label_map_3class"]

        with SessionLocal() as session:
            accepted = (
                session.query(FeedbackReport)
                .filter(FeedbackReport.status == "accepted")
                .order_by(FeedbackReport.id.asc())
                .all()
            )
            for rec in accepted:
                if not rec.message_text:
                    continue
                try:
                    txt = preprocess_text(rec.message_text)
                except ValueError:
                    continue
                k = dedup_key(txt)
                if k in seen_keys:
                    continue
                seen_keys.add(k)
                lbl = rec.suggested_label.strip().lower()
                if lbl not in label_map_3:
                    continue
                rows.append(
                    {
                        "LABEL": lbl,
                        "IS_SMISHING": 1 if lbl == "smishing" else 0,
                        "CLASS_ID": int(label_map_3[lbl]),
                        "TEXT": txt,
                        "FEEDBACK_ID": rec.id,
                        "REVIEWER_ID": rec.reviewer_id,
                        "LANG": rec.language or "unknown",
                        "SOURCE": f"reviewed-feedback-{tag}",
                        "VERIFIED": 1,
                    }
                )
    finally:
        engine.dispose()

    out_csv = out_dir / f"{tag}.csv"
    fields = ["LABEL", "IS_SMISHING", "CLASS_ID", "TEXT", "FEEDBACK_ID", "REVIEWER_ID", "LANG", "SOURCE", "VERIFIED"]
    with open(out_csv, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    if rows:
        errs = validate_labeled_split(out_csv, ("LABEL", "IS_SMISHING", "CLASS_ID", "TEXT"))
        if errs:
            raise RuntimeError("Candidate dataset validation failed:\n" + "\n".join(errs))

    manifest = {
        "version": tag,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "rows": len(rows),
        "csv_path": str(out_csv),
        "sha256": hashlib.sha256(out_csv.read_bytes()).hexdigest(),
    }
    with open(out_dir / f"{tag}.manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Promote adjudicated feedback records into a versioned candidate CSV.")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--output-dir", type=Path, default=None)
    args = ap.parse_args()
    print(json.dumps(promote_accepted_feedback(version_tag=args.tag, output_dir=args.output_dir), indent=2))


if __name__ == "__main__":
    main()
