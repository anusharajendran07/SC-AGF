"""Dump misclassified rows from any saved *_preds_dedge.csv using root-anchored paths."""
import argparse
import csv

from ifg.config import get_settings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    results_dir = get_settings().results_dir
    assert results_dir is not None
    in_csv = results_dir / f"{args.tag}_preds_dedge.csv"
    out_txt = results_dir / f"{args.tag}_errors.txt"

    with open(in_csv, "r", encoding="utf-8", errors="replace", newline="") as fh:
        rows = list(csv.DictReader(fh))

    wrong = [r for r in rows if (float(r["prob"]) >= args.threshold) != (int(r["IS_SMISHING"]) == 1)]
    wrong.sort(key=lambda r: r.get("EDGE_TYPE", ""))
    with open(out_txt, "w", encoding="utf-8") as fh:
        for r in wrong:
            fh.write(f'{r["ID"]} | {r["EDGE_TYPE"]} | true={r["IS_SMISHING"]} | prob={float(r["prob"]):.3f}\n    {r["TEXT"]}\n')
    print(f"{len(wrong)} mistakes written to {out_txt}")


if __name__ == "__main__":
    main()
