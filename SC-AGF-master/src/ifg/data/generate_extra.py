"""Config-driven, truly tone-matched synthetic pair generator.

Fixes all historical bugs:
  1. Zero module-level random.choice() calls; all randomness uses local random.Random(seed).
  2. Prefix, suffix, link flag, link URL, and casing are sampled ONCE PER PAIR so scam & legit
     messages in each pair share identical surface tone and link presence.
  3. Deduplication operates on whole pairs using Unicode dedup_key() so pairs stay complete.
  4. All families, tones, currencies, and link domains live in config/synthetic_families.yaml.
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
import random
from typing import Any

from ifg.config import get_settings, load_yaml
from ifg.data.text_processing import dedup_key, preprocess_text


def _sample_link(rng: random.Random, cfg: dict[str, Any]) -> str:
    dom = f"{rng.choice(cfg['link_words_1'])}-{rng.choice(cfg['link_words_2'])}"
    tld = rng.choice(cfg["link_tlds"])
    code = "".join(rng.choices(cfg["code_alphabet"], k=int(cfg["code_length"])))
    scheme = rng.choice(cfg["link_schemes"])
    return f"{scheme}{dom}.{tld}/{code}"


def _sample_pair_wrapper(rng: random.Random, tone_spec: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    prefix = rng.choice(tone_spec["prefixes"])
    suffix = rng.choice(tone_spec["suffixes"])
    insert_link = rng.random() < float(cfg["link_insert_prob"])
    link_str = ""
    if insert_link:
        url = _sample_link(rng, cfg)
        link_str = " " + rng.choice(cfg["link_labels"]).format(url=url)
    return {
        "prefix": prefix,
        "suffix": suffix,
        "lowercase": bool(tone_spec.get("lowercase", False)),
        "link_str": link_str,
    }


def _render_message(core: str, lang: str, wrapper: dict[str, Any], slot_vals: dict[str, Any]) -> str:
    text = core.format(**slot_vals)
    if wrapper["lowercase"]:
        text = text.lower()
    prefix = wrapper["prefix"]
    if prefix:
        if prefix.endswith(", ") and text:
            text = prefix + text[0].lower() + text[1:]
        else:
            text = prefix + text
    text = text + wrapper["suffix"] + wrapper["link_str"]
    return preprocess_text(re.sub(r"\s+", " ", text))


def generate(
    output_dir: Path | str | None = None,
    config_path: Path | str | None = None,
    seed: int | None = None,
) -> tuple[Path, Path]:
    settings = get_settings()
    assert settings.config_dir is not None and settings.data_dir is not None
    cfg_file = Path(config_path) if config_path is not None else settings.config_dir / "synthetic_families.yaml"
    cfg = load_yaml(cfg_file)

    effective_seed = int(seed if seed is not None else cfg.get("seed", 7))
    rng = random.Random(effective_seed)
    out_dir = Path(output_dir) if output_dir is not None else settings.data_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows: list[dict[str, Any]] = []
    heldout_rows: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    for fam in cfg["families"]:
        fam_name = fam["family"]
        lang = fam["lang"]
        held = int(bool(fam.get("heldout", False)))
        tones_for_lang: dict[str, Any] = cfg["tones"][lang]
        cur = cfg["currencies"].get(lang, "USD")

        for tone_name, tone_spec in tones_for_lang.items():
            wrapper = _sample_pair_wrapper(rng, tone_spec, cfg)
            slot_vals = {
                "cur": cur,
                "amt": rng.choice(cfg["amounts"]),
                "fee": rng.choice(cfg["fees"]),
                "date": rng.choice(cfg["dates"]),
                "otp": rng.randint(100000, 999999),
            }
            scam_text = _render_message(fam["scam"], lang, wrapper, slot_vals)
            legit_text = _render_message(fam["legit"], lang, wrapper, slot_vals)

            k_scam = dedup_key(scam_text)
            k_legit = dedup_key(legit_text)
            # Keep pairs strictly atomic: skip whole pair if either side duplicates an existing message
            if k_scam == k_legit or k_scam in seen_keys or k_legit in seen_keys:
                continue
            seen_keys.add(k_scam)
            seen_keys.add(k_legit)

            pair_id = f"{fam_name}|{tone_name}"
            stored_tone = f"{lang}_{tone_name}" if lang != "en" else tone_name
            target = heldout_rows if held else train_rows
            for label_int, label_str, txt in ((1, "smishing", scam_text), (0, "ham", legit_text)):
                target.append(
                    {
                        "LABEL": label_str,
                        "IS_SMISHING": label_int,
                        "TEXT": txt,
                        "FAMILY": fam_name,
                        "TONE": stored_tone,
                        "PAIR": pair_id,
                        "LANG": lang,
                        "SOURCE": "synthetic-template",
                        "VERIFIED": 0,
                    }
                )

    rng.shuffle(train_rows)
    rng.shuffle(heldout_rows)

    cols = ["LABEL", "IS_SMISHING", "TEXT", "FAMILY", "TONE", "PAIR", "LANG", "SOURCE", "VERIFIED"]
    train_path = out_dir / "train_extra.csv"
    heldout_path = out_dir / "heldout_families.csv"

    for path, rows in ((train_path, train_rows), (heldout_path, heldout_rows)):
        with open(path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=cols)
            writer.writeheader()
            writer.writerows(rows)

    return train_path, heldout_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate tone-matched synthetic pairs.")
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    tp, hp = generate(output_dir=args.output_dir, config_path=args.config, seed=args.seed)
    print(f"Generated {tp} and {hp}")


if __name__ == "__main__":
    main()
