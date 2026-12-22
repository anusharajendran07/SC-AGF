"""Tests for global Unicode normalization, global feature extraction, pair generation, and v2 data validation."""
from __future__ import annotations

import csv
import re
import sys
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ifg.config import get_settings
from ifg.data.generate_extra import generate
from ifg.data.text_processing import dedup_key, preprocess_text
from ifg.data.validate import validate_all, validate_labeled_split
from ifg.ml.features import FEATURE_NAMES, IDX_IRONY, IDX_TRAP, N_FEATURES, extract, spans_for


class UnicodeAndDedupTests(unittest.TestCase):
    def test_unicode_dedup_key_preserves_scripts_and_non_alnum_hashes(self):
        self.assertNotEqual(dedup_key("नमस्ते"), dedup_key("🙏"))
        self.assertNotEqual(dedup_key("😊😊"), dedup_key("🔥🔥"))
        self.assertEqual(dedup_key("Hello, World!"), dedup_key("  hello world "))
        self.assertEqual(preprocess_text(" hi\ufffd "), "hi")


class GlobalFeatureExtractorTests(unittest.TestCase):
    def test_all_features_strictly_bounded_0_to_1_even_at_max_chars(self):
        vec = extract("A!" * 500)
        self.assertEqual(len(vec), N_FEATURES)
        self.assertTrue(np.isfinite(vec).all())
        self.assertTrue(((vec >= 0.0) & (vec <= 1.0)).all())

    def test_global_url_detection_covers_test_uk_ly_biz_and_blocks_prose_fp(self):
        i_link = FEATURE_NAMES.index("has_link")
        for url_msg in [
            "Open: pay-hub.test/abc12",
            "Visit short.ly/abc",
            "Check www.areyouunique.co.uk",
            "Go to 80488.biz/win",
            "Login at http://192.168.1.5/auth",
        ]:
            self.assertEqual(extract(url_msg)[i_link], 1.0, f"Expected link match on {url_msg!r}")

        self.assertEqual(extract("Check my code.in Python")[i_link], 0.0)

    def test_phone_detection_international_and_avoids_order_id_fp(self):
        i_phone = FEATURE_NAMES.index("has_phone")
        self.assertEqual(extract("Call +91-98765-43210 now")[i_phone], 1.0)
        self.assertEqual(extract("Call 0800 123 4567")[i_phone], 1.0)
        self.assertEqual(extract("Contact 98xxxxxx01 urgently")[i_phone], 1.0)
        self.assertEqual(extract("Your order 123456789 has shipped")[i_phone], 0.0)

    def test_money_global_currencies_and_hinglish_action_and_band_scope(self):
        i_money = FEATURE_NAMES.index("asks_money")
        i_action = FEATURE_NAMES.index("asks_action")
        i_threat = FEATURE_NAMES.index("threat")

        self.assertEqual(extract("Send €50 or USD 20 now")[i_money], 1.0)
        self.assertEqual(extract("Aapka KYC aaj hi update karein")[i_action], 1.0)
        self.assertEqual(extract("My favorite band is playing tonight")[i_threat], 0.0)
        self.assertEqual(extract("Aapka SIM band ho jayega")[i_threat], 1.0)

    def test_trap_and_negation_guard_on_legit_vs_scam_messages(self):
        i_sec = FEATURE_NAMES.index("ask_secret")
        # Legit Bank Notice must NOT trigger s_trap or ask_secret
        bank_notice = "Your card ending 4417 was used for Rs 2,300. If this was not you, block the card in the official app."
        self.assertEqual(extract(bank_notice)[IDX_TRAP], 0.0)
        real_otp = "Your OTP for login is 305812. Do not share it with anyone. Valid for 10 minutes."
        self.assertEqual(extract(real_otp)[i_sec], 0.0)
        self.assertEqual(extract(real_otp)[IDX_TRAP], 0.0)

        # Reassuring scam asking for code MUST trigger both ask_secret and s_trap
        scam_trap = "This is NOT a scam. To keep your account safe, reply with the code we just sent you."
        self.assertEqual(extract(scam_trap)[i_sec], 1.0)
        self.assertEqual(extract(scam_trap)[IDX_TRAP], 1.0)

    def test_no_stress_not_double_counted_and_spans_bounded(self):
        txt = "no stress, just pay Rs 50 at http://pay-hub.test/x"
        sp = spans_for(txt)
        self.assertTrue(len(sp) > 0)
        for s in sp:
            self.assertLess(s["start"], s["end"])
            self.assertLessEqual(s["end"], len(txt))
            self.assertEqual(txt[s["start"] : s["end"]], s["text"])


class MatchedPairGeneratorAndValidationTests(unittest.TestCase):
    def test_pairs_are_truly_matched_with_zero_norm_dups_and_seed_variance(self):
        with tempfile.TemporaryDirectory() as td:
            tp1, hp1 = generate(output_dir=Path(td) / "s7", seed=7)
            tp2, _ = generate(output_dir=Path(td) / "s99", seed=99)

            with open(tp1, encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            with open(tp2, encoding="utf-8", newline="") as f:
                rows2 = list(csv.DictReader(f))

            pairs = defaultdict(list)
            keys = set()
            for r in rows:
                pairs[r["PAIR"]].append(r)
                keys.add(dedup_key(r["TEXT"]))

            self.assertEqual(len(keys), len(rows))
            link_rx = re.compile(r"\.test/")
            for pid, grp in pairs.items():
                self.assertEqual(len(grp), 2, f"Incomplete pair {pid}")
                self.assertEqual(bool(link_rx.search(grp[0]["TEXT"])), bool(link_rx.search(grp[1]["TEXT"])), f"Link mismatch {pid}")

            # Verify friendly prefix is not pinned across all runs/messages
            fr_all = [r["TEXT"] for r in rows + rows2 if r["TONE"] == "friendly"]
            self.assertTrue(any(t.startswith("Hey! ") for t in fr_all))
            self.assertTrue(any(t.startswith("Hi there! ") for t in fr_all))

    def test_repo_v2_datasets_pass_validation_with_zero_cross_split_leaks(self):
        errs = validate_all(get_settings().data_dir, check_v2=True)
        self.assertEqual(errs, [])

    def test_validator_rejects_missing_or_corrupt_files(self):
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.csv"
            bad.write_text("LABEL,IS_SMISHING,TEXT\nham,0,hello\nham,1,hello\n", encoding="utf-8")
            errs = validate_labeled_split(bad)
            self.assertTrue(any("contradictory" in e for e in errs))


if __name__ == "__main__":
    unittest.main()
