"""Unit tests of the grouped cross-validation folds of ml/calibrate_app.py."""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrate_app  # noqa: E402


class GroupedFoldsTest(unittest.TestCase):
    def test_grouped_folds_never_split_same_screen_query_or_page(self):
        sample_rows = [
            {"path": "apps/android-spike/tools/build/v4_label/img/yt_beach_01_0.jpg", "set": "phone4", "query": "yt_beach"},
            {"path": "apps/android-spike/tools/build/v4_label/img/yt_beach_09_2.jpg", "set": "phone4", "query": "yt_beach"},
            {"path": "apps/android-spike/tools/build/label_set/img/instagram_web_s8_0010.jpg", "set": "phone"},
            {"path": "apps/android-spike/tools/build/label_set/img/instagram_web_s8_0219.jpg", "set": "phone"},
            {"path": "ml/data/web_test3/img/w31_14_32_640.jpg", "set": "feed"},
            {"path": "ml/data/web_test3/img/w31_15_32_0.jpg", "set": "feed"},
            {"path": "ml/data/feed2/img/ig_test_086_r0.jpg", "set": "feed"},
            {"path": "ml/data/feed2/img/ig_test_086_r2.jpg", "set": "feed"},
            {"path": "ml/data/commons3/img/aktstudien-by-RalfR-22.jpg", "set": "commons3"},
            {"path": "ml/data/commons3/img/aktstudien-by-RalfR-30.jpg", "set": "commons3"},
        ]
        folds = calibrate_app.grouped_folds(sample_rows, k=5, seed=5)
        self.assertEqual(folds[0], folds[1])
        self.assertEqual(folds[2], folds[3])
        self.assertEqual(folds[4], folds[5])
        self.assertEqual(folds[6], folds[7])
        self.assertEqual(folds[8], folds[9])

    def test_grouped_folds_on_real_manifest_has_zero_group_leakage_and_balanced_sizes(self):
        manifest = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), calibrate_app.MANIFEST)
        if not os.path.exists(manifest):
            return
        with open(manifest, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        folds = calibrate_app.grouped_folds(rows, k=5, seed=5)
        seen = {}
        for r, f in zip(rows, folds):
            g = calibrate_app.fold_group(r)
            if g in seen:
                self.assertEqual(seen[g], int(f), f"group {g} split across folds")
            seen[g] = int(f)
        counts = [int((folds == k).sum()) for k in range(5)]
        self.assertLess(max(counts) - min(counts), len(rows) * 0.05)


if __name__ == "__main__":
    unittest.main()
