"""TRAINING pool of male genital close-ups from Wikimedia Commons (v7 misses them on explicit_test).

Same sources and safety as fetch_explicit_test.py (free-license photos only, extra blocked words, strict
SigLIP child gate), and disjoint from it: every file and photo series already in explicit_test, nude_test
or a Commons training pool is skipped. Labels come from two Antigravity votes, like explicit_test
(docs/labeling-prompt-explicit.md, `EXPLICIT_ROOT=ml/data/ext_explicit_train ml/explicit_label_merge.py`).
Judge it with the teacher in the fast loop before any student run.

    ml/.venv/Scripts/python -I ml/fetch_explicit_train.py 2000
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_explicit_test import main  # noqa: E402

ROOT = "ml/data/ext_explicit_train"
GROUPS = {
    "male_genitals": ["Erect human penis", "Human penis", "Ejaculation", "Human scrotum"],
    "male_masturbation": ["Male masturbation"],
}

if __name__ == "__main__":
    main(int(sys.argv[1]), root=ROOT, groups=GROUPS)
