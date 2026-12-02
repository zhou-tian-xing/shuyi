#!/usr/bin/env python3
"""Model file names say what the architecture is, including the trunk family.

The convention was fixed on 2026-12-02: a trunk with attention blocks puts the
count in front and marks itself `nbt`, matching the name of the external model
this work is measured against (`tf3-b7c192nbt`).  Existing model files keep the
old `b6c96-...` spelling -- the ladder and the manifests refer to them by name,
and renaming history is how a leaderboard stops being comparable.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pipeline  # noqa: E402


def test_plain_residual_names_do_not_change():
    template = pipeline.default_name_template()
    assert pipeline.model_filename(template, 6, 96, 25920, 258451) == "b6c96-s25920-d258451"


def test_attention_trunk_names_carry_the_counts():
    template = pipeline.default_name_template(2)
    assert pipeline.model_filename(template, 4, 128, 12000, 600000, 2) == \
        "tf2-b4c128nbt-s12000-d600000"


def test_the_nbt_name_matches_the_external_reference_spelling():
    """`tf3-b7c192nbt` is the model that beat us 6-0; our names must read alike."""
    template = pipeline.default_name_template(3)
    assert pipeline.model_filename(template, 7, 192, 0, 0, 3) == "tf3-b7c192nbt-s0-d0"
