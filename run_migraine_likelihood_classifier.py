#!/usr/bin/env python3
# =========================================================
# Model   19: Migraine Likelihood Classifier
# Domain : Health & Medicine
# File   : migraine_likelihood_classifier.onnx
# Output : migraine_score
# =========================================================
# Distinguishes migraine from tension headache using five ICHD-aligned diagnostic proxies.
#
# Input features (shape [1, 5]):
#   [0] unilateral                     — One-sided pain 0 or 1
#   [1] pulsating                      — Pulsating quality 0 or 1
#   [2] severity_norm                  — Pain severity / 10
#   [3] nausea                         — Nausea or vomiting 0 or 1
#   [4] light_sound_sens               — Photophobia or phonophobia 0 or 1
#
# Score < 0.5 → TENSION HEADACHE ✅
# Score ≥ 0.5 → LIKELY MIGRAINE 🔵
#
# Run : py run_migraine_likelihood_classifier.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "migraine_likelihood_classifier.onnx")

print(f"\nLoading migraine_likelihood_classifier.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "LIKELY MIGRAINE 🔵" if score >= 0.5 else "TENSION HEADACHE ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Migraine Likelihood Classifier — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Tension headache pattern", "values": [0.0, 0.0, 0.5, 0.0, 0.0], "expected": "TENSION"},
    {"label": "Classic migraine", "values": [1.0, 1.0, 0.8, 1.0, 1.0], "expected": "MIGRAINE"},
    {"label": "Probable migraine", "values": [1.0, 0.5, 0.7, 1.0, 0.0], "expected": "MIGRAINE"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: unilateral, pulsating, severity_norm, nausea, light_sound_sens\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
