import os
import glob
from modules.prediction import AgriGeniusPredictor

p = AgriGeniusPredictor()
print("Interpreter loaded:", p.interpreter is not None)
samples = sorted(glob.glob("data/test_samples/*.*"))
for s in samples:
    r = p.predict(s, s)
    if r.get("success"):
        print(f"{os.path.basename(s):<35} -> {r['crop']:<15} | {r['disease']:<30} (Conf: {r['confidence']}%)")
    else:
        print(f"{os.path.basename(s):<35} -> REJECTED: {r.get('message')}")
