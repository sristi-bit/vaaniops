"""Day 1 setup check: run python scripts/check_setup.py."""
import csv, json, pathlib, sys
root = pathlib.Path(__file__).resolve().parent.parent
ok = True
print(f"Python {sys.version.split()[0]}")
for rel in ["README.md","CHECKLIST.md","data/sample_manual_pages.json","data/eval_queries_template.csv"]:
    exists = (root/rel).exists(); ok &= exists
    print(("OK  " if exists else "MISSING ") + rel)
pages = json.loads((root/"data/sample_manual_pages.json").read_text())["pages"]
print(f"OK  sample manual: {len(pages)} pages")
rows = list(csv.reader(open(root/"data/eval_queries_template.csv")))
print(f"OK  eval template: {len(rows)-1} rows (expand to 30-50)")
try:
    import numpy, scipy, sklearn
    print("OK  numpy/scipy/scikit-learn importable")
except ImportError as e:
    ok = False; print(f"MISSING package: {e.name} - run pip install -r requirements.txt")
print("Setup OK - start CHECKLIST.md Day 1." if ok else "Fix the MISSING items above first.")
