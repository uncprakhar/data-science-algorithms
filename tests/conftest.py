import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for module_dir in ["01-sql-logistics", "02-data-cleaning", "03-clustering",
                   "04-classification", "05-regression"]:
    sys.path.insert(0, str(ROOT / module_dir))
