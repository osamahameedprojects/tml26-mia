import sys, requests
from pathlib import Path

BASE_URL = "http://34.63.153.158"
TASK_ID  = "01-mia"
API_KEY  = "REPLACE_WITH_YOUR_API_KEY"   # hex part only
CSV      = Path(__file__).parent / "submission.csv"

if not CSV.exists():
    sys.exit(f"missing: {CSV}")

with open(CSV, "rb") as f:
    r = requests.post(
        f"{BASE_URL}/submit/{TASK_ID}",
        headers={"X-API-Key": API_KEY},
        files={"file": (CSV.name, f, "application/csv")},
        timeout=(10, 600),
    )
print("status:", r.status_code)
try: print("body:", r.json())
except Exception: print("body:", r.text)
