"""Start the prototype web app:  python run_app.py  then open http://127.0.0.1:5000"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from noshow_risk.web.app import create_app  # noqa: E402

if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=False)
