"""Start the Streamlit dashboard:   python run_app.py   (same as: streamlit run app/app.py)"""
import subprocess
import sys
from pathlib import Path

import config

if __name__ == "__main__":
    if not config.FINAL_MODEL_FILE.exists():
        sys.exit("No trained model found - run `python train.py` first.")
    app = Path(__file__).resolve().parent / "app" / "app.py"
    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(app), *sys.argv[1:]]))
