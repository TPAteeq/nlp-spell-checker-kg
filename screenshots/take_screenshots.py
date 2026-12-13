"""Capture screenshots of the running web app with headless Chrome.

Start the app first (python app.py), then:
    python screenshots/take_screenshots.py [path-to-chrome]
"""
import os
import subprocess
import sys
import tempfile
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
CHROME = sys.argv[1] if len(sys.argv) > 1 else "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
BASE = os.environ.get("APP_URL", "http://127.0.0.1:5050/")

SHOTS = [
    ("01_task_a_intelligent.png", dict(mode="intelligent", auto=1, select=0,
        text="Teh studnets were very exited about the trip. I would like a piece of cake for desert. "
             "Dr. Ramanujan fine-tuned a BERT tokenizer using PyTorch in Hyderabad last Febuary.")),
    ("02_task_a_realword_detail.png", dict(mode="intelligent", auto=1, select=2,
        text="Teh studnets were very exited about the trip. I would like a piece of cake for desert. "
             "Dr. Ramanujan fine-tuned a BERT tokenizer using PyTorch in Hyderabad last Febuary.")),
    ("03_task_a_baseline.png", dict(mode="baseline", auto=1, select=0,
        text="Teh studnets were very exited about the trip. I would like a piece of cake for desert. "
             "Dr. Ramanujan fine-tuned a BERT tokenizer using PyTorch in Hyderabad last Febuary.")),
    ("04_task_a_user_alternative.png", dict(mode="intelligent", auto=1, select=0, choose="head",
        text="She fell down and hurt her hed badly. Please send me the fial report by Friday.")),
    ("05_task_a_failure_cases.png", dict(mode="intelligent", auto=1, select=0,
        text="They're planning to travel to Spain. The restaraunt was closed. We should of finished the asignment.")),
    ("06_task_b_strategy1.png", dict(mode="multilingual", auto=1, select=0,
        text="Celebex was prescribed for her knee arthritis. El paciente tiene hipertension y toma lisinoprel. "
             "Patient reports dolor de cabesa since Monday.")),
    ("07_task_b_strategy2_kg.png", dict(mode="kg", auto=1, select=0,
        text="Celebex was prescribed for her knee arthritis. El paciente tiene hipertension y toma lisinoprel. "
             "Patient reports dolor de cabesa since Monday.")),
    ("08_task_b_kg_failure.png", dict(mode="kg", auto=1, select=0,
        text="The x-ray showed a fracture of the ileum near the hip. She was prescribed Keytrudda for lung cancer.")),
]


def main():
    profile = tempfile.mkdtemp(prefix="chrome-shot-")
    for name, params in SHOTS:
        url = BASE + "?" + urllib.parse.urlencode(params)
        out = os.path.join(HERE, name)
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                        f"--user-data-dir={profile}", "--window-size=1440,1900",
                        "--virtual-time-budget=20000", f"--screenshot={out}", url],
                       check=True, capture_output=True, timeout=120)
        print("saved", out)
        time.sleep(0.5)


if __name__ == "__main__":
    main()
