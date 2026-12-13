"""Download the NLTK corpora used by the spell checker into ./nltk_data.

Run once after `pip install -r requirements.txt`:
    python setup_resources.py
"""
import os
import nltk

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.join(HERE, "nltk_data")
PACKAGES = [
    "brown",        # English n-gram language model (1M words, balanced genres)
    "reuters",      # English n-gram language model (1.3M words, news/finance)
    "words",        # Unix word list (dictionary)
    "names",        # First-name gazetteer (proper-noun handling)
    "cess_esp",     # Spanish treebank (Spanish n-gram model, Task B)
    "punkt",        # sentence tokenizer needed to read Reuters sentences
    "punkt_tab",    # (newer NLTK versions use punkt_tab)
]

if __name__ == "__main__":
    os.makedirs(TARGET, exist_ok=True)
    for pkg in PACKAGES:
        ok = nltk.download(pkg, download_dir=TARGET, quiet=True)
        print(f"{pkg:35s} {'OK' if ok else 'FAILED'}")
        if not ok and pkg != "punkt_tab":   # punkt_tab does not exist on old NLTK
            raise SystemExit(f"Could not download {pkg}; check the network connection.")
    print("Resources stored in", TARGET)
