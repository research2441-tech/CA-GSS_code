"""Downloads the three public corpora into this folder (Hugging Face mirrors)."""
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
HF = "https://huggingface.co/datasets"
FILES = {
    "uci_phishing_websites.csv": f"{HF}/itsprofarul/dataset-phishing/resolve/main/dataset.csv",
    "hannousse_train.parquet": f"{HF}/pirocheto/phishing-url/resolve/main/data/train.parquet",
    "hannousse_test.parquet": f"{HF}/pirocheto/phishing-url/resolve/main/data/test.parquet",
    "phiusiil_metadata.parquet": f"{HF}/it4lia/PhiUSIIL_cleaned/resolve/main/phiusiil_clean_metadata.parquet",
}

if __name__ == "__main__":
    for name, url in FILES.items():
        path = os.path.join(HERE, name)
        if os.path.exists(path):
            print("present", name); continue
        print("downloading", name)
        urllib.request.urlretrieve(url, path)
