"""Prepare all data and the base model once on the login node (compute nodes run offline).

Downloads GSM8K, the WikiText-2 test text (general text for the forgetting measurement) and
the base model, and generates the synthetic addition dataset.
"""

from __future__ import annotations

import json

from datasets import load_dataset
from huggingface_hub import snapshot_download

from lora_layers import make_addition
from lora_layers.configs import MODEL_ID
from lora_layers.data import DATA_DIR, TEXT_FILE


def main() -> None:
    """Write data/gsm8k_*.jsonl, data/addition_*.jsonl and the text file; cache the model."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("openai/gsm8k", "main")
    for split in ("train", "test"):
        path = DATA_DIR / f"gsm8k_{split}.jsonl"
        with path.open("w") as f:
            for row in ds[split]:
                f.write(json.dumps({"question": row["question"], "answer": row["answer"]}) + "\n")
        print(f"wrote {len(ds[split])} rows to {path}")
    make_addition.main(["--data-dir", str(DATA_DIR)])
    wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "".join(wiki["text"])  # every row is one line of the original file
    (DATA_DIR / TEXT_FILE).write_text(text)
    print(f"wrote {len(text):,} characters of general text to {DATA_DIR / TEXT_FILE}")
    path = snapshot_download(MODEL_ID, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    print(f"model cached at {path}")


if __name__ == "__main__":
    main()
