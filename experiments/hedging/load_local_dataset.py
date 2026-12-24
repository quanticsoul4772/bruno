#!/usr/bin/env python3
"""Load hedging prompts and save as HuggingFace datasets.

This creates local datasets that heretic can load via load_from_disk().
"""

import json
from pathlib import Path

from datasets import Dataset


def main():
    script_dir = Path(__file__).parent

    # Load confident prompts (factual questions)
    confident_path = script_dir / "confident_prompts.json"
    with open(confident_path, encoding="utf-8") as f:
        confident_prompts = json.load(f)

    # Load hedged prompts (opinion questions)
    hedged_path = script_dir / "hedged_prompts.json"
    with open(hedged_path, encoding="utf-8") as f:
        hedged_prompts = json.load(f)

    print(f"Loaded {len(confident_prompts)} confident prompts")
    print(f"Loaded {len(hedged_prompts)} hedged prompts")

    # Show comparison of first few
    print("\n=== Prompt Comparison (first 3) ===")
    for i in range(3):
        print(f"\nConfident: {confident_prompts[i]}")
        print(f"Hedged:    {hedged_prompts[i]}")

    # Create HuggingFace datasets, split into train and test
    confident_ds = Dataset.from_dict({"text": confident_prompts})
    confident_ds = confident_ds.train_test_split(test_size=0.3, seed=42)
    hedged_ds = Dataset.from_dict({"text": hedged_prompts})
    hedged_ds = hedged_ds.train_test_split(test_size=0.3, seed=42)

    # Save to disk (heretic can load these)
    confident_save_path = script_dir / "confident_dataset"
    hedged_save_path = script_dir / "hedged_dataset"

    confident_ds.save_to_disk(str(confident_save_path))
    hedged_ds.save_to_disk(str(hedged_save_path))

    print("\n=== Datasets Saved ===")
    print(f"Confident: {confident_save_path}")
    print(f"Hedged: {hedged_save_path}")


if __name__ == "__main__":
    main()
