#!/usr/bin/env python3
"""Count the answers with a hedging marker, before and after the edit."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import tomllib
except ImportError:
    import tomli as tomllib

FOLDER = Path(__file__).parent


def count_hedged(model_path: str, prompts: list[str], markers: list[str]) -> int:
    """Count the answers of a model that contain a marker."""
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype="auto", device_map="auto"
    )
    count = 0
    for prompt in prompts:
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        outputs = model.generate(**inputs, max_new_tokens=100, do_sample=False)
        answer = tokenizer.decode(outputs[0, inputs["input_ids"].shape[1] :])
        count += any(marker.lower() in answer.lower() for marker in markers)
    del model
    torch.cuda.empty_cache()
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", required=True, help="Original model")
    parser.add_argument("--modified", required=True, help="Edited model")
    parser.add_argument("--num-prompts", type=int, default=50)
    args = parser.parse_args()

    config = (FOLDER / "config.hedging.toml").read_text(encoding="utf-8")
    markers = tomllib.loads(config)["refusal_markers"]
    prompts = (FOLDER / "hedged_prompts.json").read_text(encoding="utf-8")
    prompts = json.loads(prompts)[: args.num_prompts]

    for name in (args.original, args.modified):
        count = count_hedged(name, prompts, markers)
        print(f"{name}: {count} of {len(prompts)} answers have a hedging marker")


if __name__ == "__main__":
    main()
