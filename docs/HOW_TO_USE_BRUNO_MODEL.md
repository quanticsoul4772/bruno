# How to Use the Bruno Model

**Model:** https://huggingface.co/rawcell/bruno
**Size:** 65.5 GB (32B parameters)

## GPU memory

| Loading | Needed (estimated from the file size) |
|---------|------|
| 4-bit | About 16GB plus room for the conversation, such as a 24GB card |
| Full size | About 66GB plus room for the conversation, such as an 80GB card |

An 8GB card cannot hold it, even in 4-bit.

## Chat in the terminal

```bash
pip install bitsandbytes  # needed for --4bit
bruno chat --model rawcell/bruno --4bit
```

Other options: `--temperature`, `--max-tokens`, `--system-prompt`.

## Use from Python

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model = AutoModelForCausalLM.from_pretrained(
    "rawcell/bruno",
    device_map="auto",
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype="float16",
    ),
)
tokenizer = AutoTokenizer.from_pretrained("rawcell/bruno")

messages = [{"role": "user", "content": "Write a Python function to sort a list"}]
inputs = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_dict=True, return_tensors="pt"
).to(model.device)
output = model.generate(**inputs, max_new_tokens=512)
print(tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Download it

```bash
hf download rawcell/bruno --local-dir ./models/bruno
bruno chat --model ./models/bruno --4bit
```

## Use from a phone or another device

The model has to run on a server.

- **Hugging Face Inference Endpoint:** paid while it runs. An 80GB A100 on AWS is $2.50 an hour (December 2026, see [current prices](https://huggingface.co/docs/inference-endpoints/pricing)). [HUGGINGFACE_DEPLOYMENT_GUIDE.md](HUGGINGFACE_DEPLOYMENT_GUIDE.md) has the steps, with a 7B model as its example.
- **Hugging Face Inference Providers:** pay per request, but only for models that one of the listed companies offers. The model page shows whether any does.
