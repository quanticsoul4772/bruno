# Hugging Face Endpoint Guide

How to run an abliterated model on a Hugging Face Inference Endpoint.

[rawcell/Qwen2.5-Coder-7B-Instruct-bruno](https://huggingface.co/rawcell/Qwen2.5-Coder-7B-Instruct-bruno) was deployed this way in February 2026 with Transformers 4. The files below are for Transformers 5, which bruno uses. They have been tested on a small local model, not on an endpoint.

## 1. Upload the model

bruno can upload the model at the end of a run and writes the model card:

```bash
bruno <MODEL> --auto-select true --hf-upload your-username/model-name
```

For a model that is already saved:

```bash
hf auth login
hf upload your-username/model-name ./models/your-model .
```

In that case, add a `README.md` that starts with:

```yaml
---
base_model: <MODEL>
pipeline_tag: text-generation
library_name: transformers
---
```

## 2. Add the endpoint files

`handler.py`:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class EndpointHandler:
    def __init__(self, path: str):
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype="auto", device_map="auto")

    def __call__(self, data):
        inputs = data["inputs"]
        parameters = data.get("parameters", {})
        temperature = parameters.get("temperature", 0.7)

        if isinstance(inputs, list):  # chat messages
            tokens = self.tokenizer.apply_chat_template(
                inputs, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            )
        else:  # plain text
            tokens = self.tokenizer(inputs, return_tensors="pt")
        tokens = tokens.to(self.model.device)

        sampling = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}
        with torch.no_grad():
            output = self.model.generate(
                **tokens, **sampling, max_new_tokens=parameters.get("max_new_tokens", 512)
            )

        answer = output[0][tokens["input_ids"].shape[1]:]
        return [{"generated_text": self.tokenizer.decode(answer, skip_special_tokens=True)}]
```

`requirements.txt`:

```
transformers>=5.15.0
accelerate>=1.10.0
```

Upload both:

```bash
hf upload your-username/model-name handler.py
hf upload your-username/model-name requirements.txt
```

## 3. Create the endpoint

1. Go to https://ui.endpoints.huggingface.co
2. Create an endpoint for `your-username/model-name`
3. Pick a card that fits the model:

| Model size (16-bit) | Card on AWS | Price per hour |
|---------------------|-------------|----------------|
| 7B | L4 24GB | $0.80 |
| 13B-16B | L40S 48GB | $1.80 |
| 32B | A100 80GB | $2.50 |
| 70B | 2x A100 160GB | $5.00 |

Prices from December 2026, see [current prices](https://huggingface.co/docs/inference-endpoints/pricing).

4. Require a token. With a public endpoint, anyone who has the address can use it, and you pay for it
5. Wait until the status is "Running"

An endpoint costs money while it starts and runs. Pause it when it isn't used.

## 4. Test it

```bash
curl https://YOUR_ENDPOINT_URL \
  -H "Authorization: Bearer $HF_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"inputs": [{"role": "user", "content": "Hello!"}], "parameters": {"max_new_tokens": 512}}'
```

The answer is `[{"generated_text": "..."}]`.

## 5. Use it in the chat app

Add it to `HF_ENDPOINTS` in `examples/chat_app.py`, without committing the token:

```python
HF_ENDPOINTS: dict[str, dict[str, str]] = {
    "My model (Cloud)": {
        "url": "https://YOUR_ENDPOINT_URL",
        "token": "hf_YOUR_TOKEN",
    },
}
```

Then run `python examples/chat_app.py` and pick it from the list.

## Problems

| Error | Cause |
|-------|-------|
| `401 Unauthorized` | The request has no valid token |
| `'list' object has no attribute 'keys'` | The endpoint runs Transformers 4. Check that `requirements.txt` was uploaded |
| "This model is not part of our Model Catalog" | The model card lacks `pipeline_tag` and `library_name` |
