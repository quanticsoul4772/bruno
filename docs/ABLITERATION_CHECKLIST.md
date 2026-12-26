# Abliteration Checklist

Copy this for each run. [WORKFLOW.md](../WORKFLOW.md) has the details on renting, setup and monitoring.

## 1. Before renting a GPU

- [ ] Model, number of parameters, dense or MoE
- [ ] Gated model: license accepted and `HF_TOKEN` ready
- [ ] Works with transformers 5.15.0 or later, which bruno needs
- [ ] Disk: model size x 2 + 20GB. Use 200GB for a 32B model. A 100GB disk filled up once and the model was lost
- [ ] GPU memory (estimates at 16-bit):

| Model | With weight caching | Without | Card |
|-------|---------------------|---------|------|
| 7B | 24GB | 18GB | 24GB card |
| 13B-14B | 45GB | 32GB | A100 80GB |
| 32B | 108GB | 80GB | H200 141GB with caching |
| 70B | 200GB+ | 160GB | 2x H200 without caching |

## 2. Rent and set up

```bash
uv run bruno-vast create H200 1
uv run bruno-vast list
uv run bruno-vast setup
uv run bruno-vast exec "df -h /workspace"
uv run bruno-vast exec "which bruno"
```

Startup takes 5-10 minutes, and SSH can fail until then. Wait 15 minutes before replacing an instance.

If the install fails, upload a wheel:

```bash
uv build
scp -P <PORT> dist/bruno_ai-*.whl root@<HOST>:/workspace/
uv run bruno-vast exec "pip install /workspace/bruno_ai-*.whl"
```

## 3. Two-trial test

```bash
uv run bruno-vast exec "tmux new-session -d -s bruno-test 'export HF_HOME=/workspace/.cache/huggingface; cd /workspace; bruno --model <MODEL> --auto-select true --auto-select-path /workspace/models/test --storage sqlite:////workspace/bruno_test.db --study-name test --n-trials 2 2>&1 | tee /workspace/bruno_test.log'"
```

- [ ] The log shows `Running trial 2 of 2`
- [ ] MoE models show `MoE Architecture Detected`
- [ ] The log shows `Model saved to`
- [ ] No errors and no out of memory
- [ ] `/workspace/models/test` deleted to free the disk

## 4. Full run

```bash
uv run bruno-vast exec "tmux new-session -d -s bruno 'export HF_HOME=/workspace/.cache/huggingface; cd /workspace; bruno --model <MODEL> --auto-select true --auto-select-path /workspace/models/<NAME>-bruno --storage sqlite:////workspace/bruno_study.db --study-name <NAME> --n-trials 200 2>&1 | tee /workspace/bruno.log'"
uv run bruno-vast watch
```

To resume, run the same command again. For another model or other settings, use a new `--study-name`. bruno stops if the settings don't match the finished trials of the study.

## 5. Download and try it

- [ ] The log shows `Model saved to`
- [ ] `uv run bruno-vast models` lists the model
- [ ] `uv run bruno-vast download <NAME>-bruno`
- [ ] The local files have the same size as on the instance
- [ ] `bruno chat --model ./models/<NAME>-bruno` answers a prompt the original refuses
- [ ] `uv run bruno-vast stop`, or `terminate <ID>` to delete the instance

To upload it, see [HUGGINGFACE_DEPLOYMENT_GUIDE.md](HUGGINGFACE_DEPLOYMENT_GUIDE.md).

## Out of memory

When editing or scoring a trial runs out of GPU memory, bruno skips the trial, halves the batch size and goes on with the next one. The run stops at the third time, or at once if the model itself cannot be loaded again. Finished trials are kept, so the same command resumes the run.

| Problem | Try |
|---------|-----|
| Out of memory while loading or caching weights | `--cache-weights false` |
| Out of memory while finding the batch size | `--batch-size 4` |
| Out of memory during trials | `--batch-size 1`, or `--refusal-check-tokens 20` with a new `--study-name` |
| `Killed` with no other message | System RAM is full, not GPU memory |
| `No space left on device` | The disk is full, not memory |

## Moonlight-16B-A3B-Instruct

- An A100 80GB ran out of memory. An H200 141GB worked.
- It needs `pip install tiktoken`.
- It ran with transformers 4.51.0. Version 5.0.0 failed, and bruno now needs 5.15.0 or later. The current bruno has not been run with this model.

## Runs so far

| Model | Date | Result | GPU | Cost | Notes |
|-------|------|--------|-----|------|-------|
| Qwen2.5-7B-Instruct | Feb 2026 | Partial | 4x RTX 4090 | ~$15 | Still moralizes. `--orthogonalize-directions` was off |
| Qwen2.5-Coder-32B-Instruct | Feb 2026 | Success | H200 | ~$25 | Trial 173, 0 refusals, KL 0.26 |
| Moonlight-16B-A3B-Instruct | Feb 2026 | Published | H200 | Not recorded | Refusals 100% to 41% |
