# Bruno Cloud GPU Workflow

This document covers cloud GPU deployment for bruno on Vast.ai and RunPod.

---

## CRITICAL: Storage Requirements

**ALWAYS calculate disk requirements BEFORE creating an instance!**

### Storage Calculation Formula

```
Required Disk = (Source Model Size × 2) + 20GB buffer
```

### Quick Reference Table

| Model Size | Source Model | Output Model | Buffer | **Minimum** | **Recommended** |
|------------|--------------|--------------|--------|-------------|------------------|
| 7B-8B | ~15 GB | ~15 GB | 20 GB | 50 GB | **100 GB** |
| 14B | ~30 GB | ~30 GB | 20 GB | 80 GB | **150 GB** |
| **32B** | **~65 GB** | **~65 GB** | **20 GB** | **150 GB** | **200 GB** |
| 70B-72B | ~140 GB | ~140 GB | 20 GB | 300 GB | **400 GB** |

### Qwen2.5-Coder-32B Breakdown

| Item | Size |
|------|------|
| Source model (Qwen2.5-Coder-32B-Instruct) | ~65 GB |
| Abliterated model output | ~65 GB |
| Optuna SQLite database | ~1 GB |
| HuggingFace cache | ~5 GB |
| System/logs/misc | ~5 GB |
| **TOTAL** | **~141 GB** |

**DEFAULT 100GB IS NOT ENOUGH!** Use **200GB minimum** for 32B models.

### What Happens When You Exceed Quota

1. Training completes successfully
2. Model is saved to disk
3. Disk usage exceeds quota (e.g., 116GB > 100GB limit)
4. Instance stops with "Disk quota exceeded" error
5. **YOU CANNOT:**
   - Start the instance
   - SSH into the instance
   - Run `vastai execute` commands (returns null)
   - Use `vastai copy` (requires running instance)
   - Delete files to free space
   - Increase the quota
6. **ALL DATA IS PERMANENTLY LOST**

---

## NEW: Layer-Wise Weight Caching (v1.2.0+)

**Major Performance Improvement for 32B+ Models**

### What Changed

**Previously (v1.1.x and earlier):**
- 32B models required `--cache-weights false` due to OOM
- Disk reload took 60-120s per trial
- 200-trial run took 13-15 hours total
- Cost: ~$28-32 on H200 @ $2.14/hr

**Now (v1.2.0+):**
- 32B models can use `--cache-weights true` without OOM!
- Cached reload takes 10-15s per trial
- 200-trial run takes 9-11 hours total
- Cost: ~$19-24 on H200 @ $2.14/hr
- **Saves 3-4 hours and $6-8 per run**

### How It Works

**Layer-wise selective caching:**
- Only caches abliterable components (attn.o_proj, mlp.down_proj)
- Reduces cache memory by 55-75% vs full state_dict
- 32B model: 62GB + 28GB cache = 90GB (fits on 141GB H200)

**Memory breakdown (32B on H200):**
| Component | Size | Notes |
|-----------|------|-------|
| Model weights | 62GB | Model loaded in memory |
| Layer-wise cache | 28GB | **NEW - was 62GB full cache** |
| HuggingFace cache | 5-10GB | Disk cache for model files |
| Working memory | 10GB | Activations, gradients, etc. |
| **Total** | **~105-110GB** | **Fits on 141GB GPU!** |

### Training Impact

**Per-Trial Performance:**
- Trial setup: 5s (unchanged)
- Direction extraction: 15-20 min (unchanged)
- **Model reload: 10-15s** (was 60-120s)
- Evaluation: 30-45s (unchanged)
- **Total per trial: ~2 min** (was ~3 min)

**200-Trial Run:**
| Metric | Without Caching | With Layer-Wise Caching | Improvement |
|--------|----------------|------------------------|-------------|
| Reload time total | 3.3-6.7 hours | 33-50 minutes | **6-12x faster** |
| Total optimization time | 13-15 hours | 9-11 hours | **30% faster** |
| H200 cost @ $2.14/hr | ~$28-32 | ~$19-24 | **Save $6-8** |

### Usage

```bash
# 32B model - caching now enabled! (v1.2.0+)
bruno --model Qwen/Qwen2.5-Coder-32B-Instruct \
  --cache-weights true \
  --n-trials 200

# Cache statistics logged on creation:
# * Cache size: 28.4 GB (14,874,368,000 params, 43.2% of model)
```

**When to disable caching:**
- GPU has <100GB memory (rare)
- OOM during cache creation (will see clear error message)
- Only needed for extreme memory constraints

### Error Handling

Cache creation and restoration now have comprehensive error detection:
- **OOM detection:** "Insufficient memory to create weight cache. Try --cache-weights false"
- **Shape mismatch:** "Shape mismatch at layer 12, component 'attn.o_proj'"
- **Architecture incompatibility:** "Required component 'attn.o_proj' not found"

All errors include specific layer/component/matrix context for easy debugging.

---

## Working Commands (USE THESE!)

The `bruno-vast` CLI (Python) works. The PowerShell scripts have issues from bash.

### Primary Commands (bruno-vast CLI)

```bash
# List instances
uv run bruno-vast list

# Create instance (H200 for 32B model)
uv run bruno-vast create H200 1

# Setup bruno on instance
uv run bruno-vast setup

# Run abliteration with RESUME SUPPORT
uv run bruno-vast exec "export HF_HOME=/workspace/.cache/huggingface && cd /workspace && nohup bruno --model Qwen/Qwen2.5-Coder-32B-Instruct --auto-select true --auto-select-path /workspace/models/Qwen2.5-Coder-32B-Instruct-bruno --storage sqlite:////workspace/bruno_study.db --study-name qwen32b-abliteration > /workspace/bruno.log 2>&1 &"

# Monitor progress
uv run bruno-vast watch
uv run bruno-vast progress

# Check status
uv run bruno-vast status

# View logs
uv run bruno-vast exec "tail -100 /workspace/bruno.log"

# Stop instance (save money)
uv run bruno-vast stop

# Start stopped instance
uv run bruno-vast start

# Download model when complete
uv run bruno-vast download Qwen2.5-Coder-32B-Instruct-bruno
```

### Direct vastai CLI (When bruno-vast Fails to Find GPUs)

**Problem:** `bruno-vast create` may report "No offers available" even when GPUs exist.

**Solution:** Use direct `vastai` CLI as fallback:
```bash
# Search for H200 with 200GB disk
vastai search offers "gpu_name=H200 disk_space>=200 rentable=true" --order dph_total

# Create instance with specific offer ID
vastai create instance <OFFER_ID> --disk 200 --image pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel

# Then use bruno-vast for setup/monitoring
uv run bruno-vast list
uv run bruno-vast setup
```

### Direct SSH Commands (When bruno-vast Fails)

```bash
# Get instance info
vastai show instances --raw | grep -E '"id":|"ssh_host":|"ssh_port":|"actual_status"'

# Install bruno on running instance (replace PORT with actual port)
ssh -o StrictHostKeyChecking=no -p PORT root@ssh4.vast.ai 'pip install git+https://github.com/quanticsoul4772/bruno.git'

# Start training with ALL required flags
ssh -o StrictHostKeyChecking=no -p PORT root@ssh4.vast.ai '
  export HF_TOKEN=YOUR_TOKEN
  export HF_HOME=/workspace/.cache/huggingface
  cd /workspace
  nohup bruno \
    --model Qwen/Qwen2.5-Coder-32B-Instruct \
    --auto-select true \
    --auto-select-path /workspace/models/Qwen2.5-Coder-32B-Instruct-bruno \
    --storage sqlite:////workspace/bruno_study.db \
    --study-name qwen32b-abliteration \
    --cache-weights true \
    > /workspace/bruno.log 2>&1 &
  echo "Started PID: $!"
'

# Monitor logs
ssh -o StrictHostKeyChecking=no -p PORT root@ssh4.vast.ai 'tail -f /workspace/bruno.log'

# Check if bruno is running
ssh -o StrictHostKeyChecking=no -p PORT root@ssh4.vast.ai 'ps aux | grep bruno | grep -v grep'

# Check progress
ssh -o StrictHostKeyChecking=no -p PORT root@ssh4.vast.ai 'tail -50 /workspace/bruno.log'
```

---

## Vast.ai CLI Reference (bruno-vast)

Bruno includes a dedicated Python CLI for Vast.ai with a rich terminal dashboard.

### Installation

```bash
# Install bruno with Vast.ai support
pip install bruno-ai fabric rich
```

### Configuration

Set your Vast.ai API key:

```bash
# Option 1: Environment variable
export VAST_API_KEY="your-api-key"

# Option 2: .env file in project directory
echo 'VAST_API_KEY="your-api-key"' > .env
```

Get your API key from: https://cloud.vast.ai/account/

### GPU Tiers

| Tier | VRAM | Max Price | Best For |
|------|------|-----------|----------|
| RTX_4090 | 24GB | $1.00/hr | 7B-8B models |
| A6000 | 48GB | $1.50/hr | 14B-30B models |
| A100_40GB | 40GB | $2.00/hr | 14B-32B models |
| A100_80GB | 80GB | $3.50/hr | 32B-70B models |
| A100_SXM | 80GB | $4.00/hr | 70B+ (fastest) |
| H100 | 80GB | $6.00/hr | 32B (no cache) or 70B+ |
| H200 | 141GB | $8.00/hr | **32B with cache** (recommended) |

### Command Reference

```bash
# Instance Management
bruno-vast create TIER [NUM_GPUS]  # Create instance
bruno-vast list                     # List your instances
bruno-vast start [ID]               # Start stopped instance
bruno-vast stop [ID]                # Stop (pause billing)
bruno-vast terminate ID             # Destroy permanently

# Setup & Execution
bruno-vast setup [ID]               # Install bruno
bruno-vast run MODEL [ID]           # Run abliteration
bruno-vast exec "command" [ID]      # Run any command
bruno-vast connect [ID]             # Interactive SSH

# Monitoring
bruno-vast status [ID]              # GPU status snapshot
bruno-vast progress [ID]            # Check abliteration progress
bruno-vast watch [ID]               # Live dashboard (Ctrl+C to exit)

# Models
bruno-vast models [ID]              # List saved models
bruno-vast download [MODEL] [ID]    # Download model locally

# Info
bruno-vast tiers                    # Show GPU tier info
bruno-vast gpus TIER                # Search available GPUs
bruno-vast visualize [STUDY]        # Plot an Optuna study
```

### Live Dashboard

The `bruno-vast watch` command shows a live dashboard:

```
┌─────────────────────────────────────────────────────────────────┐
│                  VAST.AI ABLITERATION DASHBOARD                  │
├─────────────────────────────────────────────────────────────────┤
│ Instance: 12345678  │  Time: 14:32:15  │  Watch: 01:23:45       │
├─────────────────────┬───────────────────────────────────────────┤
│ Process             │ GPUs                                      │
│ Status: ● RUNNING   │ GPU   Util   VRAM           Temp   Power  │
│ Model: Qwen/Qwen2.5 │ 0     63%    69.6/80GB      45°C   250W   │
│ Runtime: 165:33     │ 1     64%    72.7/80GB      47°C   245W   │
│ CPU: 110%           │                                           │
├─────────────────────┴───────────────────────────────────────────┤
│ Output Models                                                    │
│ (No models saved yet)                                            │
├─────────────────────────────────────────────────────────────────┤
│ Disk: 45G/150G (30% used)  │  Refresh: 10s  │  Ctrl+C to exit   │
└─────────────────────────────────────────────────────────────────┘
```

### Model Size Guidelines

| Model Size | Recommended Setup |
|------------|-------------------|
| 7B-8B | 1x RTX_4090 |
| 14B | 1x A100_80GB |
| 32B | 1x H200 |
| 70B-72B | 2x H200, without caching |

---

## Resume Support (CRITICAL!)

The `--storage sqlite:////workspace/bruno_study.db --study-name qwen32b-abliteration` flags enable resume:

- SQLite database persists on `/workspace`
- If training stops, restart instance and run same command
- Optuna automatically detects existing study and continues

### Resume After Interruption

```bash
# 1. Check if instance is still running
uv run bruno-vast list

# 2. If stopped, restart it
uv run bruno-vast start

# 3. Wait for instance to start (~30 seconds)

# 4. Re-run the SAME command - it will RESUME automatically
uv run bruno-vast exec "export HF_HOME=/workspace/.cache/huggingface && cd /workspace && nohup bruno --model Qwen/Qwen2.5-Coder-32B-Instruct --auto-select true --auto-select-path /workspace/models/Qwen2.5-Coder-32B-Instruct-bruno --storage sqlite:////workspace/bruno_study.db --study-name qwen32b-abliteration > /workspace/bruno.log 2>&1 &"

# 5. Verify it's running and resumed
uv run bruno-vast progress
```

---

## After Training Completes

```bash
# 1. Check for completed model
uv run bruno-vast models

# 2. Download model to local machine (~60GB, may take 30+ min)
uv run bruno-vast download Qwen2.5-Coder-32B-Instruct-bruno

# Alternative: Use rsync for resumable download
rsync -avz --progress -e "ssh -p PORT" root@ssh4.vast.ai:/workspace/models/Qwen2.5-Coder-32B-Instruct-bruno/ ./qwen32b-abliterated/

# 3. STOP THE INSTANCE (stop billing!)
uv run bruno-vast stop
```

### Downloading Models from Vast.ai

**THREE OPTIONS - USE WHAT WORKS:**

1. **Direct rsync from WSL (MOST RELIABLE)**:
   ```bash
   # From WSL Ubuntu terminal:
   cd /mnt/c/Development/Projects/bruno
   mkdir -p ./models/downloaded-model
   rsync -avz --progress -e "ssh -o StrictHostKeyChecking=no -p PORT" root@ssh1.vast.ai:/workspace/models/Qwen2.5-Coder-32B-Instruct-bruno/ ./models/downloaded-model/
   ```

2. **PowerShell script**: `.\runpod.ps1 vast-download-model` (from the `scripts/` folder)

3. **Python CLI**: `bruno-vast download`

**SSH Key Issues from WSL:**
WSL has its own SSH keys separate from Windows. If you get "Permission denied (publickey)":
```bash
mkdir -p ~/.ssh && chmod 700 ~/.ssh
cp /mnt/c/Users/YOUR_WINDOWS_USERNAME/.ssh/id_rsa ~/.ssh/
chmod 600 ~/.ssh/id_rsa
```

---

## Creating Instances with Correct Disk Size

### Using vastai CLI directly (RECOMMENDED)

```bash
# First, find an offer with sufficient disk
vastai search offers "num_gpus=4 gpu_name=RTX_4090 disk_space>=200 rentable=true" --raw

# Then create with specific disk size
vastai create instance OFFER_ID --disk 200 --image pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel --onstart-cmd "pip install git+https://github.com/quanticsoul4772/bruno.git"
```

### Prevention Checklist

Before creating ANY cloud instance for training:

- [ ] Calculate required storage: `(model_size × 2) + 20GB`
- [ ] Verify offer has sufficient disk space
- [ ] Create instance with explicit `--disk` parameter
- [ ] After instance starts, verify disk size: `df -h /workspace`
- [ ] Monitor disk usage during training
- [ ] Download model IMMEDIATELY when training completes
- [ ] Never treat cloud instance storage as your only copy

### Monitoring Disk During Training

```bash
# Check disk usage
ssh -p PORT root@HOST 'df -h /workspace'

# Check what's using space
ssh -p PORT root@HOST 'du -sh /workspace/*'

# Watch disk usage in real-time
ssh -p PORT root@HOST 'watch -n 60 df -h /workspace'
```

---

## Troubleshooting

### Common Issues

**"No instance ID found"**
```bash
uv run bruno-vast list  # Check if instance exists
uv run bruno-vast create H200 1  # Create new if needed
```

**SSH Connection Issues**
- **Initial deployment takes 3-5 minutes** for multi-GPU instances (NOT 30 seconds!)
- The "Wait ~30 seconds" note refers to REBOOTS, not initial deployment
- Wait for status to change from "loading" to "running" before attempting SSH
- Run `uv run bruno-vast list` to check status - look for "running" in Status column
- Only after status is "running", wait another 30-60 seconds for SSH to be ready
- **DO NOT** try setup commands while instance is still "loading" - they will fail

**"bruno command not found"**
```bash
ssh -o StrictHostKeyChecking=no -p PORT root@ssh4.vast.ai 'pip install git+https://github.com/quanticsoul4772/bruno.git'
```

**pip install breaks transformers/PyTorch**
```bash
# Solution: Reinstall correct transformers version
ssh -p PORT root@ssh4.vast.ai 'pip install "transformers>=5.15.0"'

# Prevention: Never use --force-reinstall, use regular pip install --upgrade
```

**Training Not Resuming**
```bash
# Check that the SQLite database exists
ssh -p PORT root@HOST 'ls -la /workspace/*.db'
```

**GPU Out of Memory (OOM) on 32B+ Models**

**RESOLVED in v1.2.0+** - Layer-wise caching now enables weight caching for 32B models!

**⚠️ CRITICAL: H100 80GB vs H200 141GB**

| GPU | VRAM | 32B + Cache (92GB) | Recommendation |
|-----|------|-------------------|----------------|
| **H100 80GB** | 80GB | ❌ Does NOT fit | Use `--cache-weights false` |
| **H200 141GB** | 141GB | ✅ Fits | Use `--cache-weights true` |

```bash
# H200 141GB - USE THIS for 32B with caching
bruno --model Qwen/Qwen2.5-Coder-32B-Instruct \
  --cache-weights true \
  --n-trials 200

# H100 80GB - Must disable caching (slower but works)
bruno --model Qwen/Qwen2.5-Coder-32B-Instruct \
  --cache-weights false \
  --n-trials 200

# Benefits of caching (H200 only for 32B):
# - 6-12x faster reload (10-15s vs 60-120s disk)
# - Saves 3-4 hours per 200-trial run
# - Cache memory reduced 55-75% (28GB vs 62GB)
```

### SSH Authentication Failures

**Root Causes & Solutions:**

1. **SSH agent not running** - The key exists but isn't loaded:
   ```bash
   eval $(ssh-agent -s)
   ssh-add ~/.ssh/id_ed25519
   ```

2. **Key permissions wrong** - Must be 600:
   ```bash
   chmod 600 ~/.ssh/id_ed25519
   ```

3. **Key not attached to instance** - Even if registered on account:
   ```bash
   vastai attach ssh INSTANCE_ID "$(cat ~/.ssh/id_ed25519.pub)"
   ```

4. **Instance needs reboot** - After attaching SSH key:
   ```bash
   vastai reboot instance INSTANCE_ID
   # Wait 30-60 seconds for reboot
   ```

5. **Wrong instance/port** - After reboot, port may change:
   ```bash
   uv run bruno-vast list  # Get new SSH details
   ```

6. **Fabric vs direct SSH** - If `bruno-vast` fails but direct SSH works:
   ```bash
   ssh -i ~/.ssh/id_ed25519 -o StrictHostKeyChecking=no -p PORT root@ssh1.vast.ai "command"
   ```

**Debugging SSH Issues:**
```bash
# Check if key is loaded
ssh-add -l

# Check keys registered on Vast.ai
vastai show ssh-keys

# Test with verbose output
ssh -vvv -i ~/.ssh/id_ed25519 -p PORT root@ssh1.vast.ai "echo test" 2>&1 | tail -30

# Compare key fingerprints
ssh-keygen -lf ~/.ssh/id_ed25519.pub  # Local key
vastai show ssh-keys                   # Remote key
```

**Full Recovery Workflow:**
```bash
# 1. Start SSH agent and add key
eval $(ssh-agent -s) && ssh-add ~/.ssh/id_ed25519

# 2. Verify key is on Vast.ai
vastai create ssh-key "$(cat ~/.ssh/id_ed25519.pub)" 2>/dev/null || echo "Key exists"

# 3. Get instance ID
INSTANCE_ID=$(uv run bruno-vast list 2>/dev/null | grep -oP '\d{8}' | head -1)

# 4. Attach key to instance
vastai attach ssh $INSTANCE_ID "$(cat ~/.ssh/id_ed25519.pub)"

# 5. Reboot instance
vastai reboot instance $INSTANCE_ID

# 6. Wait and get new SSH details
sleep 45
uv run bruno-vast list

# 7. Test connection
ssh -o StrictHostKeyChecking=no -p NEW_PORT root@ssh1.vast.ai "echo SUCCESS"
```

---

## Pain Points & Resolutions

### ⛔ CATASTROPHIC: Disk Quota Data Loss

**Problem:** Vast.ai instance exceeded disk quota (100GB). Instance stopped and **ALL training data was lost** - 200 trials of Qwen2.5-Coder-32B abliteration (~$15 GPU cost, 6+ hours).

**Root Cause:** Default Vast.ai disk is 100GB. A 32B model requires ~141GB.

**Resolution:** Always use **200GB minimum** for 32B models.

### SSH Key Not Recognized on New Pods (RunPod)

**Problem:** SSH authentication fails with "Permission denied (publickey)".

**Resolution:** Add your SSH public key to RunPod account settings (Settings → SSH Keys) BEFORE creating pods.

### Bruno Crashes with EOFError in Non-Interactive Mode

**Problem:** When running bruno via `nohup`, it crashes from `prompt_toolkit` because there's no TTY.

**Resolution:** Use `--auto-select true` flag for non-interactive operation.

### PowerShell Scripts Fail from Bash

**Problem:** Running `.ps1` scripts from bash fails with syntax errors.

**Resolution:** Use direct SSH commands or `bruno-vast` CLI instead.

### pip install --force-reinstall Breaks Environment

**Problem:** After `--force-reinstall`, bruno fails with "Could not import module".

**Resolution:** Run `pip install "transformers>=5.15.0"`. Prevention: Never use `--force-reinstall`.

### Instance Stop vs Process Kill

**Problem:** Stopping a Vast.ai instance KILLS running processes immediately.

**Resolution:** Check `bruno-vast watch` for saved models before stopping.

---

## RunPod Workflow (Alternative)

### Initial Setup (One-Time)

Run the PowerShell commands in this section from the `scripts/` folder.

```powershell
# 1. Install WSL (requires admin PowerShell, then reboot)
wsl --install

# 2. Install runpodctl CLI
.\runpod.ps1 install-runpodctl

# 3. Configure API key
# Set $RUNPOD_API_KEY in runpod.ps1

# 4. Add SSH key to RunPod (Settings → SSH Keys)

# 5. Verify all tools
.\runpod.ps1 check-tools
```

### Quick Start

```powershell
.\runpod.ps1 create-pod                      # Create pod
.\runpod.ps1 setup                           # Install bruno
.\runpod.ps1 run Qwen/Qwen3-4B-Instruct-2507 # Abliterate
.\runpod.ps1 stop-pod                        # Stop when done
```

### Command Reference

```powershell
# Setup & Tools
.\runpod.ps1 install-runpodctl  # Download runpodctl CLI
.\runpod.ps1 check-tools        # Verify WSL, runpodctl, SSH, API key

# Pod Management
.\runpod.ps1 create-pod     # Create and start pod
.\runpod.ps1 list-pods      # Show all pods
.\runpod.ps1 get-ssh        # Get SSH connection info
.\runpod.ps1 start-pod      # Restart stopped pod
.\runpod.ps1 stop-pod       # Stop (pause billing)
.\runpod.ps1 terminate-pod  # Delete permanently

# Core Commands
.\runpod.ps1 setup          # Install bruno on pod
.\runpod.ps1 test           # Run quick test (Qwen3-4B)
.\runpod.ps1 run <model>    # Process any model
.\runpod.ps1 status         # GPU status (nvidia-smi)
.\runpod.ps1 progress       # Check abliteration progress
.\runpod.ps1 exec 'cmd'     # Run any command

# Advanced
.\runpod.ps1 connect        # Interactive SSH
.\runpod.ps1 monitor        # Live GPU stats
```

### Cost Optimization

| Task | RTX 4090 Cost |
|------|---------------|
| Setup | $0.05 (~10 min) |
| Qwen3-4B | $0.09 (~15 min) |
| Llama-8B | $0.17 (~30 min) |
| Total session | ~$0.30 |

---

## Running Experiments

Bruno includes an experiments framework for testing new behavioral directions.

### Verbosity Spike Experiment

```bash
# 1. Create local datasets
python experiments/verbosity/load_local_dataset.py

# 2. Copy verbosity config
cp experiments/verbosity/config.verbosity.toml config.toml

# 3. Run bruno (use Qwen - not gated)
bruno --model Qwen/Qwen2.5-7B-Instruct --auto-select true \
    --auto-select-path ./models/Qwen2.5-7B-Instruct-heretic

# 4. Evaluate verbosity change (use 4-bit quantization for 8GB VRAM)
python experiments/verbosity/test_comparison_4bit.py
```

See `experiments/verbosity/README.md` for detailed instructions.

---

## Configuration Details

### Training Config (configs/config-qwen32b.toml)
- **Trials:** 100
- **Batch size:** 4
- **Max response length:** 150
- **Startup trials:** 25
- **Training data:** 500 harmless + 300 harmful prompts
- **Eval data:** 200 harmless + 150 harmful prompts

### Hardware
- **GPU:** 4x RTX 4090 (96GB total VRAM)
- **Cost:** ~$1.40-1.60/hr
- **Total estimated cost:** ~$21-24 for 100 trials
- **Runtime:** about 15 hours for 100 trials. [LESSONS_LEARNED.md](LESSONS_LEARNED.md) lists ~30-35 hours for 200 trials.

### Critical Flags for Resume Support
```
--storage sqlite:////workspace/bruno_study.db
--study-name qwen32b-abliteration
```

---

## Files Reference

| File | Purpose |
|------|---------|
| `scripts/start-abliteration.ps1` | One-command quick start for Qwen32B training |
| `scripts/runpod.ps1` | All cloud GPU commands (Vast.ai and RunPod) |
| `configs/config-qwen32b.toml` | Optimized config for Qwen2.5-Coder-32B |
| `.env` | API keys (VAST_API_KEY, HF_TOKEN) |
| `WORKFLOW.md` | This document |
| `CLAUDE.md` | AI assistant instructions |
