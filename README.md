# Qwen2.5-VL-3B OCR + Q&A

High-performance vision-language model for text extraction and image Q&A, optimized for **RTX 3070 8GB VRAM**.

## 📖 Usage

### Quick Start (Docker)

**1. Setup HuggingFace Token** (Get from https://huggingface.co/settings/tokens)
```powershell
$env:HF_TOKEN = "your_token_here"
# Or copy .env.example to .env and edit
```

**2. Build Docker Image** (20-30 min first time)
```powershell
cd path\to\ocr-extractor
docker build -f .devcontainer/Dockerfile -t ocr-qwen2.5-vl-3b:latest .
```

**3. Create HuggingFace Cache & Run Container (# Benefit : Model loads once, subsequent inferences are instant ~ 2-3s each ^)**

```powershell
mkdir "$env:USERPROFILE\.cache\huggingface"
```
#### Start container with shell
    docker run -it --rm --gpus all  `
      -v "$env:USERPROFILE\.cache\huggingface:/home/vscode/.cache/huggingface" `
      -v "${PWD}:/workspace" `
      -e CUDA_VISIBLE_DEVICES=0 `
      -e HF_TOKEN=$env:HF_TOKEN `
      ocr-qwen2.5-vl-3b:latest  `
      bash

#### Verify GPU
    nvidia-smi

#### Extract Text & Answer Questions inside container (Recommended)
    
> ### Method 1 : Interactive
    python inference.py

> ### Method 2 : Run multiple commands isolated
    
  #### Extract all text from one file
    python inference.py --image images/order.png --task extract

  #### Answer specific question from context from one file.
    python inference.py --image images/order.png --task qa --query "What is the total amount?"

> ### Method 3 : Batch process and answer specific question from context.
    python /workspace/inference.py --dir images

### Running Without Docker (Native Windows/WSL2)

If you prefer not to use containers:

**1. Install CUDA Toolkit 12.4**: Download from https://developer.nvidia.com/cuda-12-4-0-download-archive

**2. Install cuDNN for CUDA 12.x**: Add to PATH after installation.

**3. Create Python Virtual Environment**:
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

**4. Run Inference**:
```powershell
python inference.py --image images/order.png --task extract
```

> **Note**: Docker approach is recommended for reproducibility and avoiding system-level CUDA conflicts.

## 🔧 Configuration

All parameters can be configured via environment variables or `.env` file:

```bash
# Copy the example and edit
cp .env.example .env
```

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `HF_TOKEN` | *(required)* | HuggingFace API token |
| `MODEL_ID` | `Qwen/Qwen2.5-VL-3B-Instruct` | HuggingFace model ID |
| `MODEL_DTYPE` | `float16` | Data type: `float16` or `bfloat16` |
| `MAX_NEW_TOKENS` | `256` | Max tokens for extraction (128=fast, 512=detailed) |
| `MAX_QA_TOKENS` | `1024` | Max tokens for Q&A answers (512/1024/2048) |
| `MAX_IMAGE_SIZE` | `672` | Max image dimension (512=fast, 896=detailed) |
| `BATCH_SIZE` | `1` | Batch size (keep 1 for 8GB GPU) |
| `CONTEXT_FILE` | `./context/extracted_context.json` | File for storing extracted data |
| `LOG_DIR` | `./logs` | Directory for log files |
| `LOG_LEVEL` | `INFO` | Logging level: DEBUG, INFO, WARNING, ERROR |
| `CUDA_VISIBLE_DEVICES` | `0` | GPU device index(es) to use |
| `PYTORCH_CUDA_ALLOC_CONF` | `max_split_size_mb:128` | CUDA memory allocation config |

### Example .env for RTX 3070 8GB

```env
HF_TOKEN=your_token_here
MODEL_ID=Qwen/Qwen2.5-VL-3B-Instruct
MODEL_DTYPE=float16
MAX_NEW_TOKENS=256
MAX_QA_TOKENS=1024
MAX_IMAGE_SIZE=672
BATCH_SIZE=1
CONTEXT_FILE=./context/extracted_context.json
LOG_DIR=./logs
LOG_LEVEL=INFO
```

### Example .env for Larger GPU (12GB+)

```env
HF_TOKEN=your_token_here
MODEL_ID=Qwen/Qwen2-VL-7B-Instruct
MODEL_DTYPE=float16
MAX_NEW_TOKENS=512
MAX_QA_TOKENS=2048
MAX_IMAGE_SIZE=1024
BATCH_SIZE=1
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for GPU-specific configurations.

### Optimization Settings (RTX 3070 8GB)

| Optimization | Value | Benefit |
|---|---|---|
| **Data Type** | `float16` | 50% VRAM savings (~5.5 GB model) |
| **Flash Attention 2** | Enabled | 2-3x faster attention |
| **Torch Compile** | Enabled | 10-30% speedup after warmup |
| **KV Cache** | Enabled | Faster token generation |
| **Image Size** | 672px (configurable) | Balance of quality vs VRAM |
| **Max Tokens** | 256 (extract) / 1024 (Q&A) | Configurable in `.env` |
| **Batch Size** | 1 | Fixed for 8GB GPU |
| **VRAM Optimization** | `max_split_size_mb:128` | Reduces memory fragmentation |

**Alternative Models**: `Qwen/Qwen2-VL-7B` (12GB+ GPU), `microsoft/phi-3.5-vision-instruct` (smaller)

## 📁 Project Structure

| File | Purpose |
|------|---------|
| `inference.py` | Main script: load model, extract text, answer Q&A, interactive session |
| `.devcontainer/Dockerfile` | Multi-stage build: CUDA 12.4, Python 3.10, PyTorch + Flash Attention 2 |
| `.devcontainer/devcontainer.json` | VS Code dev container config with GPU support |
| `requirements.txt` | Python dependencies |
| `.env.example` | Template for HuggingFace token and environment variables |
| `ARCHITECTURE.md` | Performance analysis and optimization details |

### Docker Build Stages

The Dockerfile uses multi-stage builds for efficient caching:

| Stage | Description | Cache Benefit |
|-------|-------------|---------------|
| `base` | System packages, Python 3.10 | Rarely changes |
| `pytorch` | PyTorch 2.6.0 + CUDA 12.4 | Cached unless version changes |
| `transformers` | ML libraries (transformers, accelerate) | Cached unless versions change |
| `flash_attn` | Flash Attention 2 (compiled from source) | Cached after first build |
| `final` | Runtime configuration | Minimal layer |

**Build time**: First build ~20-30 min (Flash Attention compilation), subsequent builds ~1-2 min (cached).

## 💻 API Usage (Python)

```python
from inference import setup_model, infer
import torch

# Load model once
processor, model = setup_model(
    model_id="Qwen/Qwen2.5-VL-3B-Instruct",
    dtype=torch.float16,
    device="cuda"
)

# Extract text from image
result = infer(
    processor, model,
    image_path="images/order.png",
    query="Extract all text visible in this image.",
    dtype=torch.float16,
    device="cuda"
)
print(result)

# Ask questions about image
answer = infer(
    processor, model,
    image_path="images/invoice.png",
    query="What is the total amount?",
    dtype=torch.float16,
    device="cuda"
)
print(answer)
```

## 🐛 Troubleshooting

### CUDA Out of Memory
```python
# Edit inference.py CONFIG:
"max_image_size": 512,  # Reduce from 672
"max_new_tokens": 128,  # Reduce from 256
```
Also check `nvidia-smi` for other GPU processes and close heavy apps.

### Model Not Found / Slow First Run
- Model downloads on first use from HuggingFace (~7GB)
- Ensure stable internet connection
- Verify cache mount: `-v ~/.cache/huggingface:/home/vscode/.cache/huggingface`

### GPU Not Detected in Container
```powershell
# Verify NVIDIA driver on host
nvidia-smi

# Enable GPU in Docker Desktop: Settings → Resources → GPU
# Test Docker GPU access
docker run --rm --gpus all nvidia/cuda:12.4.1-runtime-ubuntu22.04 nvidia-smi
```

### Permission Denied Errors
Container runs as `vscode` user. Run as root if needed:
```bash
docker run --rm --gpus all -u root \
  -v $HOME/.cache/huggingface:/home/vscode/.cache/huggingface \
  -v $(pwd):/workspace \
  -e HF_TOKEN=$HF_TOKEN \
  ocr-qwen2.5-vl-3b:latest bash
```

### Flash Attention Build Fails
If `flash-attn` fails to compile, SDPA fallback is safe. To manually install:
```bash
# Inside container
pip install flash-attn --no-build-isolation
```

## 📚 Documentation

- **[ARCHITECTURE.md](ARCHITECTURE.md)** - Performance analysis and optimizations
- **[PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)** - Complete project documentation and decisions

## ✅ Getting Started Checklist

- [ ] Get HuggingFace token from https://huggingface.co/settings/tokens
- [ ] Build Docker image
- [ ] Create cache directory
- [ ] Test GPU inside container (`nvidia-smi`)
- [ ] Run inference on your images
- [ ] (Optional) Integrate into your application
- [ ] (Optional) Fine-tune on custom data

## 🔗 References

- [Qwen2.5-VL Model](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)
- [Flash Attention 2](https://github.com/Dao-AILab/flash-attention)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Transformers Library](https://huggingface.co/docs/transformers)

## 📝 License

This setup uses:
- **Qwen2.5-VL**: Alibaba Qwen Team (Apache 2.0)
- **PyTorch**: Meta (BSD-3)
- **Transformers**: Hugging Face (Apache 2.0)
- **Flash Attention 2**: Dao-AILab (BSD-3)

Check individual licenses before production use.

## 🎯 Performance Tips

1. **First run slower**: Torch compile adds ~30s warmup, then 10-30% faster
2. **Use 672px images**: Best balance of speed and accuracy
3. **Check logs**: All runs logged with timing breakdowns
4. **Monitor VRAM**: Peak usage shown in logs, typically 6.0-6.5 GB
5. **Batch processing**: Run multiple images sequentially to amortize model load time

---

**Hardware Tested**: RTX 3070 Laptop 8GB, Windows 11, CUDA 12.4  
**Performance**: 2-3s per image with Flash Attention 2  
**Maintained**: February 2026
