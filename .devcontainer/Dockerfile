# =============================================================================
# Stage 1: BASE - System packages and Python setup
# =============================================================================
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS base

ARG USER=vscode
ARG DEBIAN_FRONTEND=noninteractive

# Install Python 3.10, development headers, system deps for image I/O, and utilities
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3.10 \
        python3.10-dev \
        python3.10-venv \
        python3-pip \
        git \
        curl \
        ca-certificates \
        libglib2.0-0 \
        libsm6 \
        libxrender1 \
        libxext6 \
        sudo \
        tini \
        build-essential \
        ninja-build \
    && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

# Create symlink for python3 -> python3.10
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1

# Create vscode user with passwordless sudo
RUN useradd -m -s /bin/bash ${USER} \
    && echo "${USER} ALL=(ALL) NOPASSWD: ALL" >/etc/sudoers.d/${USER} \
    && chmod 0440 /etc/sudoers.d/${USER} \
    && mkdir -p /workspace \
    && chown -R ${USER}:${USER} /workspace

# =============================================================================
# Stage 2: PYTORCH - Install PyTorch with CUDA support
# =============================================================================
FROM base AS pytorch

ARG USER=vscode
USER ${USER}
WORKDIR /home/${USER}

# Upgrade pip and install PyTorch with CUDA 12.4 support
RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install --no-cache-dir \
        torch==2.6.0 \
        torchvision==0.21.0 \
        torchaudio==2.6.0 \
        --index-url https://download.pytorch.org/whl/cu124

# Verify PyTorch CUDA
RUN python -c "import torch; print(f'PyTorch {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"

# =============================================================================
# Stage 3: TRANSFORMERS - Install ML libraries
# =============================================================================
FROM pytorch AS transformers

ARG USER=vscode
USER ${USER}

# Install transformers stack, model utilities, and image I/O
RUN python -m pip install --no-cache-dir \
    "transformers>=4.45.0" \
    accelerate \
    safetensors \
    tokenizers \
    qwen-vl-utils \
    pillow \
    opencv-python-headless \
    pydantic \
    pydantic-settings \
    einops \
    packaging

# Verify transformers
RUN python -c "from transformers import AutoProcessor; print('Transformers OK')"

# =============================================================================
# Stage 4: FLASH_ATTN - Install Flash Attention 2 (pre-built wheel)
# =============================================================================
FROM transformers AS flash_attn

ARG USER=vscode
USER ${USER}

# Use pre-built wheel from PyPI to avoid memory-intensive compilation
# This prevents WSL crashes from high memory usage during build
ENV MAX_JOBS=1

# Install Flash Attention 2 using pre-built wheel (much faster, no compilation)
# Falls back to source build only if wheel unavailable
RUN python -m pip install flash-attn --no-cache-dir || \
    (echo "Pre-built wheel not found, building from source with reduced parallelism..." && \
     python -m pip install flash-attn==2.7.3 --no-build-isolation --no-cache-dir)

# Verify Flash Attention
RUN python -c "import flash_attn; print(f'Flash Attention {flash_attn.__version__}')"

# =============================================================================
# Stage 5: FINAL - Runtime configuration
# =============================================================================
FROM flash_attn AS final

ARG USER=vscode
USER ${USER}

# Set environment variables for VRAM optimization and GPU inference
ENV PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
ENV CUDA_VISIBLE_DEVICES=0
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Set working directory
WORKDIR /workspace

# Use tini to handle signals properly (PID 1)
ENTRYPOINT ["/usr/bin/tini", "--"]

# Default command
CMD ["/bin/bash"]
