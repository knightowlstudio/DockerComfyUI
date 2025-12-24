# Start from RunPod's PyTorch base with CUDA 12.8.1
FROM runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04

# Set working directory
WORKDIR /workspace

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    wget \
    curl \
    vim \
    && rm -rf /var/lib/apt/lists/*

# Install ComfyUI
RUN git clone https://github.com/comfyanonymous/ComfyUI.git /workspace/ComfyUI
WORKDIR /workspace/ComfyUI
RUN pip install --no-cache-dir -r requirements.txt

# Install ComfyUI Manager (for easy custom node management)
WORKDIR /workspace/ComfyUI/custom_nodes
RUN git clone https://github.com/ltdrdata/ComfyUI-Manager.git

# Install ComfyUI-GGUF (for WAN GGUF models)
RUN git clone https://github.com/city96/ComfyUI-GGUF.git

# Install Civitai custom node (for on-demand LoRA downloads)
RUN git clone https://github.com/civitai/civitai_comfy_nodes.git

# Install Jupyter Lab
RUN pip install --no-cache-dir jupyterlab ipywidgets

# Install FileBrowser
RUN curl -fsSL https://raw.githubusercontent.com/filebrowser/get/master/get.sh | bash

# Create necessary directories
RUN mkdir -p /workspace/ComfyUI/output \
    /workspace/models \
    /workspace/workflows \
    /workspace/outputs \
    /workspace/outputs_keepers \
    /tmp/comfyui_outputs

# Expose ports
EXPOSE 3000 8888 8080

# Create dynamic output configuration script
RUN cat > /configure_output.sh << 'EOFCONFIG' && chmod +x /configure_output.sh
#!/bin/bash
if [ "${store_outputs_locally:-false}" = "true" ]; then
  echo "comfyui:
  base_path: /workspace/ComfyUI/
  output:
    directory: /workspace/outputs" > /workspace/ComfyUI/extra_model_paths.yaml
  mkdir -p /workspace/outputs
  echo "[INFO] Outputs will be saved to network storage: /workspace/outputs"
else
  echo "comfyui:
  base_path: /workspace/ComfyUI/
  output:
    directory: /tmp/comfyui_outputs" > /workspace/ComfyUI/extra_model_paths.yaml
  mkdir -p /tmp/comfyui_outputs
  echo "[INFO] Outputs will be saved to temp storage: /tmp/comfyui_outputs (deleted on termination)"
fi
EOFCONFIG

# Create model auto-download script
RUN cat > /download_models.sh << 'EOFMODELS' && chmod +x /download_models.sh
#!/bin/bash

echo "[$(date +'%Y-%m-%d %H:%M:%S')] Checking for required models..."
echo ""

# Model directories
CHECKPOINT_DIR="/workspace/ComfyUI/models/checkpoints"
DIFFUSION_DIR="/workspace/ComfyUI/models/diffusion_models"
TEXT_ENCODER_DIR="/workspace/ComfyUI/models/text_encoders"
VAE_DIR="/workspace/ComfyUI/models/vae"
LORA_DIR="/workspace/ComfyUI/models/loras"

# Create directories
mkdir -p "$CHECKPOINT_DIR" "$DIFFUSION_DIR" "$TEXT_ENCODER_DIR" "$VAE_DIR" "$LORA_DIR"

# Download function
download_if_missing() {
  local file_path=$1
  local url=$2
  local description=$3
  
  if [ -f "$file_path" ]; then
    echo "  ✓ $description already exists ($(du -h "$file_path" | cut -f1))"
  else
    echo "  ⬇ Downloading $description..."
    wget -q --show-progress -O "$file_path" "$url" || {
      echo "  ✗ Failed to download $description"
      rm -f "$file_path"
    }
  fi
}

# Flux FP8 (default: true)
if [ "${download_flux_fp8:-true}" = "true" ]; then
  download_if_missing \
    "$CHECKPOINT_DIR/flux1-dev-fp8.safetensors" \
    "https://huggingface.co/Kijai/flux-fp8/resolve/main/flux1-dev-fp8.safetensors" \
    "Flux.1-dev FP8 (12GB)"
fi

# WAN 2.2 NSFW FP8 (CivitAI - requires token)
if [ "${download_wan_civitai_nsfw:-false}" = "true" ] && [ -n "$civitai_token" ]; then
  echo "  ⬇ Downloading WAN 2.2 NSFW FP8 models from CivitAI..."
  
  # High noise model
  wget -q --show-progress --header="Authorization: Bearer $civitai_token" \
    -O "$DIFFUSION_DIR/wan22_nsfw_fp8_high.safetensors" \
    "https://civitai.com/api/download/models/2477539" || {
    echo "  ✗ Failed to download WAN NSFW FP8 High"
    rm -f "$DIFFUSION_DIR/wan22_nsfw_fp8_high.safetensors"
  }
  
  # Low noise model
  wget -q --show-progress --header="Authorization: Bearer $civitai_token" \
    -O "$DIFFUSION_DIR/wan22_nsfw_fp8_low.safetensors" \
    "https://civitai.com/api/download/models/2477548" || {
    echo "  ✗ Failed to download WAN NSFW FP8 Low"
    rm -f "$DIFFUSION_DIR/wan22_nsfw_fp8_low.safetensors"
  }
fi

# Text encoders (always needed)
download_if_missing \
  "$TEXT_ENCODER_DIR/t5xxl_fp8_e4m3fn.safetensors" \
  "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp8_e4m3fn.safetensors" \
  "T5-XXL FP8 (5GB)"

download_if_missing \
  "$TEXT_ENCODER_DIR/clip_l.safetensors" \
  "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors" \
  "CLIP-L (235MB)"

# VAE
download_if_missing \
  "$VAE_DIR/ae.safetensors" \
  "https://huggingface.co/black-forest-labs/FLUX.1-schnell/resolve/main/ae.safetensors" \
  "Flux VAE (335MB)"

# CivitAI LoRA downloads
if [ -n "$civitai_token" ] && [ "$civitai_token" != "token_here" ]; then
  if [ -n "$LORAS_IDS_TO_DOWNLOAD" ]; then
    IFS=',' read -ra LORA_IDS <<< "$LORAS_IDS_TO_DOWNLOAD"
    for lora_id in "${LORA_IDS[@]}"; do
      echo "  ⬇ Downloading LoRA ID: $lora_id..."
      wget -q --show-progress --header="Authorization: Bearer $civitai_token" \
        -O "$LORA_DIR/civitai_lora_${lora_id}.safetensors" \
        "https://civitai.com/api/download/models/${lora_id}" || {
        echo "  ✗ Failed"
        rm -f "$LORA_DIR/civitai_lora_${lora_id}.safetensors"
      }
    done
  fi
fi

echo ""
echo "[$(date +'%Y-%m-%d %H:%M:%S')] Model check complete!"
echo ""
EOFMODELS

# Create workflow sync script
RUN cat > /sync_workflows.sh << 'EOFWORKFLOW' && chmod +x /sync_workflows.sh
#!/bin/bash

WORKFLOW_REPO="${WORKFLOW_REPO:-https://github.com/knightowlstudio/workflows.git}"
WORKFLOW_DIR="/workspace/workflows"

if [ -n "$WORKFLOW_REPO" ]; then
  echo "[$(date +'%Y-%m-%d %H:%M:%S')] Syncing workflows from GitHub..."
  
  # Clone or pull
  if [ -d "$WORKFLOW_DIR/.git" ]; then
    echo "  ↻ Updating existing workflows..."
    cd "$WORKFLOW_DIR" && git pull origin main 2>&1 | grep -v "Already up to date" || true
  else
    echo "  ⬇ Cloning workflows..."
    rm -rf "$WORKFLOW_DIR"
    git clone "$WORKFLOW_REPO" "$WORKFLOW_DIR" 2>&1 || {
      echo "  ✗ Failed to clone workflows"
      mkdir -p "$WORKFLOW_DIR"
    }
  fi
  
  echo "  ✓ Workflows synced to $WORKFLOW_DIR"
else
  echo "[INFO] No workflow repo specified, skipping..."
  mkdir -p "$WORKFLOW_DIR"
fi
echo ""
EOFWORKFLOW

# Create startup script
RUN cat > /start.sh << 'EOFSTART' && chmod +x /start.sh
#!/bin/bash
set -e

echo "========================================"
echo "ComfyUI + Jupyter + FileBrowser"
echo "========================================"
echo ""
echo "[$(date +'%Y-%m-%d %H:%M:%S')] Starting..."
echo ""

echo "[$(date +'%Y-%m-%d %H:%M:%S')] System Info:"
echo "  - GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "  - CUDA: $(nvcc --version | grep release | awk '{print $5}' | sed 's/,//g')"
echo ""

/configure_output.sh
echo ""

/sync_workflows.sh

/download_models.sh

echo "[$(date +'%Y-%m-%d %H:%M:%S')] Starting FileBrowser..."
filebrowser -r /workspace -p 8080 -a 0.0.0.0 > /tmp/filebrowser.log 2>&1 &
sleep 2
echo "  ✓ FileBrowser ready on port 8080"
echo ""

echo "[$(date +'%Y-%m-%d %H:%M:%S')] Starting Jupyter Lab..."
jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root \
  --ServerApp.token="" --ServerApp.password="" \
  --ServerApp.allow_origin="*" > /tmp/jupyter.log 2>&1 &
sleep 3
echo "  ✓ Jupyter ready on port 8888"
echo ""

echo "[$(date +'%Y-%m-%d %H:%M:%S')] Starting ComfyUI..."
echo "  This may take 30-60 seconds..."
echo ""
cd /workspace/ComfyUI
python main.py --listen 0.0.0.0 --port 3000 > /tmp/comfyui.log 2>&1 &
COMFYUI_PID=$!

# Wait for ComfyUI to be ready
for i in {1..60}; do
  if grep -q "To see the GUI go to" /tmp/comfyui.log 2>/dev/null; then
    echo ""
    echo "=========================================="
    echo "🚀 ALL SYSTEMS READY! GO MAKE STUFF! 🚀"
    echo "=========================================="
    echo ""
    echo "🎨 ComfyUI:     Click 'Connect' → HTTP [3000]"
    echo "📓 Jupyter:     Click 'Connect' → HTTP [8888]"
    echo "📁 FileBrowser: Click 'Connect' → HTTP [8080]"
    echo ""
    echo "=========================================="
    echo ""
    break
  fi
  sleep 1
done

# Stream ComfyUI logs
tail -f /tmp/comfyui.log
EOFSTART

# Set entrypoint
WORKDIR /workspace
CMD ["/start.sh"]