#!/usr/bin/env bash
set -eu
model_path=${1:?Provide a local WeVisOne model directory}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_USE_FLASHINFER_SAMPLER=0 OMP_NUM_THREADS=4 CUDA_HOME=/usr/local/cuda
export PATH="$HOME/models/deployment/venv/bin:$CUDA_HOME/bin:$PATH"
exec vllm serve "$model_path" --served-model-name "${2:-wevis2}" --host 127.0.0.1 \
  --port 18571 --dtype bfloat16 --enforce-eager --max-model-len 8192 \
  --max-num-seqs 24 --max-num-batched-tokens 8192 --kv-cache-memory-bytes 17179869184 \
  --gpu-memory-utilization 0.76 --mm-processor-cache-gb 0 \
  --limit-mm-per-prompt '{"image":3,"video":0}' --generation-config vllm
