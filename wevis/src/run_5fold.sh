#!/usr/bin/env bash
set -eu
cd "$(dirname "$(realpath "$0")")"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
exec .venv/bin/python -u run_cp18a.py
