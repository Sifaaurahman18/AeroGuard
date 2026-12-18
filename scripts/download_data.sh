#!/usr/bin/env bash
# Kept for compatibility: the downloader now lives in Python (works on every OS and in Colab).
set -euo pipefail
cd "$(dirname "$0")/.."
python -m aeroguard.data.download
