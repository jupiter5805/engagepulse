#!/usr/bin/env bash
set -e

bash scripts/verify_data.sh
python -m engagepulse.train --data-dir data/raw/oulad
