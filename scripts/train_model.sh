#!/usr/bin/env bash
set -e

bash scripts/check_oulad_inputs.sh
python -m engagepulse.train --data-dir data/raw/oulad
