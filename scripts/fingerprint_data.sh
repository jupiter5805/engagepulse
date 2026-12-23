#!/usr/bin/env bash
set -e

bash scripts/check_oulad_inputs.sh >&2
shasum -a 256 data/raw/oulad/{studentInfo,studentRegistration,studentVle}.csv
