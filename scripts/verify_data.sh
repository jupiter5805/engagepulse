#!/usr/bin/env bash
set -e

manifest=outputs/oulad.sha256

if [[ -f "$manifest" ]]; then
    shasum -a 256 -c --strict "$manifest"
else
    mkdir -p outputs
    hashes=$(bash scripts/fingerprint_data.sh)
    printf '%s\n' "$hashes" > "$manifest"
    echo "Saved baseline to $manifest"
fi
