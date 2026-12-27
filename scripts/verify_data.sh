#!/usr/bin/env bash
set -eo pipefail

manifest=outputs/oulad.sha256
hashes=$(bash scripts/fingerprint_data.sh)

if [[ -f "$manifest" ]]; then
    if ! printf '%s\n' "$hashes" | diff -u "$manifest" -; then
        echo "OULAD checksums do not match the saved baseline" >&2
        exit 1
    fi
else
    mkdir -p outputs
    printf '%s\n' "$hashes" > "$manifest"
    echo "Saved baseline to $manifest"
fi
