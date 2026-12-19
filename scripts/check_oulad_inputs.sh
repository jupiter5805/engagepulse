#!/usr/bin/env bash
set -e

for file in studentInfo.csv studentRegistration.csv studentVle.csv; do
    if [ ! -s "data/raw/oulad/$file" ]; then
        echo "Missing or empty: $file"
        exit 1
    fi
    echo "PASS: $file"
done
