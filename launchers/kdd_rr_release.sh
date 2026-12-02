#!/usr/bin/env bash
set -euo pipefail
cd "${1:?experiment root}"
shift
while [[ ! -s verified-model/pytorch_model.bin ]]; do sleep 10; done
echo "32268cfa47263b8abef86c9238e3ec7d64faabde504413b8e0a4d56002d76ec0  verified-model/pytorch_model.bin" | sha256sum -c -
for job in "$@"; do scontrol release "$job"; done
date -Iseconds
