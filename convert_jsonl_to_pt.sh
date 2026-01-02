#!/usr/bin/env bash
set -euo pipefail
/e/code/Env/envs/ml_env/python.exe -m mywm.convert_jsonl_to_dataset "$@"