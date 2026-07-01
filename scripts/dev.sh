#!/usr/bin/env sh
set -eu

python -m pip install -e ".[dev]"

printf "\nLLMFit development install is ready.\n"
printf "Next: llmfit doctor\n"
