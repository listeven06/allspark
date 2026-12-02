#!/bin/bash
set -e

cd -- "$(dirname -- "$0")"

if [[ ! -x ./.venv/bin/python ]]; then
    echo "Allspark's Python environment is missing. Set up allspark/.venv first."
    exit 1
fi

agent=examples.pokemon_llm_agent:create_tournament_agent
./.venv/bin/python -m agent --check-tournament --agent "$agent"
exec ./.venv/bin/python -u -m agent --tournament --agent "$agent"
