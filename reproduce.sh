#!/usr/bin/env bash
# Usage: ./reproduce.sh [smoke|full]
#   smoke  synthetic data, CPU, about 10-20 min (default)
#   full   the paper protocol on the four datasets in data/ (many hours)
set -euo pipefail
MODE="${1:-smoke}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$ROOT"
[[ "$MODE" == smoke || "$MODE" == full ]] || { echo "usage: $0 [smoke|full]" >&2; exit 1; }

if [[ ! -d .venv ]]; then (command -v python3 >/dev/null && python3 -m venv .venv) || python -m venv .venv; fi
if [[ -f .venv/Scripts/activate ]]; then source .venv/Scripts/activate; else source .venv/bin/activate; fi
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt

echo "[1/4] unit tests";          python -m pytest -q tests
echo "[2/4] experiments ($MODE)"; python scripts/run_experiments.py --config "configs/$MODE.yaml"
echo "[3/4] tables";              python scripts/make_tables.py --results "results/$MODE"
echo "[4/4] figures";             python scripts/make_paper_figures.py --results "results/$MODE" \
                                      --figures "figures/$MODE" --out "paper_figures/$MODE"
echo "done: results/$MODE/tables, paper_figures/$MODE"
