#!/usr/bin/env bash
# Re-run every experiment of the paper. Output CSV files go to results/.
# Takes several hours on a two-core machine.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$ROOT/code"
cd "$ROOT/results"
C="$ROOT/code"
python "$C/exp_main.py" e2_benchmark.csv
for e in e1 e3 e3acc e4 e5 e6; do python "$C/exp_aux.py" "$e"; done
python "$C/exp_retune.py" e9_retune.csv
python "$C/exp_v2.py" e11_extended.csv
python "$C/exp_budget.py" e12_budget.csv
python "$C/exp_localnoise.py" e14_localnoise.csv
for ds in nuclear concrete energy airfoil wine ccpp; do
  python "$C/exp_real.py" "e15_real_$ds.csv" "$ds"
done
NQKF_RESULTS=. python "$C/make_tab_real.py"
python "$C/exp_real_ext.py" e16_real_extgrid.csv nuclear wine concrete energy airfoil ccpp
python "$C/exp_landmark.py" e17_landmark.csv
echo "done"
