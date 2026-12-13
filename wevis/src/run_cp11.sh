set -eu
cd "$(dirname "$0")"
py=~/kaggle/.venv/bin/python
"$py" run_cp11a.py cache
"$py" run_cp11_inference.py val gray pseudocolor wevis4
"$py" run_cp11a.py val
"$py" run_cp11a.py test
"$py" run_cp11b.py val
"$py" run_cp11b.py test
