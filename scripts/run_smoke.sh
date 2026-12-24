#!/usr/bin/env bash
# CPU smoke pipeline (reach task).  Re trains every stage from scratch.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.cache/mpl}"
PY="${PY:-.venv/bin/python}"
CONFIG="${CONFIG:-configs/smoke_reach.yaml}"

if [ ! -f artifacts/data/reach_train.npz ]; then
  "$PY" scripts/collect_data.py --out artifacts/data/reach_train.npz --num-expert 192 --num-random 48 --task reach --seed 41
fi
if [ ! -f artifacts/data/reach_val.npz ]; then
  "$PY" scripts/collect_data.py --out artifacts/data/reach_val.npz --num-expert 32 --num-random 8 --task reach --seed 42
fi

echo "[1/8] action-free JEPA pretraining"
"$PY" scripts/train_jepa.py --config "$CONFIG" --override mode=action_free --override init_checkpoint=null
echo "[2/8] action-conditioned JEPA"
"$PY" scripts/train_jepa.py --config "$CONFIG" --override mode=action_conditioned
echo "[3/8] IDM-JEPA (semi-supervised inverse dynamics)"
"$PY" scripts/train_idm.py --config "$CONFIG"
echo "[4/8] hierarchical JEPA"
"$PY" scripts/train_hjepa.py --config "$CONFIG"
echo "[5/8] goal-conditioned fast policy"
"$PY" scripts/train_policy.py --config "$CONFIG"
echo "[6/8] latent VQ tokenizer + slow token controller"
"$PY" scripts/train_tokens.py --config "$CONFIG"
echo "[7/8] metacognitive gate"
"$PY" scripts/train_gate.py --config "$CONFIG"
echo "[8/8] evaluation"
"$PY" scripts/evaluate.py --config "$CONFIG"
echo "smoke pipeline complete: $(dirname "$CONFIG")/$(basename "$CONFIG")"
