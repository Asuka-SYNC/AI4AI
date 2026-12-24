#!/usr/bin/env bash
# Dual-GPU pipeline.  Uses DDP for the JEPA/IDM/H-JEPA stages and single-process
# stages for the small policy/token/gate modules.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.cache/mpl}"
PY="${PY:-.venv/bin/python}"
CONFIG="${CONFIG:-configs/gpu2.yaml}"
NPROC="${NPROC:-2}"

if ! "$PY" - <<'PY'
import torch, sys
sys.exit(0 if torch.cuda.is_available() else 1)
PY
then
  echo "CUDA is not available to this process."
  echo "Check: nvidia-smi, /dev/nvidia*, torch.cuda.is_available()."
  echo "If this is an agent sandbox, run with full sandbox permission (the"
  echo "default sandbox hides /dev/nvidia*); see README.md section 'GPU access'."
  exit 1
fi

if [ ! -f artifacts/data/reach_train.npz ]; then
  "$PY" scripts/collect_data.py --out artifacts/data/reach_train.npz --num-expert 192 --num-random 48 --task reach --seed 41
fi
if [ ! -f artifacts/data/reach_val.npz ]; then
  "$PY" scripts/collect_data.py --out artifacts/data/reach_val.npz --num-expert 32 --num-random 8 --task reach --seed 42
fi

DIST=("$PY" -m torch.distributed.run --standalone --nproc_per_node="$NPROC")
echo "[1/8] action-free JEPA pretraining (DDP x$NPROC)"
"${DIST[@]}" scripts/train_jepa.py --config "$CONFIG" --override mode=action_free --override init_checkpoint=null
echo "[2/8] action-conditioned JEPA (DDP x$NPROC)"
"${DIST[@]}" scripts/train_jepa.py --config "$CONFIG" --override mode=action_conditioned
echo "[3/8] IDM-JEPA (DDP x$NPROC)"
"${DIST[@]}" scripts/train_idm.py --config "$CONFIG"
echo "[4/8] hierarchical JEPA (DDP x$NPROC)"
"${DIST[@]}" scripts/train_hjepa.py --config "$CONFIG"
echo "[5/8] fast policy (GPU 0)"
CUDA_VISIBLE_DEVICES=0 "$PY" scripts/train_policy.py --config "$CONFIG"
echo "[6/8] tokenizer/controller (GPU 0)"
CUDA_VISIBLE_DEVICES=0 "$PY" scripts/train_tokens.py --config "$CONFIG"
echo "[7/8] metacognitive gate (GPU 0)"
CUDA_VISIBLE_DEVICES=0 "$PY" scripts/train_gate.py --config "$CONFIG"
echo "[8/8] evaluation (GPU 0)"
CUDA_VISIBLE_DEVICES=0 "$PY" scripts/evaluate.py --config "$CONFIG"
echo "dual-GPU pipeline complete"
