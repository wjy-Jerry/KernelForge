#!/usr/bin/env bash
# Usage: bash acceptance/clean.sh [full|minimal]
# Uses a new WSL-local directory. Never edits a pre-existing environment.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
d=$(mktemp -d /tmp/kf-final.XXXXXXXX)
echo "Run directory $d"
exec > >(tee "$d/session.log") 2>&1
unset PYTHONPATH LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
"${PYTHON310:-python3.10}" -m venv "$d/env"
conda create -p "$d/cuda" -y --file cuda-linux-64.lock
source "$d/env/bin/activate"
export CUDA_HOME="$d/cuda" KF_WORK="$d/work" TRITON_CACHE_DIR="$d/triton"
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib:/usr/lib/wsl/lib"
python -m pip install pip==25.3
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu121 torch==2.1.2+cu121
python -m pip install -r acceptance/python.lock
python -m pip check
python -m pip freeze --all > "$d/python.lock"
nvidia-smi
nvcc --version
mkdir -p "$KF_WORK/qwen" "$d/check/acceptance" "$d/check/results"
if [[ -n "${QWEN_DIR:-}" ]]; then
  cp "$QWEN_DIR/"{config.json,generation_config.json,merges.txt,model.safetensors,tokenizer.json,tokenizer_config.json,vocab.json} "$KF_WORK/qwen/"
fi
cp ./*.py cases.json "$d/check/"
cp -r candidate third_party "$d/check/"
cp acceptance/*.py acceptance/protocol.json "$d/check/acceptance/"
cp results/{quality.jsonl,qwen.sha256} "$d/check/results/"
if [[ "${1:-full}" == minimal ]]; then
  cd "$KF_WORK/qwen"
  while read -r digest file; do
    if [[ ! -s "$file" ]]; then
      curl -fsSL --retry 2 "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/$file" -o "$file"
    fi
  done < "$root/results/qwen.sha256"
  sha256sum -c "$root/results/qwen.sha256"
  cd "$d/check"
  PYTHONPATH=. python acceptance/divergence.py > acceptance/layers.jsonl
  grep '"step": 13, "stock"' acceptance/layers.jsonl
  exit
fi
bash reproduce.sh
cd "$d/check"
export PYTHONPATH=.
python acceptance/divergence.py > acceptance/layers.jsonl
python acceptance/heldout.py > acceptance/heldout.jsonl
source candidate/local.sh
python acceptance/evaluate.py quality > acceptance/quality.jsonl
python acceptance/evaluate.py perf > acceptance/perf.jsonl
python acceptance/analyze.py > acceptance/summary.json
echo "Saved $PWD/acceptance and $KF_WORK/run.*/results"
