#!/usr/bin/env bash
# Run in a fresh directory. Keep published results intact.
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
export KF_WORK="${KF_WORK:-$(mktemp -d)}"
mkdir -p "$KF_WORK"
KF_WORK=$(realpath "$KF_WORK")
run=$(mktemp -d "$KF_WORK/run.XXXXXX")
echo "Run directory $run"
cd "$run"
cp -r "$root/"*.py "$root/cases.json" "$root/third_party" "$root/candidate" .
mkdir results
cp "$root/results/qwen.sha256" results/
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$KF_WORK/qwen"
(
  cd "$KF_WORK/qwen"
  while read -r sha file; do
    if ! test -s "$file"; then
      curl --fail --location --retry 2 "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/$file" -o "$file"
    fi
    echo "$sha  $file" | sha256sum --check
  done < "$root/results/qwen.sha256"
)
sha256sum -c <<< '04a1a2fdb937bfd8d901923288be7cdab1ce6e633d3bc85ed10fb75b5d3d0ffd  third_party/flag_gems/fused_add_rms_norm.py'
python prepare.py >results/build-shared.log 2>&1
python test_gpu.py >results/test.log 2>&1
python survey.py "$KF_WORK/qwen" >results/survey.log 2>&1
capture() {
  local label=$1
  shift
  echo "$label"
  python "$@" >"results/$label.jsonl" 2>"results/$label.log"
}
capture tune bench.py tune
capture holdout bench.py holdout
capture repeat bench.py holdout
capture ablate ablate.py
capture other bench.py other
capture blas blas.py
bash candidate/check.sh >results/backport.log 2>&1
capture model model.py eval
capture serve model.py serve
capture quality quality.py
capture model2 model.py eval
source candidate/local.sh
python candidate/test_gqa7.py >results/regression.log 2>&1
capture backported bench.py other
capture long long_context.py
capture long2 long_context.py
python summary.py | tee results/summary.log
python audit.py | tee results/audit.log
if command -v nsys >/dev/null; then
  trace() {
    local label=$1
    shift
    nsys profile --trace=cuda,nvtx,cublas --sample=none --cpuctxsw=none \
       --capture-range=cudaProfilerApi --capture-range-end=stop -o "results/$label" \
       python "$@" >"results/$label.log" 2>&1
    nsys export --type sqlite -o "$run/$label.sqlite" "results/$label.nsys-rep"
  }
  trace qwen model.py trace
  trace binary launch_trace.py
  trace ops profile_ops.py
  KF_WORK="$run" python verify_trace.py | tee results/verified.txt
fi
if command -v ncu >/dev/null; then
  ncu --profile-from-start off -k regex:kf_residual_norm --set basic --export results/kernel \
    python profile_ops.py >results/ncu.log 2>&1 || cat results/ncu.log
fi
echo "Retained $run/results"
