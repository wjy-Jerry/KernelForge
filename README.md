# KernelForge · SM89

[中文](README.zh-CN.md) · [Experiment report](REPORT.md) · [Provenance and changes](SOURCES.md) · [Reading guide and résumé](GUIDE.md)

**v0.1.0-rc.1 · frozen** · [Acceptance report](ACCEPTANCE.md) · [Raw paired runs](acceptance/perf.jsonl) · [Machine-readable results](acceptance/summary.json)

On one RTX 4060 Laptop under WSL2, Qwen2.5-0.5B-Instruct (FP16, 2048 input, 24 output, batch 1) showed median paired TPOT reductions of **6.12%** with the custom residual RMSNorm path, **6.42%** with the FlashInfer 0.1.1 backport and routing alone, and **11.98%** combined. Each of 24 blocks used a different ordering. The incremental benefit of fusion over FlashInfer alone remains uncertain. Earlier short-context runs include regressions.

A tied stock logit at token 13 flipped after one FP16 spacing of drift. A PyTorch control reproduced it. Twelve independent prompts matched at all 316 teacher-forced positions. Numerical fidelity does not guarantee identical text. GPU counters were unavailable. CI checks recorded evidence on CPU. The public snapshot excludes private host metadata and binary traces.

## Reproduce in Ubuntu on WSL2

From Ubuntu on WSL2 use an NVIDIA driver, Conda, CPython 3.10 with venv, GCC and G++ 12, curl and patch. Set PYTHON310 to the interpreter path if needed. The first command runs the entire suite. The second reproduces only the divergence in another fresh environment. A local QWEN_DIR is optional. All model files are hash checked.

```bash
bash acceptance/clean.sh full
bash acceptance/clean.sh minimal
```

The script prints a private temporary run directory. It installs [locked Python packages](acceptance/python.lock) in a new venv and [CUDA components](cuda-linux-64.lock) in a separate prefix. The backport applies to a private package copy. No upstream checkout is modified. Install Nsight Systems 2025.1.3 and Compute 2025.1.1 on PATH for optional captures. Run `python audit.py` and `python -m unittest discover -s acceptance -p test_cpu.py -v` to check the retained evidence without CUDA.

## Artifacts and scope

- [Microbenchmarks](results/micro.csv), [validation](results/validation.csv), [ablation](results/ablation.csv), [inference](results/inference.csv) and JSONL samples in results/. Shapes are frozen in cases.json. 360 successful measurements and 36 unsupported FlashInfer calls are retained.
- [Nsight Systems launch evidence](results/verified.txt) matches each fused path to 48 successful driver launches over 24 layers, one prefill and one decode. CUDA Events supply timings. GPU activity rows were absent and Nsight Compute returned ERR_NVGPUCTRPERM. Occupancy values are driver limits.
- [Backport](candidate/flashinfer-0.1.1.patch) and [regression](candidate/test_gqa7.py) target the historical wheel. The newer reviewed tree lacks the same unconditional check. No upstream submission.
- Inference only. The fused entry consumes two distinct contiguous buffers. Use FP16 or BF16, positive width up to 4096, and the pinned Triton ABI. The long-context route targets unmasked single-token, batch-one FP16 Qwen2 decode. ModelServe integration uses the unmodified standalone ASGI application in process.
