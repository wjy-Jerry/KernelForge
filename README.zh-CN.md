# KernelForge · RTX 4060 Laptop 实验分支

[English](README.md) · [实测报告](REPORT.md) · [上游归属和差异](SOURCES.md) · [阅读路线、面试和简历](GUIDE.md)

**v0.1.0-rc.1 已冻结。** [最终验收报告](ACCEPTANCE.md) · [四路原始记录](acceptance/perf.jsonl) · [数值与统计汇总](acceptance/summary.json)

Qwen2.5-0.5B-Instruct，FP16，单请求，2048 输入、24 输出。在本机 24 个配对区组中，单独使用自研融合、单独切换修补后的 FlashInfer、两者组合的 TPOT 分别降低 6.12%、6.42%、11.98%。融合叠加至 FlashInfer 的增量区间跨零。历史短上下文测试仍有回退。

原提示第 13 个 token 的两个候选在原生路径并列，融合后一个候选降低一个 FP16 间距。纯 PyTorch 对照重现了翻转。新增十二题共 316 个受控位置全部一致。不能保证生成文本逐字相同。

## 复现

在可访问 GPU 的 WSL2 Ubuntu 中准备 Conda、带 venv 的 CPython 3.10、gcc、g++-12、curl 和 patch。执行 `bash acceptance/clean.sh full` 全量复现，或 `bash acceptance/clean.sh minimal` 仅复现分叉。可用 PYTHON310 指定解释器，QWEN_DIR 指向本地权重。脚本新建 venv、CUDA 前缀和编译缓存并打印独立目录。Nsight 工具可选。

GitHub CI 仅执行 CPU 检查。运行 `python audit.py` 和 `python -m unittest discover -s acceptance -p test_cpu.py -v` 可核对历史数据和验收判定。真实 GPU 测量在本地完成。公开快照移除机器标识和原始分析器文件。

## 从结果开始

1. [模型逐轮指标](results/inference.csv)同时保留峰值显存、TTFT、TPOT、吞吐和教师强制误差。[聊天输出](results/quality.jsonl)保留自由生成分叉。
2. [微基准](results/micro.csv)有 360 条有效测量和 36 条未支持调用。[独立评测](results/validation.csv)与[消融](results/ablation.csv)可用于核对归因。
3. [Nsight 启动证据](results/verified.txt)可追溯到 binary.nsys-rep (local trace)。设备时间表缺失，Nsight Compute 权限受限，实际硬件计数器不可用。
4. [回补候选](candidate/flashinfer-0.1.1.patch)及[独立测试](candidate/test_gqa7.py)仅面向旧版本，未提交上游。

融合入口仅供推理，会原地消耗两个互不共享存储的连续张量。支持 FP16、BF16，最后一维为 1–4096。ModelServe 仅验证原始流式 ASGI 入口，未改动历史版本。
