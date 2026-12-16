# 源码阅读与面试

## 建议阅读顺序

1. 从 [cases.json](cases.json) 和 [bench.py](bench.py) 的 measure 开始，追踪一次输入重置、图捕获、计时和误差计算。用同一 shape 在原始 JSONL 中找到 31 组时间。
2. 对读 [FlagGems 原文件](third_party/flag_gems/fused_add_rms_norm.py)、[加载器](upstream.py) 和 [fused.py](fused.py)。标出归约、残差写回、舍入点及已编译入口的缓存键。在 [ablate.py](ablate.py) 查去掉包装层后结论怎样改变。
3. 查看 [prepare.py](prepare.py) 所引用的 LeetCUDA MMA 模板，按全局内存、共享内存、寄存器、HMMA 的顺序查 [SASS](results/mma-sass.txt)。再核对 [blas.py](blas.py) 的矩阵维度和累加类型。
4. 从 [旧版修补](candidate/flashinfer-0.1.1.patch) 进入 [long_context.py](long_context.py)，检查掩码、缓存布局及回退条件。对照 [model.py](model.py) 的层替换和服务注入。
5. 用 [launch_trace.py](launch_trace.py) 和 [verify_trace.py](verify_trace.py) 串起真实模型、Triton 二进制和成功的驱动调用，再对照 [完整报告](REPORT.md)。

## 面试问题与答题要点

- **为什么 513×2049 变快，257×896 几乎不变？** 前者按 4096 列分配，尾部掩码多。看 2 / 4 warp 消融、寄存器和实际耗时。后者提交成本占比较大，图回放差异很小。现有数据无法确认缓存命中率或具体瓶颈指令。
- **为何计算占用率下降仍然可能变快？** 更多寄存器可能减少重算，较少 warp 改变归约成本。驱动给出的驻留上限无法单独预测延迟。需要实际计数器检验假设。
- **为何要分开测图回放和墙钟？** 图回放复用已捕获提交，墙钟包括 Python 入口、检查和同步。原地操作若反复复用同一缓冲区，还会引入输入漂移。
- **Qwen 为什么是 7∶1？** 每 7 个查询头共享 1 个 KV 头，14 / 2 = 7。非 TC 旧核的编译分组列表没有 7，TC 分支可以复用单查询 Prefill。应先按执行分支决定是否检查。
- **为什么 Top-1 一致仍可能生成不同文本？** 受控提示和自由生成覆盖不同分布。候选 logits 接近时舍入足以改变首个分歧，之后 KV 历史也变化。
- **为什么不直接换掉所有 GEMM？** 上游教学核有完整分块和低精度累加假设。单 token 投影与非对齐输入不符合约束。应分别核对精度、实际形状频率和端到端收益。

## 简历描述

**中文**　在 RTX 4060 Laptop / WSL2 上开发 Triton 残差 RMSNorm 与 Qwen2 推理适配，使用 CUDA Events、Nsight Systems 和独立形状消融验证，FP16 513×2049 图回放延迟较固定版 FlagGems 降低 13.2%。复现并回补 FlashInfer 0.1.1 的 GQA 7∶1 兼容问题，2048 token 输入下单独切换该路径使 TPOT 降低 7.8%–9.9%。记录了融合核端到端回退与输出分叉。

**English**　Built a Triton residual RMSNorm path for Qwen2 on an RTX 4060 Laptop and validated launches with Nsight Systems. Reduced FP16 CUDA Graph latency by 13.2% versus a pinned FlagGems kernel at 513×2049. Backported a FlashInfer 0.1.1 GQA compatibility fix and measured 7.8–9.9% lower TPOT versus stock SDPA at a 2,048-token prompt. Documented model-level regressions and output divergence.
