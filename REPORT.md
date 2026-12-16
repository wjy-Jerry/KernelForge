# KernelForge · SM89 实验记录

2026-12-17，Windows 驱动 572.83、WSL2 Ubuntu 24.04、RTX 4060 Laptop 8188 MiB、24 SM。未锁频，未控制 Windows 调度或整机功耗。**本页保留首轮记录。冻结判定见[最终验收](ACCEPTANCE.md)。**

## 1　先看结论

| 实验 | 参考 | 改动后 | 判断 |
|---|---:|---:|---|
| FP16 513×2049，图回放 μs | FlagGems 39.765 | KF 34.517 | 两轮独立形状评测的中位数，延迟降低 13.2% |
| 同形状，同步墙钟 μs | 47.12 | 52.95 | 主机侧波动足以逆转排名 |
| FP16 257×896，图回放 μs | 2.731 | 2.731 | Qwen 宽度下持平 |
| 同形状，同步墙钟 μs | 25.47 | 15.59 | 编译入口缓存减少提交成本 |
| BF16 31×903，图回放 μs | 3.541 | 3.777 | 非对齐反例，慢 6.7% |

[独立形状](results/validation.csv) 每轮取 31 组回放的中位数，再对两轮取中位数。513×2049 是用于观察尾块的压力样例，Qwen 实际宽度为 896。两轮 FP16 的该压力样例分别为 39.765→34.560 与 39.765→34.475 μs。额外五轮[消融](results/ablation.csv)给出 40.021→34.987 μs，固定 KF 为 4 warp 得 36.437 μs，上游仅换成 2 warp 并直调入口得 41.728 μs。收益来自特化与布局选择的组合，不能全部归因于 warp 数。BF16 同一压力样例在消融中反转为 42.752→44.800 μs。

3×896 的小调用受调度抖动影响。五轮 FP16 消融中，默认 FlagGems、KF、禁用 KF 缓存分别为 26.53、20.35、31.86 μs 墙钟。去掉通用检查并直调 FlagGems 已编译 4 warp 入口只需 11.54 μs。这个对照说明主机优化也适用于上游。不能用默认包装层的差距推导 GPU 算力收益。

## 2　Qwen2.5-0.5B-Instruct 实际推理

FP16，batch 1，重复英文句子后固定截长，动态 KV Cache，贪心生成 24 token。每轮每路径 8 次，循环改变执行顺序。下表将两轮共 16 次样本合并取各列中位数。[逐轮对照和误差](results/inference.csv)保留原始差异。

| 输入 | 路径 | Prefill ms | Decode 23 步 ms | TTFT ms | TPOT ms | token/s | 峰值 MiB |
|---:|---|---:|---:|---:|---:|---:|---:|
|64|原生|17.74|388.29|18.39|16.88|58.86|961.28|
|64|FlagGems|18.09|384.83|19.41|16.73|59.36|961.28|
|64|KF|16.75|378.14|18.10|16.44|60.38|961.28|
|512|原生|23.77|394.09|25.06|17.13|57.26|982.18|
|512|FlagGems|22.76|407.09|24.17|17.70|55.72|982.18|
|512|KF|22.81|381.94|23.97|16.61|59.17|982.18|

**端到端收益不稳定。** 512 输入时，第一轮原生 / FlagGems / KF 分别为 60.88 / 62.83 / 66.65 token/s，第二轮为 53.41 / 50.51 / 49.20。融合仅覆盖每层注意力后的残差与归一化。两种融合路径都要保护残差，且仍有投影、KV 拼接、输入归一化与逐步 Python 调用。单行只有一个 CTA，24 个 SM 无法在一次调用中充分并行。主机波动明显，未做因果归因或显著性声明。

补充的 2048 输入实验在原有 RoPE 和 KV 更新之后，直接传入两头 HND 缓存。只路由无掩码、非滑窗、FP16、单请求单 token、长度至少 1024 的路径。每次生成触发 552 次 FlashInfer。两轮 TPOT 如下。

| 方案 | 第一轮 ms | 第二轮 ms |
|---|---:|---:|
| 原生 SDPA |16.060|16.638|
| 仅 FlashInfer 回补 |14.464|15.345|
| 仅 KF 融合 |15.459|17.442|
| KF + FlashInfer 回补 |15.642|15.570|

单独切换 FlashInfer 相对原生降低 9.9% 和 7.8%。两轮组合均慢于单用 FlashInfer。各方案峰值均约 1088.82 MiB，FlashInfer 的缓存工作区在预热后留在进程中。未观察到整模型峰值显存节省。

**数值与服务。** 固定输入按原生 token 强制回放，64 / 512 的 KF 最大绝对 logits 差为 0.05078 / 0.05688，Top-1 均一致。KF-round 在加法和乘权重前模拟额外舍入，最大差仍有 0.046875。归约顺序与倒平方根计算可能改变舍入结果。[自然语言检查](results/quality.jsonl)中，四条提示三条完全一致。共享内存问题在第 13 个 token 分叉，FlagGems 与 KF-round 也会偏离原生。该小样本不能证明生成质量等价。[ModelServe 测试](results/serve.jsonl)用 TestClient 驱动原始 /v1/completions，原生与 KF-round 均返回同样的 12 个 token、usage 和 DONE。未启动外部服务，未测并发或网络延迟。

## 3　GEMM 与 KV 访存

- FP16 M/N/K=128/4864/896。LeetCUDA 48.576 μs、22.97 TFLOP/s，直接 cuBLAS GemmEx 53.25 μs、20.95 TFLOP/s。LeetCUDA 用 FP16 累加，cuBLAS 指定 FP32 计算。对 FP32 参考，LeetCUDA 相对 L2 为 0.00156，torch.mm 为 0.00030。精度策略不同，未将速度差当作原创成果。128×128 CTA 使用共享内存中转，K 每次 16，8 个 warp 各计算 4×4 个 MMA 片段。两侧补齐 8 列，编译报告每线程 78 寄存器、10496 B 共享内存、无溢出。[SASS](results/mma-sass.txt)有 LDG.E.128、LDSM、HMMA.16816.F16。M=1 和 127×895×897 交给库函数。
- GQA 的 Q/KV 头为 14/2，头宽 64。旧版 FlashInfer 两条入口共 24 次抛错，回补后 12 个 Tensor Core 用例全部通过，12 个非 TC 调用仍按设计拒绝。FP16 B=1、L=4096 时，[同组测量](results/backported.jsonl)中 SDPA 含显式扩头 144.51 μs，修补版 9.86 μs。新增分配峰值 14,687,744 与 4,096 B。后者不含预分配的 32 MiB 临时区。SDPA 展开 K/V 后元素数各增至七倍，FlashInfer 复用原 KV。B=4 使用四次单请求调用并 stack。热缓存、显式复制、分配器及接口不同，这些数据只比较两条完整路径。未比较分页或并发服务。

## 4　证据与测量口径

- survey.py 先采集原始执行，[单步 Decode](results/survey.log)有 1075 次 cudaLaunchKernel。Nsight Systems 2025.1.3 的 Qwen 记录 (local trace)中，两步原生有 1985 次 runtime 和 122 次 driver 启动 API，KF 有 1553 和 170 次。不要把两个 API 层的计数简单相加视为独立核数。二进制跟踪 (local trace)用 Triton 编译入口钩子在 C 启动前后打 NVTX 标记，[SQLite 查询](results/verified.txt)匹配每条融合路径各 48 次成功 cuLaunchKernel。首次 hooks 采集缺少 NVTX，失败记录保留。分析器没有导出 GPU kernel 时间表，API 时长只用于观察提交开销。
- [Nsight Compute 2025.1.1](results/ncu.log) 报 ERR_NVGPUCTRPERM。没有实测 DRAM、合并事务、Tensor Core 利用率、实际占用率或 bank conflict 计数。连续列访问有利于合并，奇数行宽会改变下一行对齐。FP16 513×2049 上游 / KF 每线程 119 / 186 个寄存器，编译入口报告零溢出，驱动 API 给出 warp 理论占用上限 33.3% / 16.7%。257×896 则为 28 / 48 和 100% / 83.3%。见 [binary.log](results/binary.log)。这些上限不反映实际驻留。
- cases.json 将调参与评测形状分开。每个测量先预热，图内融合核 12 份独立输入，其他算子对相同只读输入重复 16 次。原地输入在计时前重置。回放预热 4 组后保留 31 组 CUDA Event 时间，另保留 11 组带同步墙钟。计时含回放和可能的队列空隙。extra_peak_B 是预热后单次调用的 PyTorch 增量分配峰值。logical_GBs 按最低逻辑字节估计，融合为 2(4MN+N)，GEMM 为 2(MK+KN+MN)，GQA 为 4BD(Hq+L·Hkv)。TFLOP/s 依次按近似 5MN、2MNK、4BHqLD 折算。数值门限为相对 L2 小于 FP16 0.01 或 BF16 0.02，残差逐元素相等，另有独立逐元素测试。
- Prefill 用开始至首次模型 forward 结束的 CUDA Event。TTFT 从 GPU 输入就绪到首次 argmax 同步，TPOT 是后续墙钟除以 23，吞吐为 24 除以整段墙钟秒数。排除分词、下载、JIT、网络和输出解码。峰值为 torch.cuda.max_memory_allocated。保留模型滑窗警告，配置 use_sliding_window=false。
