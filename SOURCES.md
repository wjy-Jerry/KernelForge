# 来源、归属与改动边界

## 冻结验收复核

[提交及许可证哈希](acceptance/sources.json)覆盖八个候选仓库、实测版本、Qwen 和关键运行依赖。[实际安装包元数据](acceptance/logs/dependency-audit.txt)和[完整 Python 版本](acceptance/python.lock)由新环境导出。FlagGems 单文件保留版权头与 Apache-2.0 全文。实测 Transformers Qwen2 源文件与固定提交的 SHA256 一致。模型适配运行在实例级别，未分发模型权重、第三方 wheel、LeetCUDA 生成文件或 NVIDIA 工具。独立实现的自研代码尚未由权利人指定项目级开放许可，不推定上游许可证覆盖自研部分。

[NOTICE 复核](acceptance/logs/notices.log)涵盖 ModelServe 的外部组件说明及新版 FlashInfer 的多源许可。旧版同名 NOTICE 地址返回 404。回补仅引用旧版 Apache-2.0 Python 文件的局部上下文，保留原作者说明，未移植新版模块。旧版补丁已做 git apply --check、修补前后验证及 FP32 参考测试。新版已无相同拦截，未提交 Issue 或 PR。

额外尝试 [FlashInfer 0.2.5](https://github.com/flashinfer-ai/flashinfer/tree/592b110a78725e034daf3a3c978053e7dae92e5c)，隔离安装的包在导入 jit/utils.py 时引用 PyTorch 2.1.2 缺少的 torch.uint32，见[日志](acceptance/logs/new-fi-install.log)。[固定 cu121/torch2.1 索引](https://flashinfer.ai/whl/cu121/torch2.1/flashinfer/)中 CPython 3.10 的最高版本为 0.1.1。0.2.1 至 0.2.4 的文件也引用该名称，仅做源文件检查。此处限制针对固定软件栈，不能据此判定 SM89 不支持这些版本。

版本以链接内完整提交为准。仅下载许可、元数据和目标文件，未复制整仓。对交付中实际使用的代码按文件核对，未对各仓库全部传递依赖做许可证审计。

| 来源与固定提交 | 许可与适配结论 |
|---|---|
| [LeetCUDA · a36694c](https://github.com/xlite-dev/LeetCUDA/blob/a36694c08155fd261ecf8e208f9b874a5eac9d07/kernels/hgemm/mma/basic/hgemm_mma.cu) | GPL-3.0。只在本地生成 CUDA 对照库。保留设备函数、128×128 分块和两侧 pad=8，去掉 Torch 头和绑定，补 stdint.h，使用当前流并拒绝残块。CUDA 12.1 编译 SM89。未分发生成的 GPL 源文件或二进制。 |
| [FlagGems · aa32cd1](https://github.com/flagos-ai/FlagGems/blob/aa32cd100758d3a8182612680fcb368f9c53d011/src/flag_gems/fused/fused_add_rms_norm.py) | Apache-2.0，Copyright 2026 FlagOS Contributors。唯一随包提供的上游算子，原文件和许可在 third_party/flag_gems。upstream.py 仅替换设备上下文和 libentry 注册，保留 JIT、网格、算法及 Python 包装。避免加载完整 ATen 后端。对照对象是该文件，不代表完整 FlagGems 发行版。 |
| [FlashInfer · b64d5c9](https://github.com/flashinfer-ai/flashinfer/blob/b64d5c9d692c036358bdc29c6b7557ab1a900a2e/python/flashinfer/decode.py) | Apache-2.0，Copyright (c) 2023 by FlashInfer team。实测 v0.1.1+cu121torch2.1，CPython 3.10，轮子锁定于 requirements.txt。候选补丁仅改 Python 条件。适用的 Apache-2.0 全文见 third_party/flag_gems/LICENSE。 |
| [FlashInfer 调研版本 · eeb1325](https://github.com/flashinfer-ai/flashinfer/blob/eeb132524035005768a580637383eac9d83a2683/flashinfer/decode.py) | Apache-2.0，另有模块级许可。依赖 TVM FFI、CUTLASS DSL 等。仅查源码，未在旧环境混装。 |
| [CUTLASS · 2e1c24e](https://github.com/NVIDIA/cutlass/tree/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a) | BSD-3-Clause。C++ 模板与 CUDA 工具链，SM80 系列 MMA 技术适合 Ada。未采用要求 SM90+ 的路径，未编译。 |
| [FlashAttention · a05e382](https://github.com/Dao-AILab/flash-attention/tree/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd) | BSD-3-Clause，作者见 AUTHORS。FA2 支持 Ada，但该版本要求 PyTorch 2.2+，本机 2.1.2。FA3 的 Hopper 路径不适用。 |
| [llm.c · f1e2ace](https://github.com/karpathy/llm.c/tree/f1e2ace651495b74ae22d45d1723443fd00ecd3a) | MIT，Andrej Karpathy。CUDA 与 cuBLAS 训练算子参考。未引入训练框架。 |
| [BBuf · 42ecc92](https://github.com/BBuf/how-to-optim-algorithm-in-cuda/tree/42ecc924ea5eb9e271fde67c179050237c3269af) | 根目录未见统一许可，子项目各有归属。仅查资料目录，未复用源码或译文。 |
| [ModelServe · 217b012](https://github.com/wjy-Jerry/ModelServe/blob/217b0129a08d9e3c02a94ba053e4c7b7ead1155a/scripts/serve_transformers.py) | MIT，ModelServe contributors，0.2.0rc1。完整包要求 Python ≥3.11。仅加载独立 FastAPI 脚本，在 3.10 下直接注入模型。另查 scripts/rmsnorm_triton.py，它单测独立 RMSNorm，未被用作融合基线。 |
| [Qwen2.5-0.5B-Instruct · 7ae5576](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) | Apache-2.0。模型与 tokenizer 仅下载到实验缓存，校验清单在 results/qwen.sha256。 |
| [Transformers 4.49.0](https://github.com/huggingface/transformers/tree/v4.49.0/src/transformers/models/qwen2) · [PyTorch 2.1.2](https://github.com/pytorch/pytorch/tree/v2.1.2) · [Triton 2.1.0](https://github.com/triton-lang/triton/tree/v2.1.0) | 分别为 Apache-2.0、BSD 风格、MIT。按发行包版本直接依赖。CUDA、cuBLAS 与 Nsight 由 NVIDIA 单独许可，未打包。 |

## KernelForge 的改动

- fused.py 独立实现连续行的推理特化。FlagGems 支持动态行列步长，逐元素先除以 N，超过 4096 列时分两遍。此实现对 N、EPS 做编译期特化，先归约再乘倒数，使用有边界检查的 32 位偏移。少于 256 行用 4 个 warp，其余用 2 个。提供中间舍入开关、别名保护和按设备、类型、形状、精度模式分键的已编译入口缓存。只缓存 16 字节对齐指针的入口，不缓存输入或流。
- model.py 在 24 层的注意力输出与 MLP 之间接入，克隆待写残差来保留调用者输入。long_context.py 为单个模型实例绑定 HND 路由，沿用原有 RoPE、KV 更新、投影与 Prefill。没有改写 Transformers 安装文件。
- bench.py、ablate.py、blas.py、launch_trace.py 和 verify_trace.py 用于测量、消融、编译资源查询和启动证据匹配。GEMM 设备函数属于 LeetCUDA，GQA 计算属于 FlashInfer。KernelForge 在这两项上的工作是绑定、兼容性修复、调度和验证。

## FlashInfer 回补候选

[旧版上游测试](https://github.com/flashinfer-ai/flashinfer/blob/b64d5c9d692c036358bdc29c6b7557ab1a900a2e/python/tests/test_tensor_cores_decode.py) 的单请求分组覆盖 1、4、8。14 个 Q 头、2 个 KV 头触发旧版的无条件分组检查，即便启用 Tensor Core 也会抛出要求启用它的异常。已核对 wheel 与旧版 decode.py 的 SHA256 均为 0f654a6f2de7a8d9204928bbb1d495f64f21ee78dc959401b9220f7796db4e42。

[补丁](candidate/flashinfer-0.1.1.patch) 仅对非 Tensor Core 路径保留原检查。运行 `bash candidate/check.sh` 比较修改前后与 8∶1 对照，再用 `(source candidate/local.sh && python candidate/test_gqa7.py)` 验证两种布局和两种精度。可在旧版本根目录执行 `git apply --check /path/to/flashinfer-0.1.1.patch`，将独立回归用例放到 python/tests 下评审。调研版已无同一处检查。未对其提出缺陷主张，未发 Issue 或 PR。
