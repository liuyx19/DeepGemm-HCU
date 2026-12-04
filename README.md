# DeepGemm-HCU

DeepGEMM 的海光 HCU 移植与优化版，面向 DeepSeek 预填充中的稠密 NT 矩阵乘（`C = A @ B.T`）。仓库提供 gfx936 原生 HIP 的 BF16、W8A8 路径，以及针对两个固定形状的 BF16 权重复用入口。大矩阵路径使用 wave64 BF16 MMAC、权重预排、显存直达 LDS、面板预取与分段同步，在 GPU 上完成 FP32 累加和 BF16 写出。

移植以 DeepInfer 锁定的 DeepGEMM 提交为起点，在 gfx936 上重新实现设备端。这里提供单独的 HIP 后端，接口覆盖稠密投影。FlashMLA、分组 MoE 和 FP8／FP4 块尺度 GEMM 由各自的上层或其他后端处理。[DeepInfer 源码基线](https://github.com/deepseek-ai/DeepInfer/tree/68f0edbe7f273b2465303b014a5b763b0d3643df) · [DeepGEMM 源码基线](https://github.com/deepseek-ai/DeepGEMM/tree/09e7d8e7edfb12b84042526bff814844b2c1dbbf)

## 适用平台

| 项目 | 已验证范围 |
| --- | --- |
| 硬件 | 海光 HCU `gfx936`，性能数据取自单张 80 CU 设备 |
| 运行环境 | Linux、海光 DTK HIP 运行时、HIP 版 PyTorch |
| 编译和加载 | 通用 HIP 路径用 DTK dcc 25.10 编译。固定形状路径另需支持 gfx936 的 DTK Triton，使用其 `CompiledKernel` 加载随仓库提供的 `.hsaco` |
| 通用数据类型 | BF16 输入、FP32 累加，输出 BF16 或 FP32。W8A8 使用 INT32 累加，可输出 INT32，或用 FP32 行／通道尺度反量化 |
| 固定形状 BF16 | `M × N × K = 4096 × 7168 × 16384` 或 `16384 × 128 × 512`，BF16 输入输出、FP32 累加 |

其他 HCU 架构及其他 Triton 构建的兼容性有待验证。固定形状路径的激活与输出须连续且 16 字节对齐，同一输入和输出应使用独立存储。

## 性能与正确性

固定形状大矩阵每次执行 **962.0727 GFLOP**（`2 × M × N × K`，一次乘加计两次浮点运算）。以 **491.52 TFLOP/s** 为单卡 BF16 名义峰值。

| 实验 | 中位 GPU 时间 | 有效吞吐 | 名义峰值达成率 |
| --- | ---: | ---: | ---: |
| 前一留用版 | 2.48992 ms | 386.39 TFLOP/s | 78.61% |
| 当前留用版 | **2.47592 ms** | **388.57 TFLOP/s** | **79.06%** |

当前值合并两次独立确认的 122 个样本，每次以 A1/A2/B 轮换采集 61 组。首轮与次轮的候选中位数为 2.47552 ms 和 2.47600 ms。同轮配对节省 11.28 µs 和 12.72 µs，对应 A/A 绝对差中位数 7.52 µs 和 8.96 µs。GPU Event 测量采用预热后的完整算子调用，含每次动态 A 读取和 C 写回。固定 B 预排、首次编译／加载和输出分配在计时外完成。测量时关闭 profiler。[原始计时与正确性记录](performance-results.json)

整数、正态以及混合幅值的三类 BF16 输入，完整输出与前一留用版逐位一致。另有 128 份独立压力输出逐位通过。归档测试对应原始代码对象。发布用代码对象清除了调试数据，`.text` 与其他运行时装载段保留原字节。

真实 Prefill 中，原生 HIP 路径也完成过 TP8 投影级回放。260K 固定 IDs 的两处代表数据如下，口径为轮换测量中每组最慢 rank 的 GPU 算子耗时中位数，输出在 8 张卡上逐位一致。

| 投影 | 原运行路径 A1 / A2 | HIP 后端 | 配对节省中位数 |
| --- | ---: | ---: | ---: |
| 16 行尾部 Q_B | 0.246 / 0.242 ms | 0.197 ms | 65.0 µs |
| 单行 LM Head | 0.263 / 0.265 ms | 0.234 ms | 32.6 µs |

真实回放共 48 个命中，通用 HIP 候选有 28 个逐位一致，多种大投影仍慢于原运行路径。上述两张表是两条路径各自的算子级测试。当前固定形状大矩阵版的 130K／260K 整请求 TTFT 尚未测量。

## 运行固定形状 BF16

在仓库根目录运行。下面的代码用合成整数激活和权重做完整 BF16 输出检查，并输出稳态 GPU 时间。建议预留至少 3 GiB 设备显存。

```bash
python3 benchmark.py --device 0 --samples 61
```

在应用中固定权重只准备一次。权重为 `[N, K]`，激活为 `[M, K]`，输出为 `[M, N]`。在使用张量的流上构造算子，也可提前分配输出缓冲区供后续调用复用。

```python
from prepared_bf16 import PreparedBF16NT

op = PreparedBF16NT(weight_bf16)
output = op(activation_bf16)
```

## 构建通用 HIP 后端

```bash
hipcc -O3 -std=c++17 --offload-arch=gfx936 -fno-fast-math -ffp-contract=off \
  -shared -fPIC nt_gemm.hip -o libdeepgemm_gfx936.so

sha="$(sha256sum libdeepgemm_gfx936.so | cut -d' ' -f1)"
python3 smoke.py --lib ./libdeepgemm_gfx936.so --sha "$sha"
```

`api.py` 中的 `NativeGemm` 提供 `bf16_gemm_nt`、`int8_gemm_nt` 和 `quantize_int8`。通用 GEMM 的 A、B、C 均采用单位内维跨度。BF16 的 K 须为 4 的倍数，INT8 的 K 须为 8 的倍数。安装 LightOp 时可给冒烟测试加 `--check-lightop`，复核量化值和尺度。

## 源码与许可证

`nt_gemm.hip` 是通用后端源码。`paired_bf16_gfx936.amdgcn` 是针对大矩阵的汇编源码，`prepared_bf16.py` 提供权重预排与调用入口，`paired_bf16_gfx936.hsaco` 为该入口使用的代码对象。仓库沿用 DeepGEMM 的 MIT 许可证与版权声明。[LICENSE](LICENSE)
