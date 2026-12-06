## 基础设施：被低估的幕后英雄

既然你已经掌握了我们在模型构建与训练方面的全部经验，接下来让我们直面那个至关重要却常被低估的环节——它既可能成就你的项目，也可能掏空你的预算：**基础设施（Infrastructure）**。无论你的日常工作聚焦于训练框架、模型架构还是数据策展，理解基础设施的基本原理都能帮助你识别训练瓶颈、优化并行策略、排查吞吐量异常（退一步讲，至少也能让你更高效地与基础设施团队沟通！）。

大多数从事模型训练的人都极度关注模型架构与数据，却鲜少有人真正了解基础设施的底层细节。基础设施的专业知识往往只掌握在框架开发者和集群工程师手中，其他人则将其视为一个“已解决的问题”：租几台 GPU、装上 PyTorch，然后直接开跑。我们在 384 张 H100 上耗时近一个月训练 SmolLM3，总计处理了 11 万亿（11T）个 token……这一路绝非坦途！期间我们接连遭遇了节点故障、存储瓶颈和任务重启（详见[《预训练马拉松》](../training-marathon/)一章）。你必须提前制定完善的应急预案与容错策略，才能让大规模训练保持平稳与低运维成本。

本章旨在弥合这一知识鸿沟。你可以将它视为一份面向硬件层的实战指南，聚焦于与模型训练息息相关的核心问题。（注：每个小节开头都附有 TL;DR 摘要，方便你按需选择阅读深度。）

前两大节将深入剖析硬件运作的底层原理：一张 GPU 内部究竟由什么构成？显存层级是如何运作的？CPU 与 GPU 之间如何通信？后续章节还会讨论采购 GPU 时的考量因素，以及在启动长周期训练前如何全面压测硬件。最重要的是，在每一步中，我们都会展示如何亲手测量与诊断这些系统。接下来的基础设施下篇则更加侧重实战：你会看到如何构建具备高容错能力的训练基建，以及如何把训练吞吐压榨到极致。

本章的终极主旨只有一个：**定位瓶颈，并消除瓶颈！**

不妨把这一章当作培养硬件直觉的契机——让你真正理解为什么某些工程决策如此关键。当你明白模型的激活值（Activations）必须流经多层缓存，而每一层都有截然不同的带宽与延迟特性时，你就会自然而然地思考如何编排计算来最小化数据搬运。当你看到跨节点通信比节点内通信慢上几个数量级时，你就会深刻理解为什么并行策略的排布如此举足轻重。

现在，让我们先“拆开”一张 GPU，看看它的内部构造。

---

## GPU 内部剖析：微架构详解

从本质上讲，GPU 是一种面向**高吞吐量（Throughput）**而非**低延迟（Latency）**优化的大规模并行处理器。与擅长快速执行少量复杂指令流的 CPU 不同，GPU 通过同时执行数以千计的简单运算来实现极致性能。

理解 GPU 性能的关键在于认识到：性能不仅仅取决于原始算力，更取决于**计算与数据搬运之间的协同博弈**。一块 GPU 哪怕拥有每秒数百万亿次的理论算力，如果数据无法以足够快的速度送达计算单元，这些算力也会白白闲置。因此，我们必须同时理解**显存层级（数据如何流动）**与**计算流水线（运算如何执行）**。

简而言之，在最高抽象层面上，GPU 只做两件核心工作：

1. **搬运与存储数据**（显存系统）。
2. **对数据执行有效运算**（计算流水线）。

在接下来的几个小节中，我们将分别拆解这个等式的两端：GPU 如何进行计算（FLOPs、Tensor Core、数值精度），以及它如何搬运数据（即从高带宽显存 HBM 到寄存器的完整显存层级）。

### 计算单元与 FLOPs

<div markdown="1" class="announce">

**TL;DR**：GPU 算力以 FLOPs（每秒浮点运算次数）衡量。现代 GPU（如 H100）在低精度下能释放远高于高精度的吞吐：BF16 下为 990 TFLOPs，而 FP32 下仅为 67 TFLOPs。然而，受限于显存瓶颈，真实核函数的实测性能通常为理论峰值的 70%–77%。业界最先进（SOTA）的端到端训练效率——即**模型算力利用率（MFU, Model FLOPs Utilization）**——大约在 20%–41% 之间。规划训练任务时，务必采用实测可达指标，切勿直接套用厂商的理论宣传峰值。

</div>

GPU 的计算性能以每秒浮点运算次数（FLOPs, Floating-Point Operations per Second）衡量。1 次 FLOP 代表一次基本算术运算（例如 `a + b`），而现代 GPU 每秒能够执行数百万亿次浮点运算（TFLOPs）。

GPU 计算架构的基本构建块是**流多处理器（SM, Streaming Multiprocessor）**，它们是能够并行执行指令的独立处理单元。每个 SM 内部包含两类核心：负责常规浮点运算的 **CUDA Core**，以及专门针对矩阵乘法优化的 **Tensor Core**——矩阵乘法是深度学习的绝对主力运算，对 Transformer 模型的性能起决定性作用。

现代 GPU 在单颗芯片上集成了上百个 SM。例如，我们集群所采用的 [H100](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) SXM5 版本内置了 132 个 SM。每个 SM 独立运作，以 32 个线程为一组（称为一个 **Warp**，线程束）<d-footnote>根据 [Lindholm et al., 2008](https://www.cs.cmu.edu/afs/cs/academic/class/15869-f11/www/readings/lindholm08_tesla.pdf)，Warp 一词源自纺织业中的“经线”（人类最早的并行线束技术）。其他 GPU 编程模型中的对应概念包括：WebGPU 中的 [subgroups](https://github.com/gpuweb/gpuweb/pull/4368)、DirectX 中的 [waves](https://microsoft.github.io/DirectX-Specs/d3d/HLSL_SM_6_6_WaveSize.html) 以及 Metal 中的 [simdgroups](https://developer.apple.com/documentation/metal/compute_passes/creating_threads_and_threadgroups#2928931)。</d-footnote>步调一致地执行指令。为此，SM 依赖另一关键组件——**线程束调度器（Warp Scheduler）**：通过在不同 Warp 之间动态分配与切换指令，当某个 Warp 因等待数据而停顿时，调度器可以立刻切换执行其他就绪的 Warp，从而“隐藏”访存延迟。这种 **SIMT（Single Instruction, Multiple Threads，单指令多线程）** 执行模型意味着同一 Warp 内的所有线程会同时对不同数据执行相同的指令。

{% embed embeds/e71_gpu-sm-architecture.html 450 单个 GPU 内的多个流多处理器（SM）架构示意图 %}

凭借上百个 SM 同时并发调度多个 Warp，单张 GPU 可以并行运行数以万计的线程。正是这种大规模并行能力，使 GPU 在深度学习占主导地位的矩阵运算中所向披靡。

在讨论 FLOPs 时，**数值精度至关重要**。Tensor Core 支持在[多种精度](https://en.wikipedia.org/wiki/Floating-point_arithmetic#Other_notable_floating-point_formats)下运行（FP64、FP32、FP16/BF16、FP8、FP4）。因此，不同数据类型所能达到的算力吞吐差异极大，往往相差数个数量级。更低精度的格式之所以能带来更高的吞吐量，是因为它们需要搬运的数据量更少，且能在相同的芯片面积内塞入更多算术逻辑单元。过去低精度因容易引发训练不稳定而被回避，但如今得益于一系列新技术突破，无论训练还是推理都在加速向 FP8 乃至 FP4 等超低精度演进。<d-footnote>想深入了解我们在 FP8 混合精度训练方面的实践经验，请参阅 [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)。</d-footnote>

下表汇总了不同代际 NVIDIA GPU 在各数值精度下的理论峰值算力（TFLOPs）：

| 精度 / GPU 型号 | A100 | H100 | H200 | B100 | B200 |
| --- | --- | --- | --- | --- | --- |
| **FP64** | 9.7 | 34 | 34 | 40 | 40 |
| **FP32** | 19.5 | 67 | 67 | 80 | 80 |
| **FP16/BF16** | 312 | 990 | 990 | 1,750 | 2,250 |
| **FP8** | - | 3,960 | 3,960 | 4,500 | 5,000 |
| **FP4** | - | - | - | 9,000 | 10,000 |

*数据来源：NVIDIA、SemiAnalysis*

低精度带来的算力跃升不仅关乎绝对速度，更标志着数值计算范式的根本转变。FP8 与 FP4 让模型在**单位功耗（每瓦特）**和**单位时间（每秒）**内完成更多有效计算，成为大规模训练与推理的必由之路。H100 在 FP8 下高达 3,960 TFLOPs，较 FP16/BF16 提升 4 倍；而 B200 在 FP4 下更是将这一数字推向了 10,000 TFLOPs。

需要注意的是，这些理论峰值 FLOPs 代表的是**理想条件下可达到的最大计算吞吐**——前提是所有计算单元满载运行且数据随取随用。在实际场景中，真实性能高度取决于工作负载能否持续“喂饱”计算单元，以及算子能否高效地映射到硬件指令上。

由于 SmolLM3 计划在 NVIDIA H100 80GB HBM3 GPU 上训练，我们首先用真实基准测试检验了 H100 的理论 TFLOPs 与实际表现之间的差距。我们采用了 [SemiAnalysis GEMM 基准测试](https://www.ray.so/#theme=prisma&darkMode=false&code=IyBBTUQgVklQIGltYWdlCmFsaWFzIGRydW49InN1ZG8gZG9ja2VyIHJ1biAtLXByaXZpbGVnZWQgLS1uZXR3b3JrPWhvc3QgLS1kZXZpY2U9L2Rldi9rZmQgLS1kZXZpY2U9L2Rldi9kcmkgLS1ncm91cC1hZGQgdmlkZW8gLS1jYXAtYWRkPVNZU19QVFJBQ0UgLS1zZWN1cml0eS1vcHQgc2VjY29tcD11bmNvbmZpbmVkIC0taXBjPWhvc3QgLS1zaG0tc2l6ZT0xOTI2IC0tcm0gLWl0IgpkcnVuIHNlbWlhbmFseXNpc3dvcmsvYW1kLW1hdG11bDpsYXRlc3QKRElTQUJMRV9BREROX0hJUF9MVD0wIFBZVE9SQ0hfVFVOQUJMRV9PUF9FTkFCTEVEPTEgcHl0aG9uIG1hdG11bC5weQoKI0FNRCBweXBpIG5pZ2h0bHkKZHJ1biBhbWQtbGF0ZXN0LXB5cGktbmlnaHRseS1tYXRtdWwKUFlUT1JDSF9UVU5BQkxFX09QX0VOQUJMRUQ9MSBweXRob24gbWF0bXVsLnB5CgojIEFNRCBweXBpIHN0YWJsZSBQeVRvcmNoIDIuNS4xCmRydW4gc2VtaWFuYWx5c2lzd29yay9hbWQtbGF0ZXN0LXB5cGktc3RhYmxlLW1hdG11bApQWVRPUkNIX1RVTkFCTEVfT1BfRU5BQkxFRD0xIHB5dGhvbiBtYXRtdWwucHkKCiMgTnZpZGlhIHN0YWJsZSAyNC4wOQphbGlhcyBkcnVuPSJkb2NrZXIgcnVuIC0tcm0gLWl0IC0tZ3B1cyBhbGwgLS1pcGM9aG9zdCAtLW5ldD1ob3N0IC0tc2htLXNpemU9MTkyNiIKZHJ1biBzZW1pYW5hbHlzaXN3b3JrL252aWRpYS1tYXRtdWw6bGF0ZXN0CnB5dGhvbiBtYXRtdWwucHkKCg&language=shell)，该测试基于 Meta 训练 Llama 70B 时的[真实矩阵乘法形状（Shape）](https://newsletter.semianalysis.com/p/mi300x-vs-h100-vs-h200-benchmark-part-1-training#general-matrix-multiply-gemm-performance)来评估吞吐量。

下表展示了在 H100 80GB GPU 上，针对 Llama 70B 训练负载中不同矩阵形状与数值精度的实测 TFLOPs：

| 矩阵形状 $(M, N, K)$ | FP64 `torch.matmul` | FP32 `torch.matmul` | FP16 `torch.matmul` | BF16 `torch.matmul` | FP8 `TE.Linear` (`autocast, bias=False`) | FP8 `torch._scaled_mm` (`e5m2/e4m3fn`) | FP8 `torch._scaled_mm` (`e4m3`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `(16384, 8192, 1280)` | 51.5 TFLOPs | 364.5 TFLOPs | 686.5 TFLOPs | 714.5 TFLOPs | 837.6 TFLOPs | 1226.7 TFLOPs | 1209.7 TFLOPs |
| `(16384, 1024, 8192)` | 56.1 TFLOPs | 396.1 TFLOPs | 720.0 TFLOPs | 757.7 TFLOPs | 547.3 TFLOPs | 1366.2 TFLOPs | 1329.7 TFLOPs |
| `(16384, 8192, 7168)` | 49.5 TFLOPs | 356.5 TFLOPs | 727.1 TFLOPs | 752.9 TFLOPs | 1120.8 TFLOPs | 1464.6 TFLOPs | 1456.6 TFLOPs |
| `(16384, 3584, 8192)` | 51.0 TFLOPs | 373.3 TFLOPs | 732.2 TFLOPs | 733.0 TFLOPs | 952.9 TFLOPs | 1445.7 TFLOPs | 1370.3 TFLOPs |
| `(8192, 8192, 8192)` | 51.4 TFLOPs | 372.7 TFLOPs | 724.9 TFLOPs | 729.4 TFLOPs | 1029.1 TFLOPs | 1404.4 TFLOPs | 1397.5 TFLOPs |

**验证理论性能**

实测清晰揭示了理论峰值与可达性能之间的差距。对于 **FP64 Tensor Core** 运算，我们实测得到 49–56 TFLOPs，相当于理论峰值（67 TFLOPs）的 74%–84%。对于 **TF32**（TensorFloat-32，PyTorch 默认在 Tensor Core 上执行 FP32 张量乘法时采用的格式），实测达到 356–396 TFLOPs，相当于稠密计算理论峰值（约 495 TFLOPs）<d-footnote>[NVIDIA 官方规格表](https://www.nvidia.com/en-us/data-center/h100/)常标注稀疏算力（例如 TF32 为 989 TFLOPs），该数值假设启用了 2:4 结构化稀疏。我们的基准测试面向常规稠密矩阵乘法，其理论峰值约为稀疏峰值的一半（约 495 TFLOPs）。</d-footnote>的 72%–80%。尽管这两类精度展现出了极高的硬件利用率，但在现代深度学习训练中很少使用：FP64 计算代价过于昂贵，而 TF32 则被性价比更高的 BF16 与 FP8 所取代。

对于 **BF16** 运算，我们在不同矩阵形状下稳定取得了 714–758 TFLOPs，约占 H100 理论峰值（990 TFLOPs）的 72%–77%。在实际工程负载中，这已经是非常出色的硬件利用率！

<div markdown="1" class="takeaway">

**📊 模型算力利用率（Model FLOPs Utilization, MFU）**

核函数微基准测试衡量的是裸算力 TFLOPs，而端到端训练效率则由**模型算力利用率（MFU）**刻画：即模型有效计算量与硬件理论峰值算力的比值。

我们的 BF16 矩阵乘法基准实测达到 H100 理论峰值的 72%–77%，这代表了当前软硬件环境在**核函数层级**所能触及的性能上限。端到端训练的 MFU 必然更低，因为训练过程中还包含更复杂的非矩阵乘法算子、分布式通信开销以及其他辅助计算。

**业界 SOTA 训练 MFU 参考**：Meta 训练 Llama 3 405B 时取得了 38%–41% 的 MFU；DeepSeek-V3 在受限于 MoE 架构通信瓶颈的 GPU 上达到了约 20%–30% 的 MFU；而我们在 SmolLM3 上取得了约 30% 的 MFU（后文将详述）。端到端 MFU 与核函数上限之间的差距，很大一部分来源于分布式训练中的跨节点通信开销。考虑到核函数上限约为 77%，这些端到端数据其实已经达到了可达矩阵乘法性能的 50%–55% 效率。推理负载有时可以达到更高的 MFU（>70%，更接近裸矩阵乘法性能），不过来自生产环境的公开实测数据较为稀缺。

</div>

相比之下，**FP8** 的测试结果更加耐人寻味。我们对比了三种不同的矩阵乘法实现/核函数<d-footnote>[Kernel（核函数）](https://modal.com/gpu-glossary/device-software/kernel)是 CUDA 代码的基本执行单元。</d-footnote>：

使用 PyTorch 的 `torch._scaled_mm` 核函数（采用 `e4m3` 精度），我们在不同矩阵形状下达到了 1,210–1,457 TFLOPs，大约是理论峰值 3,960 TFLOPs 的 31%–37%。为什么利用率百分比反而下降了？FP8 较低的理论占比并不意味着实现低效，而是反映了一个物理现实：**随着计算吞吐量成倍飙升，这些操作越来越受限于显存带宽（Memory-Bound）**。Tensor Core 消费 FP8 数据的速度远快于显存系统供数的速度，显存带宽成为了首要制约因素。

另一方面，[Transformer Engine](https://github.com/NVIDIA/TransformerEngine) 的 `TE.Linear` 在不同形状下取得了 547–1,121 TFLOPs，而 `torch._scaled_mm` 则始终保持更高的吞吐。这给我们上了一堂重要的工程课：**核函数实现至关重要——即便针对完全相同的硬件特性，API 与底层实现的选择也可能导致 2–3 倍的性能差异。**

在 SmolLM3 的训练规划中，这些实测数据帮助我们建立了切实可行的吞吐预期。当你在规划自己的训练任务时，务必以实测可达数值而非纸面理论峰值为准。

<div markdown="1" class="algorithm">

**🔧 计算能力版本（Compute Capability, CC）**

除了选对核函数 API，我们还必须确保这些核函数是针对正确的硬件架构代际编译的。**计算能力（Compute Capability, CC）** 是 NVIDIA 用于将物理 GPU 硬件细节从 PTX 指令集中抽象出来的版本体系，决定了 GPU 所支持的指令集与硬件特性。

**为何至关重要**：针对较新计算能力编译的核函数可能无法在旧硬件上运行；反之，如果代码没有针对目标 GPU 的计算能力编译，则会错失关键架构优化。更糟糕的是，深度学习框架有时会静默回退到次优核函数——我们就曾发现 PyTorch 在我们的 H100 上竟然调用了 `sm_75` 核函数（Compute Capability 7.5，原本为 Turing 架构 GPU 设计），引发了莫名其妙的性能骤降。PyTorch 社区中也记录过[类似案例](https://discuss.pytorch.org/t/performance-issue-torch-matmul-selecting-cutlass-sm75-kernel-for-a100/220682/3)，框架为了兼容性往往默认选择更老旧而非最优的核函数。这一看似微小的细节，足以决定同一块硬件究竟跑出 720 TFLOPs 还是只有 500 TFLOPs。

使用预编译库或自定义核函数时，务必检查它们是否针对当前硬件的计算能力编译，以确保兼容性与最佳性能。例如，核函数名称中的 `sm90_xmma_gemm_..._cublas` 表示该核函数针对 SM 9.0（Compute Capability 9.0，即 H100 架构）编译。

你可以通过命令 `nvidia-smi --query-gpu=compute_cap` 查询当前 GPU 的计算能力，或查阅 NVIDIA CUDA C 编程指南中的 [Compute Capability 章节](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#compute-capabilities)获取完整技术规格。

</div>

正如我们刚才所见，当低精度令计算速度突飞猛进时，GPU 显存迅速演变为主要瓶颈。接下来，让我们深入探究 GPU 显存层级是如何运作的，以及瓶颈究竟是如何产生的。

### GPU 显存层级：从寄存器到 HBM

<div markdown="1" class="announce">

**TL;DR**：GPU 将显存组织成多层金字塔结构，从极快但容量极小（寄存器、共享内存）过渡到较慢但容量庞大（HBM 主显存）。理解这一层级至关重要，因为现代 AI 负载常常处于**访存受限（Memory-Bound）**状态：瓶颈在于搬运数据，而非执行计算。算子融合（如 Flash Attention）通过将中间结果驻留在高速片上存储中、避免写回慢速 HBM，可实现 2–4 倍加速。基准实测表明，H100 的 HBM3 在大块数据传输下可持续达到约 3 TB/s，与理论规格高度吻合。

</div>

理解 GPU 显存层级是编写高性能核函数的基石。GPU 执行任何计算都需要从显存读写数据，因此清楚各层级的数据传输速率至关重要。

为了直观了解显存操作在真实 GPU 中的流动方式，我们先来看一张来自 [NVIDIA Nsight Compute 的 Memory Chart（显存流向图）](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#memory-chart)。该性能剖析视图能够以图形化方式呈现任意核函数在不同显存单元之间的数据流动：

![H100 上执行 FP64 矩阵乘法时，数据在 GPU 显存层级中流动的 Nsight Compute Memory Chart](/assets/images/image_2881384e-bcac-80d6-84fe-d705cb1eae0a.png)

总体而言，Memory Chart 同时展示**逻辑单元**（绿色，如 Global、Local、Texture、Surface、Shared）与**物理单元**（蓝色，如 L1/TEX 缓存、共享内存 Shared Memory、L2 缓存、设备显存 Device Memory）。各单元之间的连线代表单元间发生的指令数（Inst）或请求数（Req），连线颜色则直观反映峰值利用率百分比：从闲置（0%）到满载饱和（100%）。

你可以使用 [NVIDIA Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) 为任意核函数生成类似的 Memory Chart：

```bash
## 针对特定核函数执行完整的显存负载剖析
ncu --set full --kernel-name "your_kernel_name" --launch-skip 0 --launch-count 1 python your_script.py
## 剖析完成后，在 Nsight Compute GUI 中打开结果文件即可查看 Memory Chart
```

它能提供以下几项核心诊断洞察：

- **定位瓶颈**：处于饱和状态的连线（以红/橙色标示）直接指明数据搬运受阻的环节。
- **评估缓存效率**：L1/TEX 与 L2 缓存的命中率揭示了核函数对显存层级的利用程度。
- **审视访存模式**：逻辑单元与物理单元之间的流量分布展现了核函数是否具备良好的空间/时间局部性。
- **监控端口利用率**：即便整体聚合带宽看似未打满，单个共享数据端口也可能已经发生饱和。

在我们展示的这个具体案例（H100 上的 FP64 矩阵乘法）中，你可以清晰追踪指令在显存层级中的流向：Global Load 指令向 L1/TEX 缓存发起请求；若未命中则继续向 L2 缓存发起请求；若 L2 仍未命中则最终访问设备显存（HBM）。单元内部的彩色矩形条表示端口利用率——哪怕单条链路尚未触及峰值，共享数据端口本身也可能已经饱和。

下面我们来剖析支撑这张流向图的底层显存层级。现代 GPU 依据速度、容量与成本的权衡，将存储组织为层级结构，这一设计根植于物理定律与电路面积约束。

<div markdown="1" class="takeaway">

**💡 优化显存层级访问的核心准则**

为了获得最佳性能，应极力**减少对慢速存储层级（HBM）的访问流量**，同时**最大化高速片上层级（共享内存、寄存器）的复用率**。

</div>

![H100（SXM5）GPU 显存层级架构示意图（来源：Aleksa Gordić《Inside NVIDIA GPUs》）](/assets/images/image_2881384e-bcac-801d-9f3d-c875181b9dd1.png)

位于这一金字塔最底层的是 **HBM（High Bandwidth Memory，高带宽显存）**，即 GPU 的主显存，也称为**全局显存（Global Memory）**或**设备显存（Device Memory）**。H100 配备了 HBM3，理论带宽高达 3.35 TB/s。HBM 是整个显存层级中容量最大、但速度最慢的一层。

沿着金字塔向上靠近计算单元，我们依次遇到速度越来越快、容量越来越小的存储层级：

- **L2 缓存（L2 Cache）**：一块由全芯片所有 SM 共享的大容量片上 SRAM 缓存，通常在几十 MB 量级。H100 的 L2 缓存容量为 50 MB，带宽约 13 TB/s。
- **L1 缓存与共享内存（L1 Cache & Shared Memory, SMEM）**：每个 SM 都拥有独立的 L1 缓存和可由程序员显式管理的共享内存，二者共享同一块物理 SRAM 空间。H100 每个 SM 拥有 256 KB 合并空间，单 SM 带宽约 31 TB/s。
- **寄存器文件（Register Memory, RMEM）**：位于层级最顶端、紧贴计算单元的最快存储。寄存器为单个线程私有，单 SM 有效带宽高达约 100 TB/s 量级。

这种金字塔层级之所以存在，是因为用于缓存和寄存器的 **SRAM** 速度极快，但晶体管面积庞大且造价高昂；而用于 HBM 的 **DRAM** 集成度高、成本低廉，但访问速度更慢。最终结果是：越靠近计算单元的存储越快但容量越小，越远离计算单元的存储容量越大但速度越慢。

**为何如此重要**

吃透这一显存层级是核函数优化的必修课。核心洞见在于：**访存受限（Memory-Bound）算子的执行时间取决于数据搬运速度，而非计算速度。** 正如 [Horace He](https://upload.wikimedia.org/wikipedia/commons/b/b2/Hausziege_04.jpg) 在名篇[《从第一性原理让深度学习飞起来（Making Deep Learning Go Brrrr from First Principles）》](https://horace.io/brrr_intro.html)中所指出的：*从显存加载 → 自乘两次 → 写回显存* 与 *从显存加载 → 自乘一次 → 写回显存* 所耗费的时间几乎完全相同。相对于显存读写而言，多出来的那次算术运算几乎是“免费”的。

这正是**算子融合（Operator Fusion）**威力无穷的原因：将多个连续操作合并到单个核函数中，就能把中间结果直接保留在高速 SRAM 中，而无需在算子之间反复写回再读取慢速 HBM。Flash Attention 正是这一原则的典范之作。

<div markdown="1" class="takeaway">

**⚡ Flash Attention：显存层级优化的经典案例**

标准注意力（Standard Attention）实现之所以严重受限于显存带宽，是因为它必须在 HBM 中完整物化（Materialize）整个注意力分数矩阵：

1. 计算 `Q @ K^T` → 将 $N \times N$ 大小的注意力分数矩阵写入 HBM；
2. 执行 Softmax → 从 HBM 读出分数矩阵，计算后再写回 HBM；
3. 与 `V` 相乘 → 再次从 HBM 读出注意力分数矩阵并完成矩阵乘。

Flash Attention 通过**融合上述步骤**并将中间状态常驻 SRAM，实现了 2–4 倍的端到端加速：

- 不再一次性物化完整的 $N \times N$ 注意力矩阵，而是将输入切分为能够装入 SRAM 的分块（Tiles）逐块计算；
- 中间注意力分数全程停留在高速片上 SRAM 中，绝不落地到 HBM；
- 仅将最终的注意力输出写回 HBM。

**最终效果**：Flash Attention 将 HBM 的访存复杂度从 $O(N^2)$ 锐减至 $O(N)$，成功将一个严重访存受限的算子转化为能够充分压榨 GPU 算力的计算高效型算子。这正是高效核函数设计的精髓：**最小化慢速显存搬运，最大化高速片上计算。**

</div>

**实战验证：测量 H100 的真实 HBM3 带宽**

理解了理论层级后，让我们付诸实践，实测一下我们 H100 GPU 的真实显存带宽！此时基准测试工具就派上了大用场。

**NVBandwidth** 是 NVIDIA 开源的专用基准测试工具，用于精确测量 GPU 系统各路径的带宽与延迟。它支持使用拷贝引擎（Copy Engine）与核函数两种方式，评估主机到设备（Host-to-Device）、设备到主机（Device-to-Host）以及设备到设备（Device-to-Device）等各类内存拷贝模式。该工具在评估多卡互联（如 [NVLink](https://en.wikipedia.org/wiki/NVLink) 与 [PCIe](https://fr.wikipedia.org/wiki/PCI_Express)）及验证集群互联健康状态方面尤为实用。

你可以从 [NVIDIA 官方 GitHub 仓库](https://github.com/NVIDIA/nvbandwidth)安装 NVBandwidth。它会输出详尽的设备间带宽矩阵，非常适合用于定位性能瓶颈和验收 GPU 互联健康度。

我们可以使用其中的 `device_local_copy` 测试项来测量 H100 的本地显存带宽，该测试通过 `cuMemcpyAsync`<d-footnote>`cuMemcpyAsync` 是 CUDA 驱动层 API，用于在两个内存指针间异步拷贝数据，并能自动识别传输方向（主机到主机、主机到设备、设备到设备或设备到主机）。</d-footnote>在不同消息尺寸下测量单卡本地显存缓冲区之间的拷贝带宽：

```bash
$ ./nvbandwidth -t device_local_copy -b 2048
memcpy local GPU(column) bandwidth (GB/s)
           0         1         2         3         4         5         6         7
 0   1519.07   1518.93   1519.07   1519.60   1519.13   1518.86   1519.13   1519.33
```

{% embed embeds/e72_d3-line-chart.html 450 实测 H100 本地显存（HBM3）带宽曲线 %}

测试结果揭示了存储系统的一个普遍规律：**对于小尺寸消息（< 1 MB），系统处于延迟受限（Latency-Bound）状态**，而非带宽受限状态。发起显存传输的固定开销主导了总耗时，导致无法打满峰值带宽。而**当消息尺寸增大（$\ge$ 1 MB）后，读写双向各自均稳定达到约 1,500 GB/s 的持续带宽**。

由于本地拷贝同时包含从 HBM 读取源缓冲区和向 HBM 写入目标缓冲区两项操作，将读写带宽相加即可得到约 **3 TB/s 的总双向显存带宽**（读 1,519 GB/s + 写 1,519 GB/s），与 H100 HBM3 3.35 TB/s 的理论规格高度吻合。

### Roofline 性能模型

准确判断当前核函数究竟是**计算受限（Compute-Bound）**还是**访存受限（Memory-Bound）**，直接决定了哪类优化手段能真正奏效。通常面临两种截然不同的场景：

- 如果处于**访存受限**状态（大部分时间耗在数据搬运上），盲目堆砌更高算力毫无意义——你必须通过算子融合等手段压缩显存访问流量。
- 如果处于**计算受限**状态（大部分时间耗在执行浮点运算上），苦心优化访存模式也不会带来收益——你需要更强的算力硬件或更优的算法复杂度。

**Roofline（屋顶线）性能模型**为我们提供了一个可视化框架，用于精准刻画上述性能特征并定位优化空间。前文提到的 Nsight Compute 性能剖析工具内置了 Roofline 视图。下面是将 Roofline 模型应用于我们核函数时的实测结果：

![展示核函数性能边界的 Roofline 性能模型图（来源：NVIDIA Nsight Compute Profiling Guide）](/assets/images/image_2881384e-bcac-80ed-9bdf-c077977d77b8.png)

下面我们来拆解如何解读这张图表。它包含两条对数坐标轴：

- **纵轴（Performance，性能）**：展示核函数实测达到的算力（FLOPs），采用对数刻度以覆盖跨越数个数量级的算力范围。
- **横轴（Arithmetic Intensity，算术强度）**：表示计算量与显存访问流量的比值，单位为 **FLOPs/Byte**，同样采用对数刻度。

屋顶线本身由两条硬件物理边界构成：

- **显存带宽斜线（Memory Bandwidth Boundary）**：由 GPU 的显存传输速率（HBM 带宽）决定。落在该斜线上的性能受限于数据搬运速率。
- **峰值算力水平线（Peak Performance Boundary）**：由 GPU 的最大计算吞吐决定。落在该水平线上的性能受限于计算单元的执行速率。

两条边界的交点称为**脊点（Ridge Point）**，它标志着负载从访存受限区间过渡到计算受限区间的临界点。

由此可将图表划分为两个核心区域来诊断核函数表现：

- 位于**访存受限区**（斜线下方）的核函数受制于显存带宽。此时 GPU 处于“等数据”状态，提升算力于事无补。优化重点应放在降低显存流量上，例如采用算子融合、改善内存访问合并（Coalescing）或提高算术强度。
- 位于**计算受限区**（水平线下方）的核函数受制于计算吞吐。此时数据供应充足，但计算单元消化不过来。优化重点应转向算法改进或充分利用 Tensor Core 等专用计算单元。

图中的**实测点（Achieved Value）**标示了核函数当前所处的位置。该点到上方屋顶线边界的垂直距离，代表了剩余的优化空间：距离边界越近，说明该核函数越接近硬件物理极限。

在本例中，实测点位于访存受限区，表明通过优化显存数据流仍有可观的提速空间。<d-footnote>如需进一步深入 GPU 底层微架构（包括 CUDA Core、Tensor Core、显存层级与底层优化技巧的详尽解析），推荐阅读 [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)。</d-footnote>

了解完 GPU **内部**的运转机制后，现在让我们把视角拉远，探索 GPU 如何与外部世界通信。

---

## GPU 外部互联：GPU 如何与外界通信

前面我们剖析了 GPU 如何借助内部显存层级执行计算，但必须面对一个严峻的工程现实：**GPU 绝非孤立运作**。在任何计算开始之前，训练数据必须被加载进 GPU 显存；CPU 需要负责调度核函数与协调整体流程；而在分布式训练中，成百上千张 GPU 之间更是需要持续不断地交换激活值、梯度与模型权重。

这意味着外部通信基础设施同样至关重要。无论 GPU 内部的计算单元多么强劲，只要数据无法以足够快的速度从 CPU、存储系统或其他 GPU 送达，昂贵的算力集群就会陷入空转。透彻理解各条通信链路的带宽与延迟特性，是拉满硬件利用率、消除系统瓶颈的前提。

在本节中，我们将逐一检视连接 GPU 与外部世界的四条关键通信链路：

- **CPU–GPU 链路**（CPU 如何调度核函数并向 GPU 传输数据）
- **节点内 GPU–GPU 链路**（同一台服务器内的多张 GPU 如何互联通信）
- **跨节点 GPU–GPU 链路**（不同服务器上的 GPU 如何通过高速网络协同通信）
- **GPU–存储链路**（训练数据与检查点如何在存储系统与 GPU 显存之间流转，详见下一章）

每条链路都具有截然不同的带宽和延迟量级，弄清它们的特征有助于快速定位训练流水线的真正卡点。为了建立清晰的全局视图，我们绘制了一张简化拓扑图，突出展示了我们在 AWS P5 实例环境中最核心的硬件组件与通信链路：

{% embed embeds/e73_aws-bandwidth-bottleneck.html 450 AWS P5 实例架构中的关键组件与通信链路简化示意图 %}

如果这张图乍看之下有些复杂，不必担心——接下来我们将逐条拆解这些连接，并亲手测量它们的真实带宽，摸清每条链路的性能底细。

### CPU 到 GPU 通信

<div markdown="1" class="announce">

**TL;DR**：CPU 通过 PCIe 总线编排 GPU 工作；在我们的 AWS P5 实例上，CPU 到 GPU 的传输瓶颈落在 ~14.2 GB/s（PCIe Gen4 x8）。CPU–GPU 往返延迟约为 1.4 微秒（μs），这会带来核函数启动开销（Kernel Launch Overhead），对包含大量细碎小核函数的负载尤为致命——借助 CUDA Graphs 批量回放算子序列可大幅削减此类开销。在多路 CPU 系统上，**NUMA 亲和性**同样生死攸关：若 GPU 进程跑在了跨插槽的错误 CPU 上，会引入显著的额外延迟。而 Grace Hopper 等新一代超算芯片则通过 NVLink-C2C（900 GB/s vs. 128 GB/s）从根本上消除了 PCIe 瓶颈。

</div>

CPU 是整个 GPU 计算流程的“总指挥”，负责下发核函数（Kernel Launch）、管理显存分配以及协调数据传输。但 CPU 与 GPU 之间的通信速度究竟有多快？这取决于二者之间的 **PCIe（Peripheral Component Interconnect Express）** 互联链路。

理解这条链路至关重要，因为它直接影响三大核心指标：

- **核函数启动延迟（Kernel Launch Latency）**：CPU 将计算任务派发到 GPU 所需的耗时。
- **数据传输速度（Data Transfer Speed）**：主机内存与 GPU 显存之间搬运数据的速率。
- **同步开销（Synchronization Overhead）**：CPU 与 GPU 发生同步屏障时的等待代价。

现代 GPU 服务器的 CPU–GPU 互联架构历经了显著演进。早期系统多采用直连 PCIe 通道，而像 DGX H100 这样的现代高性能服务器则引入了更精密的 **PCIe 交换机（PCIe Switch）** 拓扑来高效挂载多张 GPU 与高速网卡。到了最新的 [GB200 架构](https://newsletter.semianalysis.com/p/nvidias-blackwell-reworked-shipment)，NVIDIA 更进一步将 CPU 与 GPU 直接集成在同一块印刷电路板上，彻底省去了外部 PCIe 交换机。

下面我们用 `lstopo` 工具查看 AWS P5 实例的真实物理拓扑，并实测这条关键链路的性能，定位潜在瓶颈：

```text
$ lstopo -v
...
HostBridge L#1 (buses=0000:[44-54])
    PCIBridge L#2 (busid=0000:44:00.0 id=1d0f:0200 class=0604(PCIBridge) link=15.75GB/s buses=0000:[45-54] PCISlot=64)
        PCIBridge L#3 (busid=0000:45:00.0 id=1d0f:0200 class=0604(PCIBridge) link=15.75GB/s buses=0000:[46-54] PCISlot=1-1)
            ...
            PCIBridge L#12 (busid=0000:46:01.4 id=1d0f:0200 class=0604(PCIBridge) link=63.02GB/s buses=0000:[53-53])
                PCI L#11 (busid=0000:53:00.0 id=10de:2330 class=0302(3D) link=63.02GB/s PCISlot=86-1)
                    Co-Processor(CUDA) L#8 (Backend=CUDA GPUVendor="NVIDIA Corporation" GPUModel="NVIDIA H100 80GB HBM3" CUDAGlobalMemorySize=83295872 CUDAL2CacheSize=51200 CUDAMultiProcessors=132 CUDACoresPerMP=128 CUDASharedMemorySizePerMP=48) "cuda0"
                    GPU(NVML) L#9 (Backend=NVML GPUVendor="NVIDIA Corporation" GPUModel="NVIDIA H100 80GB HBM3" NVIDIASerial=1654922006536 NVIDIAUUID=GPU-ba136838-6443-7991-9143-1bf4e48b2994) "nvml0"
            ...
...
```

从 `lstopo` 的输出中，我们可以清晰看到系统内存在两档关键的 PCIe 链路带宽：

- **15.75 GB/s**：对应 **PCIe Gen4 x8** 链路（连接 CPU 与 PCIe 交换机）。
- **63.02 GB/s**：对应 **PCIe Gen5 x16** 链路（连接 PCIe 交换机与 GPU）。

为了更直观地俯瞰整机拓扑，可以执行以下命令生成可视化拓扑图：

```bash
$ lstopo --whole-system lstopo-diagram.png
```

![使用 lstopo 生成的 AWS P5 实例完整硬件拓扑图](/assets/images/lstopo_29c1384e-bcac-80c9-9715-cbfe9e73d86b.jpg)

这张拓扑图清晰呈现了整机硬件的层次结构。现阶段需要重点关注以下几点：

- 整机包含两个 **NUMA（Non-Uniform Memory Access，非统一内存访问）** 节点（每个 CPU 插槽对应独立的一块内存域）。
- 每个 **CPU 插槽**通过 **PCIe Gen4 x8** 链路（15.75 GB/s）连接 4 个 **PCIe 交换机**。
- 每个 **PCIe 交换机**通过 **PCIe Gen5 x16** 链路（63.02 GB/s）连接 1 张 **H100 GPU**。

图中的其余组件（如 NVSwitch、EFA 网卡与 NVMe 固态硬盘）将在后续章节逐一展开。

PCIe 规范每一代演进都会使单通道（Lane）传输速率翻倍，如下表所示。需要注意区分两个单位：**GT/s（Gigatransfers per second，每秒千兆次传输）** 衡量的是物理层原始信号速率；而 **GB/s（Gigabytes per second，每秒千兆字节）** 则扣除了编码开销，代表实际可用的有效数据吞吐带宽：

| PCIe 版本 | 单通道传输速率 | ×1 (GB/s) | ×2 (GB/s) | ×4 (GB/s) | ×8 (GB/s) | ×16 (GB/s) |
| --- | --- | --- | --- | --- | --- | --- |
| 1.0 | 2.5 GT/s | 0.25 | 0.5 | 1 | 2 | 4 |
| 2.0 | 5.0 GT/s | 0.5 | 1 | 2 | 4 | 8 |
| 3.0 | 8.0 GT/s | 0.985 | 1.969 | 3.938 | 7.877 | 15.754 |
| 4.0 | 16.0 GT/s | 1.969 | 3.938 | 7.877 | **15.754** | 31.508 |
| 5.0 | 32.0 GT/s | 3.938 | 7.877 | 15.754 | 31.508 | **63.015** |
| 6.0 | 64.0 GT/s | 7.563 | 15.125 | 30.25 | 60.5 | 121 |
| 7.0 | 128.0 GT/s | 15.125 | 30.25 | 60.5 | 121 | 242 |

*PCIe 理论单向带宽参考（来源：[Wikipedia: PCI Express](https://en.wikipedia.org/wiki/PCI_Express)）。*

{% embed embeds/e74_aws-bandwidth-bottleneck.html 450 AWS P5 实例上的 CPU 到 GPU 通信路径 %}

结合拓扑图与 PCIe 带宽规格表不难看出，CPU 到 GPU 的通信路径需要跨越两跳 PCIe：第一跳从 CPU 到 PCIe 交换机，走 PCIe Gen4 x8（15.754 GB/s）；第二跳从 PCIe 交换机到 GPU，走 PCIe Gen5 x16（63.015 GB/s）。这意味着 **CPU–GPU 通信的真正瓶颈在于第一跳**，上限锁定在 15.754 GB/s。下面我们用 `nvbandwidth` 实测验证这一推断。

`host_to_device_memcpy_ce` 测试项利用 GPU 的拷贝引擎（Copy Engine），测量通过 `cuMemcpyAsync` 从主机（CPU）内存拷贝至设备（GPU）显存的带宽：

```bash
$ ./nvbandwidth -t host_to_device_memcpy_ce -b <message_size> -i 5
```

{% embed embeds/e75_d3-line-chart.html 450 使用 nvbandwidth 实测的 CPU 到 GPU 通信带宽 %}

实测曲线完全印证了我们的判断：小尺寸消息同样受限于启动延迟，而大尺寸消息下的实测带宽稳定在 **~14.2 GB/s**，约占 PCIe Gen4 x8 理论带宽（15.754 GB/s）的 90%。这确凿证明了在 CPU–GPU 通信中，CPU 到 PCIe 交换机的链路正是系统瓶颈。

除了带宽，**延迟（Latency）** 对于 CPU–GPU 通信同样举足轻重，因为它决定了核函数调度的响应速度。我们使用 `host_device_latency_sm` 测试项进行测量：该测试在主机（CPU）内存分配缓冲区，并由 GPU 启动一个指针追踪核函数（Pointer-Chase Kernel）反复访问它，从而模拟真实场景中的 CPU–GPU 往返通信延迟：

```bash
$ ./nvbandwidth -t host_device_latency_sm -i 5
```

{% embed embeds/e76_d3-line-chart.html 450 使用 nvbandwidth 实测的 CPU 到 GPU 往返延迟 %}

测试结果显示，CPU–GPU 往返延迟约为 **1.4 μs**。这恰好解释了为何我们在机器学习负载中经常观察到几微秒量级的核函数启动开销。对于需要频繁启动大量微小核函数的负载，累积的启动延迟会迅速演变为瓶颈；<d-footnote>在使用小模型或小 Batch Size 进行推理时，更容易出现因核函数启动过于密集而导致 GPU 被调度卡住的现象。FlashFormer 通过将整层算子融合为单一核函数来解决这一问题（Nrusimha et al., 2025）。</d-footnote>而在算子耗时较长的负载中，这部分开销则可通过异步执行流水线加以掩盖。

<div markdown="1" class="takeaway">

**🚀 利用 CUDA Graphs 削减核函数启动开销**

**CUDA Graphs** 能够将一整段算子操作序列一次性捕获（Capture）并作为单个执行单元反复回放（Replay），从而省去每个核函数单独下发时产生的微秒级 CPU–GPU 往返延迟。对于包含大量小核函数或频繁 CPU–GPU 同步的工作负载，这项技术尤为有效。更多关于分析与优化启动开销的方法，请参阅 NVIDIA 技术博客文章[《在 NVIDIA Nsight Systems 中理解开销与延迟的可视化》](https://developer.nvidia.com/blog/understanding-the-visualization-of-overhead-and-latency-in-nsight-systems/)。

</div>

<div markdown="1" class="algorithm">

**⚠️ MoE 模型与 CPU–GPU 同步开销**

部分混合专家（Mixture-of-Experts, MoE）模型的早期实现需要在每次迭代中触发 CPU–GPU 同步，以便由 CPU 根据路由结果动态调度对应专家的核函数。这会引入高昂的核函数启动与同步开销，在 CPU–GPU 链路较慢的系统上对吞吐量造成重创。例如，在 [MakoGenerate 对 DeepSeek MoE 核函数的优化案例](https://www.mako.ai/blog/mako-generate-achieves-1-83x-performance-over-torch-compile-on-deepseek-moe-kernels)中，原始参考实现每次前向传播会下发 1,043 个核函数，并触发高达 67 次 CPU–GPU 同步点。通过重构专家路由机制，团队将其压缩至 533 次核函数启动和仅 3 次同步点，成功削减了 **97%** 的同步开销，并将端到端延迟降低了 **44%**。尽管并非所有 MoE 实现都需要 CPU–GPU 同步（现代实现往往将路由全程保留在 GPU 端完成），但只要存在同步，高效的 CPU–GPU 通信链路就至关重要。

</div>

<div markdown="1" class="announce">

**🔗 Grace Hopper 超级芯片：重塑 CPU–GPU 互联范式**

相较于传统的 x86 + Hopper 服务器架构，NVIDIA 的 Grace Hopper 超级芯片从底层彻底重构了 CPU–GPU 通信方式，核心升级包括：

- **1:1 的 GPU-CPU 配比**（传统 x86 + Hopper 通常为 4:1），使单卡可享有的 CPU 内存带宽提升 **3.5 倍**；
- **NVLink-C2C** 取代传统 PCIe Gen5 通道，提供 **900 GB/s**（对比 128 GB/s），将 CPU–GPU 互联带宽提升 **7 倍**；
- **NVLink Switch System** 提供比经由 PCIe Gen4 连接的 InfiniBand NDR400 网卡高 **9 倍**的 GPU 间互联带宽。

详见[《NVIDIA Grace Hopper Superchip Architecture》白皮书](https://download.deltacomputer.com/NVIDIA%20Grace%20Hopper%20Superchip%20Architecture%20Whitepaper.pdf)（第 11 页）。

</div>

**NUMA 亲和性：多路服务器性能的生命线**

在多路 CPU 服务器上——例如我们集群使用的双路 AMD EPYC 7R13 节点（2 个 CPU 插槽，每个插槽 48 核）——**NUMA 亲和性（NUMA Affinity）对 GPU 性能至关重要**。NUMA 亲和性指的是让控制某张 GPU 的进程运行在与该 GPU 挂载在同一 CPU 插槽上的 CPU 核心中。如果你的 GPU 进程被调度到了另一个 NUMA 节点的 CPU 上，所有控制指令与主机内存读写都必须穿越跨插槽总线（AMD Infinity Fabric），从而引入巨大的延迟惩罚与带宽瓶颈。

查看系统的 NUMA 拓扑和节点距离矩阵，能帮你直观理解其中的性能代价：

```bash
$ numactl --hardware
node distances:
node   0   1
  0:  10  32
  1:  32  10
```

访问本地 NUMA 节点内存的相对距离为 10，而跨节点访问远端内存的距离高达 32。这 **3.2 倍**的内存访问延迟差距，在进程绑核错误时会直接拖累 GPU 性能。

有关诊断和修复 NUMA 相关性能问题的详细排查步骤，请参阅本章末尾的[《互联故障排查》](#troubleshooting-interconnect)一节。

### 节点内 GPU 间通信

<div markdown="1" class="announce">

**TL;DR**：同一节点内的多张 GPU 有三种通信路径：经由 CPU 和主机内存（最慢，~3 GB/s，受 PCIe 瓶颈限制）、经由 EFA 网卡的 GPUDirect RDMA（~38 GB/s），以及经由 NVLink 的 GPUDirect P2P（双向实测 ~786 GB/s）。NVLink 比前两者快 9–112 倍，且完全绕过 CPU 与 PCIe。只要硬件可用，NCCL 会自动优先选用 NVLink。此外，**NVLink SHARP（NVLS）** 提供了硬件加速的集合通信能力，可将单节点 All-Reduce 性能提升 1.3 倍至 480 GB/s；但 All-to-All 操作（340 GB/s）无法受益于 NVLS 加速。

</div>

在分布式训练中，GPU 之间必须高频交换梯度、权重与激活值，单次迭代的数据传输量动辄数 GB。如此海量的数据交换需要极其审慎的通信配置：虽然 H100 内部 HBM 的读写速度高达 ~3 TB/s，但只要一不小心配错了环境变量，GPU 间的通信带宽就会瞬间腰斩甚至暴跌百倍。

下面我们逐一检视同一节点内 GPU 间通信的三种机制（以及那些你应该——或者绝对不应该！——设置的环境变量）。

#### 路径一：经由 CPU 与主机内存（SHM）

最原始的方式是通过主机共享内存（Shared Memory, SHM）中转：数据从 GPU 1 出发，经由 PCIe 交换机传给 CPU 并写入主机内存，再由 CPU 读出、再次穿越 PCIe 交换机，最终送达 GPU 2。如果在 NCCL 环境变量中强制设置 `NCCL_P2P_DISABLE=1` 且 `FI_PROVIDER=tcp`（强烈不推荐！），就会落入这种模式。开启 `NCCL_DEBUG=INFO` 日志时，你会看到类似如下的输出：

```text
NCCL INFO Channel 00 : 1[1] -> 0[0] via SHM/direct/direct
```

{% embed embeds/e77_aws-bandwidth-bottleneck.html 450 经由 CPU 和主机内存的节点内 GPU 间通信路径（需低效往返 PCIe 交换机与 CPU） %}

这条绕远的路径不仅涉及多次冗余内存拷贝，还会瞬间打满 PCIe 与 CPU 内存总线，引发严重拥塞。在我们的 P5 拓扑中，每 4 张 H100 共享同一颗 CPU 的内存总线，一旦多张 GPU 并发通信，彼此激烈争抢有限的 CPU 内存带宽，性能便会彻底崩塌。

采用这种 CPU 中转方式时，性能从根本上被 CPU 到 PCIe 交换机的 PCIe Gen4 x8 链路（~16 GB/s）死死卡住。好在我们有办法彻底绕开 CPU 实现 GPU 间直连通信：**GPUDirect RDMA**。

#### 路径二：经由 libfabric EFA（GPUDirect RDMA）

[**GPUDirect RDMA**](https://developer.nvidia.com/gpudirect)（Remote Direct Memory Access，远程直接内存访问，简称 **GDRDMA**）允许外部设备直接读写 NVIDIA GPU 的显存，从而实现 GPU 间直连通信。它彻底免除了数据绕道系统 CPU 及在主机内存中转拷贝的开销，相比传统 CPU 中转方式可带来高达 10 倍的性能提升。GPUDirect RDMA 借助 PCIe 架构，既可用于此处讨论的节点内通信，更可通过支持 RDMA 的高速网卡实现跨节点 GPU 显存直连（详见下一节）。

回顾前文的 P5 拓扑图，可以看到每个 PCIe 交换机下挂有 4 张 **EFA（Elastic Fabric Adapter，弹性结构适配器）** 网卡，也就是说每张 GPU 都直连 4 张 EFA 网卡。EFA 是 AWS 为云端实例定制的高性能网络接口，旨在提供低延迟、高吞吐的跨实例通信。<d-footnote>EFA 底层采用了一种基于以太网的可靠传输协议——[可扩展可靠数据报（SRD, Scalable Reliable Datagram）](https://ieeexplore.ieee.org/document/9167399)，专为拥有海量等价多路径的商用数据中心网络而设计。其关键价值可参阅 [AWS HPC 博客](https://aws.amazon.com/blogs/hpc/in-the-search-for-performance-theres-more-than-one-way-to-build-a-network/)。</d-footnote>在 P5 实例上，EFA 通过 **libfabric**（面向高性能计算应用的通信接口库）暴露类似 RDMA 的能力（包括 GPUDirect RDMA），支撑高效的跨节点 GPU 直接通信。

让我们通过命令行查看系统拓扑中的 EFA 链路详细参数：

```bash
$ lstopo -v
...
## 每个 PCIe 交换机下可见 4 个此类 EFA 设备
PCIBridge L#8 (busid=0000:46:01.0 id=1d0f:0200 class=0604(PCIBridge) link=15.75GB/s buses=0000:[4f-4f] PCIVendor="Amazon.com, Inc.")
PCI L#6 (busid=0000:4f:00.0 id=1d0f:efa1 class=0200(Ethernet) link=15.75GB/s PCISlot=82-1 PCIVendor="Amazon.com, Inc.")
    OpenFabrics L#4 (NodeGUID=cd77:f833:0000:1001 SysImageGUID=0000:0000:0000:0000 Port1State=4 Port1LID=0x0 Port1LMC=1 Port1GID0=fe80:0000:0000:0000:14b0:33ff:fef8:77cd) "rdmap79s0"
...

$ fi_info --verbose
        fi_link_attr:
            address: EFA-fe80::14b0:33ff:fef8:77cd
            mtu: 8760            # 最大数据包长度为 8760 字节
            speed: 100000000000  # 每条 EFA 链路提供 100 Gbps 带宽
            state: FI_LINK_UP
            network_type: Ethernet
```

每条 EFA 链路提供 100 Gbps（12.5 GB/s）带宽。按照每张 GPU 配备 4 张 EFA 网卡、单节点配备 8 张 GPU 计算，整台节点的聚合网络带宽高达 $100 \times 4 \times 8 = 3,200\text{ Gbps}$（即 400 GB/s）。<d-footnote>如果想深入学习如何借助 libfabric 与 EFA 榨干这 3,200 Gbps 网络带宽，强烈推荐 Lequn Chen 的精彩系列博文：[《Harnessing 3200 Gbps Network: A Journey with RDMA, EFA, and libfabric》](https://le.qun.ch/en/blog/2024/12/25/libfabric-efa-0-intro/)。</d-footnote>

若要测试节点内强制走 EFA 的 GPUDirect RDMA 路径，可以设置环境变量 `FI_PROVIDER=efa` 与 `NCCL_P2P_DISABLE=1`。启用 `NCCL_DEBUG=INFO` 后，可观察到如下验证日志：

```text
NCCL INFO Channel 01/1 : 1[1] -> 0[0] [receive] via NET/Libfabric/0/GDRDMA/Shared
```

{% embed embeds/e78_aws-bandwidth-bottleneck.html 450 经由 libfabric EFA 的节点内 GPU 间通信路径（节点内效率低于 NVLink） %}

尽管经由 EFA 的 GPUDirect RDMA 较 CPU 中转有了质的飞跃（单卡 4 张 EFA 网卡理论可达约 50 GB/s），但节点内通信还能不能更快？这就要请出真正的主角——**NVLink**。

#### 路径三：经由 NVLink 专用高速互联

**NVLink** 是 NVIDIA 专有的高速点对点 GPU 互联技术，用于在单台服务器内部实现极致带宽的多卡通信。下表对比了历代 NVLink 的单卡理论双向总带宽。H100 采用 NVLink 4.0，每张 GPU 配备 18 条链路，每条链路提供 50 GB/s 双向带宽，单卡总计高达 **900 GB/s** 双向带宽：

| 代际 | NVLink 2.0 (Volta) | NVLink 3.0 (Ampere) | NVLink 4.0 (Hopper) | NVLink 5.0 (Blackwell) |
| --- | --- | --- | --- | --- |
| **单卡双向带宽** | 300 GB/s | 600 GB/s | 900 GB/s | 1,800 GB/s |

在 DGX H100 架构中，4 颗第三代 **NVSwitch** 芯片通过分层全互联拓扑将 8 张 GPU 连接在一起——每张 GPU 分别以 `5 + 4 + 4 + 5` 条链路接入这 4 颗 NVSwitch。这种设计确保了任意两张 GPU 之间都存在多条直达通道，且跳数恒定仅为 1 跳（单个 NVSwitch），整机汇聚出高达 **3.6 TB/s** 的总双向 NVLink 交换网络带宽。

默认情况下，只要检测到 NVLink 可用，NCCL 就会自动将其设为节点内 GPU 通信的最高优先级，因为它提供同机 GPU 间最低延迟与最高带宽的通路。为了确保 NVLink 正常工作，切勿通过 NCCL 环境变量意外禁用 P2P/NVLink 支持——千万别因为随手复制了错误的环境变量而自废武功！

NVLink 允许 GPU 之间直接访问彼此显存，全程完全不经过 CPU 或主机内存。当系统不存在 NVLink 时，NCCL 会依次回退至基于 PCIe 的 GPUDirect P2P，或者在跨 CPU 插槽 PCIe 性能不佳时回退至共享内存（SHM）传输。

将环境变量设为 `NCCL_DEBUG=INFO` 并看到如下日志，即可确认 NVLink 正在生效：

```text
NCCL INFO Channel 00/1 : 0[0] -> 1[1] via P2P/CUMEM
```

<d-footnote>`CUMEM` 表示点对点通信使用了 CUDA 内存句柄（cuMem API）。详见 [NCCL 官方排障文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html#cumem-host-allocations)。</d-footnote>

下图展示了启用 NVLink 后数据的直达路径：

{% embed embeds/e79_aws-bandwidth-bottleneck.html 450 经由 NVLink 的节点内 GPU 间直接通信路径 %}

#### 实测对比：单节点点对点与集合通信性能

对比 NVLink 4.0 的 900 GB/s 理论带宽与 EFA 的 ~50 GB/s，我们预期节点内 NVLink 能带来约 18 倍的性能优势。为了在真实集群上验证这一差距，我们运行了 [NCCL SendRecv 性能基准测试](https://github.com/NVIDIA/nccl-tests/blob/master/src/sendrecv.cu)，横评三种通信路径的实测带宽：

```bash
$ FI_PROVIDER=XXX NCCL_P2P_DISABLE=X sendrecv_perf -b 8 -e 8G -f 2 -g 1 -c 1 -n 100
```

{% embed embeds/e80_d3-line-chart.html 450 使用 NCCL SendRecv 实测的节点内 GPU 间通信带宽对比 %}

数据毫无悬念地证明了 NVLink 的压倒性优势：NVLink 单向实测达到 **364.93 GB/s**，是 EFA（38.16 GB/s）的 **9 倍**（双向则达 18 倍），更是 CPU 中转基线（3.24 GB/s）的 **112.6 倍**！这充分解释了为何 NCCL 在节点内始终首选 NVLink。为了进一步压测所有 GPU 对之间的双向满载带宽，我们再次使用 `nvbandwidth` 执行全互联双向并发拷贝测试：

```bash
$ ./nvbandwidth -t device_to_device_bidirectional_memcpy_write_ce -b <message_size> -i 5
memcpy CE GPU(row) <-> GPU(column) Total bandwidth (GB/s)
           0         1         2         3         4         5         6         7
 0       N/A    785.81    785.92    785.90    785.92    785.78    785.92    785.90
 1    785.83       N/A    785.87    785.83    785.98    785.90    786.05    785.94
 2    785.87    785.89       N/A    785.83    785.96    785.83    785.96    786.03
 3    785.89    785.85    785.90       N/A    785.96    785.89    785.90    785.96
 4    785.87    785.96    785.92    786.01       N/A    785.98    786.14    786.08
 5    785.81    785.92    785.85    785.89    785.89       N/A    786.10    786.03
 6    785.94    785.92    785.99    785.99    786.10    786.05       N/A    786.07
 7    785.94    786.07    785.99    786.01    786.05    786.05    786.14       N/A

SUM device_to_device_bidirectional_memcpy_write_ce_total 44013.06
```

任意两卡间的实测双向带宽均高达 **786 GB/s**，达到了 NVLink 4.0 理论规格（900 GB/s）的 **85%**（实际有效负载约 87.3%）。借助 NVLink，GPU 间通信已彻底摆脱 CPU 瓶颈！

那么，这种点对点高带宽如何转化为实际分布式训练中的**集合通信（Collective Communication）**性能？让我们用 [NCCL Tests 中的 `all_reduce_perf`](https://github.com/NVIDIA/nccl-tests/blob/master/src/all_reduce.cu) 测量单节点 All-Reduce 表现：<d-footnote>如需快速复习集合通信算法原理，可参阅 [Ultra-Scale Playbook 附录](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=ring_allreduce)；如需完整的基准测试脚本与最佳配置集合，推荐参考 [awsome-distributed-training 仓库](https://github.com/aws-samples/awsome-distributed-training/tree/main/micro-benchmarks/nccl-tests)。</d-footnote>

```bash
$ ./all_reduce_perf -b 8 -e 16G -f 2 -g 1 -c 1 -n 100
```

{% embed embeds/e81_nccl-all-reduce-singlenode-bandwidth-plot.html 450 单节点 NCCL All-Reduce 集合通信总线带宽实测 %}

等等……实测总线带宽竟然高达 **480 GB/s**，超过了 NVLink 4.0 的理论单向带宽（450 GB/s）！这是什么黑魔法，怎么可能突破物理单向带宽上限？

翻阅底层文档后，真相浮出水面：**NVLink SHARP（NVLS）**——NVIDIA 在 NVSwitch 芯片内部实现的硬件网内规约（In-Network Reduction）集合通信加速技术。它让单节点 H100 的 All-Reduce 性能获得了约 **1.3 倍**的硬件加速！

![NVLink SHARP（NVLS）在 NVSwitch 上实现硬件加速集合通信的示意图](/assets/images/image_2891384e-bcac-80e2-9cc5-c2c46c7ab39b.png)

有关 NVSwitch 如何实现硬件加速集合通信的底层微架构细节，请参阅 [HotChips 2022 NVSwitch 架构报告](https://hc34.hotchips.org/assets/program/conference/day2/Network%20and%20Switches/NVSwitch%20HotChips%202022%20r5.pdf)。

既然 NVLS 对 All-Reduce 如此神效，那其他集合通信算子也能沾光吗？让我们测试一下 [All-to-All 性能](https://github.com/NVIDIA/nccl-tests/blob/master/src/alltoall.cu)：

```bash
$ ./all_to_all_perf -b 8 -e 16G -f 2 -g 1 -c 1 -n 100
```

{% embed embeds/e82_nccl-alltoall-singlenode-bandwidth-plot.html 450 单节点 NCCL All-to-All 集合通信总线带宽实测 %}

单节点 All-to-All 实测达到了 **340 GB/s**，与[公开的 H100 NVLink 4.0 基准报告](https://juser.fz-juelich.de/record/1019178/files/02-NCCL_NVSHMEM.pdf)结果高度一致。与 All-Reduce 不同，All-to-All 无法利用 NVLS 的硬件网内规约加速，因此其总线带宽为 340 GB/s（而非 All-Reduce 的 480 GB/s）。All-to-All 要求任意 GPU 对之间执行独立的点对点数据交换，纯粹依赖 NVLink 的基础链路带宽，而不能通过 NVSwitch 芯片内部聚合规约数据。<d-footnote>如果你需要构建自定义 NVLink 通信模式，建议密切关注 PyTorch 的 [SymmetricMemory API](https://dev-discuss.pytorch.org/t/pytorch-symmetricmemory-harnessing-nvlink-programmability-with-ease/2798)，它提供了对 NVLink 与 NVLS 操作的细粒度可编程控制。</d-footnote>

<div markdown="1" class="takeaway">

**⚡ 前沿核函数优化：计算与 NVLink 通信的 Warp 级细粒度重叠**

部分高度优化的核函数通过将专用 Warp 分配给通信任务，实现了 NVLink 传输与 SM 计算的深度解耦。例如，ThunderKittens 采用了一种 Warp 级特化设计（Warp Specialization）：指定部分 Warp 专门负责发起 NVLink 数据传输并等待完成，同时其余 Warp 继续在 Tensor Core 上全力执行矩阵运算。这种 SM 计算与 NVLink 通信的细粒度重叠（Fine-Grained Overlap）几乎可以完全隐藏多卡通信延迟。详细实现可参考 [ThunderKittens 多卡核函数技术博客](https://hazyresearch.stanford.edu/blog/2025-09-22-pgl#fine-grained-overlap-of-sm-compute-and-nvlink-communication-with-thunderkittens)。

</div>

尽管 NVLink 在单台服务器内部提供了惊人的互联带宽，但训练前沿大模型必然要跨越单机边界、扩展至多节点集群。这也引入了新的核心瓶颈：带宽远低于 NVLink 的**跨节点高速网络**。

### 跨节点 GPU 间通信

<div markdown="1" class="announce">

**TL;DR**：多节点 GPU 通信依赖 InfiniBand（400 Gbps）或 RoCE（100 Gbps）等高速网络。**All-Reduce** 具备极佳的多机扩展性（多节点间稳定维持 320–350 GB/s），这是十万卡级超大集群得以成立的基石。相比之下，**All-to-All** 受通信复杂度制约衰减更为剧烈：延迟从节点内的 ~13 μs（注：All-to-All 7.6 μs / All-Reduce 12.9 μs）飙升至跨节点的 55 μs 以上，甚至在 16 节点时达到 621 μs。对于需要高频执行 All-to-All 的 MoE 负载，**NVSHMEM** 通过 GPU 自主发起的异步单边通信，能够提供远优于传统 CPU 代理传输的性能。

</div>

当模型规模和训练吞吐需求超出单台服务器的承载极限时，就必须通过高速网络将计算分布到多台节点上协同执行。在展开实测数据前，我们先梳理多机 GPU 集群中最常见的三大网络互联技术：

- **以太网（Ethernet）**：已从早期的 1 Gbps 演进至 100–400+ Gbps，在超算与通用数据中心集群中被广泛采用。
- **RoCE（RDMA over Converged Ethernet，基于融合以太网的 RDMA）**：将 RDMA 能力引入以太网，采用显式拥塞通知（ECN, Explicit Congestion Notification）而非传统 TCP 拥塞控制机制来保障无损/低损传输。
- **InfiniBand**：NVIDIA（原 Mellanox）主导的行业标准高性能交换网络架构，提供高达 400 Gbps 单口带宽与亚微秒级延迟，原生支持 RDMA，可通过 GPUDirect RDMA 彻底绕过主机 CPU 实现跨节点 GPU 显存直访。

根据 [Li et al. (2022)](https://www.sciencedirect.com/science/article/pii/S2772485922000618) 的综述，三类网络技术的核心规格对比如下：

| 技术指标 | 以太网 (25–100 Gbps) | 以太网 (200–400 Gbps) | RoCE | InfiniBand |
| --- | --- | --- | --- | --- |
| **主要厂商** | 多家厂商 | 多家厂商 | 多家厂商 | NVIDIA/Mellanox |
| **单向带宽 (Gbps)** | 25–100 | 200–400 | 100 | 400 |
| **端到端延迟 (μs)** | 10–30 | N/A | ~1 | <1 |
| **是否支持 RDMA** | 否 | 否 | 是 | 是 |

在 AWS P5 实例上，[弹性结构适配器（EFA, Elastic Fabric Adapter）](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/efa.html)承担了高速网卡（NIC）的角色。正如前文拓扑所示，每张 H100 GPU 通过 PCIe Gen5 x16 交换机挂载了 4 张 100 Gbps 的 EFA 网卡。

{% embed embeds/e83_aws-bandwidth-bottleneck.html 450 经由 libfabric EFA 的跨节点 GPU 间通信路径 %}

如图所示，当 GPU 与 EFA 网卡挂载在同一个 PCIe 交换机下时，**GPUDirect RDMA** 让它们之间的通信完全局限在该交换机内部完成。这种设计既能充分压榨 PCIe Gen5 x16 带宽，又彻底避免了跨越其他 PCIe 交换机或占用 CPU 内存总线。

理论上，单节点 8 个 PCIe 交换机 × 每个交换机 4 张 EFA 网卡 × 每张网卡 100 Gbps，可提供高达 **3,200 Gbps（400 GB/s）** 的节点聚合网络带宽，这也正是 [AWS P5 官方规格表](https://aws.amazon.com/ec2/instance-types/p5/)中标注的指标。但它在真实多机集群上能否兑现？让我们把之前的 NCCL 基准测试扩展到多节点一探究竟！

#### 多节点带宽扩展性分析

{% embed embeds/e84_nccl-bandwidth-comparison.html 450 AWS P5 实例跨不同节点数的集合通信带宽扩展性对比 %}

实测曲线揭示了三种通信原语截然不同的扩展规律：

1. **点对点 Send/Recv**：在 2–4 节点规模下达到 42–43 GB/s，但扩展至 5 节点及以上时突然腰斩至约 21 GB/s。这一性能骤降的根源在于 **NCCL 的默认启发式策略**：当规模超过 4 个节点时，NCCL 会自动将每个对等节点的点对点网络通道数（`nChannelsPerNetPeer`）从 2 缩减为 1，直接使单对节点可利用的带宽减半（而理论上限仍为 4 张 EFA 网卡 × 12.5 GB/s = 50 GB/s）。我们在 5+ 节点测试中通过显式设置 `NCCL_NCHANNELS_PER_NET_PEER=2` 成功恢复了满血吞吐——但务必谨慎使用该参数，因为它可能会反过来拖累 All-to-All 等其他通信算子的性能（详见 [NCCL GitHub Issue #1272](https://github.com/NVIDIA/nccl/issues/1272)）。
2. **All-Reduce**：单节点内表现惊艳，总线带宽高达 480 GB/s；扩展至 2 节点时依然几乎持平在 479 GB/s；在 3–16 节点范围内则稳定维持在 **320–350 GB/s**。这一规律传递出极为重要的工程信号：虽然跨越节点边界时因从 NVLink 过渡到跨机网络会出现一次台阶式下降，但**此后随着节点数继续增加，单卡有效总线带宽几乎保持恒定！**

<div markdown="1" class="takeaway">

**💡 跨节点 All-Reduce 的优异扩展性**

2 节点之后近乎恒定的带宽表现，对超大规模分布式训练而言无疑是一剂强心针。3–16 节点间稳定维持 320–350 GB/s 表明，重度依赖 All-Reduce 的并行策略（例如数据并行 DP / ZeRO）可以平滑扩展至成百上千乃至数万张 GPU，而不会出现严重的单卡带宽崩塌。这种对数级扩展特性源自精心设计的**多层 8-Rail 优化胖树（8-Rail Optimized Fat-Tree）网络拓扑**——节点内的 8 张 GPU 各自接入独立的交换机轨道（Rail），从而最大化全网对分带宽（Bisection Bandwidth）。如今前沿大模型的训练集群已常态化运行在 100,000+ GPU 规模，正是这种稳定的扩展特性让如此庞大的算力系统成为现实。

面对层级带宽差异悬殊的异构网络（节点内 NVLink 900 GB/s vs. 跨节点网络 50 GB/s/卡），应当将高通信强度的并行维度（如张量并行 TP）严格收敛在节点内，将低频或易掩盖的维度（如数据并行 DP、流水线并行 PP）映射至跨节点链路。更多异构拓扑并行排布指南，请参阅 [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)。

</div>

3. **All-to-All**：面临严峻得多的扩展挑战。单节点带宽为 344 GB/s，扩展到 2 节点后骤降至 81 GB/s，而在更大规模集群下进一步回落至 **45–58 GB/s**。如此陡峭的性能衰减，反映了 All-to-All 通信模式对底层网络的严苛压力：每张 GPU 都必须与跨节点的所有其他 GPU 直接交换独立分片，在网络交换矩阵中制造出远高于 All-Reduce 的多对多并发拥塞。

#### 多节点延迟扩展性分析

{% embed embeds/e85_nccl-latency-comparison.html 450 AWS P5 实例跨不同节点数的集合通信延迟扩展性对比 %}

延迟实测数据直观量化了跨越节点边界的物理代价：

- **Send/Recv**：在所有多节点配置下均稳定维持在 **40–53 μs**，表明点对点延迟主要取决于底层网络的基础往返时间（RTT），而非集群总规模；小幅波动则反映了网络拓扑跳数与动态路由路径的影响。
- **All-Reduce**：单节点内延迟极低，仅为 **12.9 μs**；跨入 2 节点后跳升至 **55.5 μs**，随后几乎随集群规模近似线性攀升，在 16 节点时达到 **235 μs**。这一增长同时反映了跨机物理链路距离增加与规约树深度增长带来的同步开销。
- **All-to-All**：趋势最为陡峭。单节点内仅为 **7.6 μs**，2 节点即飙升至 **60 μs**，到 16 节点时已高达 **621 μs**。这种超线性（Superlinear）的延迟膨胀表明，随着参与节点数增多，网络微突发拥塞与全互联协调开销正在叠加放大。

<div markdown="1" class="takeaway">

**🚀 借助 NVSHMEM 加速细粒度 GPU 通信**

随着 MoE 架构的普及，专家路由所需的频繁 All-to-All 通信对底层通信库提出了极致要求。

[**NVSHMEM**](https://developer.nvidia.com/nvshmem) 作为新一代高性能通信库正迅速崛起，它将多张 GPU 的显存整合为统一的**分区全局地址空间（PGAS, Partitioned Global Address Space）**。与传统依赖 CPU 代理发起传输的 MPI/NCCL 模式不同，NVSHMEM 支持由 **GPU 核函数直接发起异步单边通信（GPU-Initiated Communication）**，彻底消除 CPU–GPU 同步开销。

NVSHMEM 的核心优势在于：借助 **GPUDirect Async** 等技术，GPU 可以在核函数内部直接触发跨节点网络传输而完全绕过 CPU，对于小消息（< 1 KiB）可实现高达 **9.5 倍**的吞吐提升，对通信密集型集合操作（尤其是 MoE Token Dispatch/Combine）收益巨大。

目前 NVSHMEM 已原生支持 Mellanox 网卡（CX-4 及以上）的 InfiniBand/RoCE、Slingshot-11（libfabric CXI）以及 Amazon EFA（libfabric EFA）。对于追求强扩展性（Strong Scaling）与细粒度通信重叠的负载，NVSHMEM 的低开销单边原语可带来显著提速。更多详情请参阅 [NVSHMEM 官方文档](https://developer.nvidia.com/nvshmem) 及 NVIDIA 技术博客[《利用 NVIDIA Magnum IO NVSHMEM 与 GPUDirect Async 提升 HPC 系统网络性能》](https://developer.nvidia.com/blog/improving-network-performance-of-hpc-systems-using-nvidia-magnum-io-nvshmem-and-gpudirect-async/)。

</div>

当你在自己集群上测得的带宽远低于预期时，往往是某些隐藏配置正在拖后腿。掌握系统性的排查清单，是充分释放高速互联性能的关键。

### 互联故障排查 {#troubleshooting-interconnect}

如果你实测的通信带宽未达预期，建议按以下五个维度逐项排查：

#### 1. 核查底层通信库版本

过时的 NCCL、EFA 驱动（`aws-ofi-nccl` / `libfabric`）或 CUDA 版本可能缺失关键性能优化或包含已知 Bug。务必确认所有通信库均处于较新且彼此兼容的版本。例如 AWS 会定期在 Deep Learning AMI 中更新针对其硬件深度调优的通信库栈。强烈建议在每次重要实验日志中自动记录完整的驱动与通信库版本号。

#### 2. 检查 CPU 亲和性与 NUMA 绑定

错误的 CPU 亲和性配置会诱发大量跨 NUMA 节点内存流量，严重拖累 NCCL 性能。每张 GPU 的工作进程必须绑定到与其位于同一 NUMA 节点的 CPU 核心上，以最小化控制面与访存延迟。[NCCL GitHub Issue #1017](https://github.com/NVIDIA/nccl/issues/1017#issuecomment-1751385723) 记录了实战案例：在特定容器调度场景下，设置 `NCCL_IGNORE_CPU_AFFINITY=1` 并配合 `--cpu-bind none` 显著降低了容器内通信延迟。更多 PCI 设备、驱动端口与 NUMA 映射关系，可参阅 [NVIDIA 企业支持文档](https://enterprise-support.nvidia.com/s/article/understanding-numa-node-for-performance-benchmarks#Mapping-between-PCI-device-driver-port-and-NUMA)。

#### 3. 审视物理网络拓扑与实例摆放（Placement）

掌握物理网络拓扑是诊断跨机瓶颈的关键。云厂商的置放群组（Placement Group）虽能提供帮助，但并**不保证**所有实例之间都处于最小网络跳数。在现代数据中心的多层胖树（Fat-Tree）网络中，落在不同顶层汇聚交换机（Spine）下的实例必然经历更多路由跳数，导致延迟升高甚至带宽波动。

对于 AWS EC2 用户，[Instance Topology API](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/how-ec2-instance-topology-works.html) 提供了底层网络节点分布的可视化能力。在最底层（Leaf / ToR，直接连接实例的交换机层）共享同一网络节点的实例物理距离最近，通信延迟最低。

下图展示了我们集群中 16 台 `p5.48xlarge` 实例在三层网络拓扑（Level 1 → Level 2 → 12 个 Level 3 节点 → 16 台实例）中的真实物理分布：

```text
Level 1: nn-4aed5... (顶层核心交换节点)
└── Level 2: nn-48b0a... (汇聚交换节点)
    ├── Level 3: nn-d2ad4... (叶子交换机 1 · 同框 2 台)
    │   ├── ID: 02e1b4f9 | ip-26-0-171-102 | p5.48xlarge
    │   └── ID: 05388ebf | ip-26-0-171-230 | p5.48xlarge
    ├── Level 3: nn-2d36a... (叶子交换机 2 · 1 台)
    │   └── ID: 03bfac00 | ip-26-0-168-30  | p5.48xlarge
    ├── Level 3: nn-65fc9... (叶子交换机 3 · 1 台)
    │   └── ID: d92bab46 | ip-26-0-168-95  | p5.48xlarge
    ├── Level 3: nn-fbb73... (叶子交换机 4 · 1 台)
    │   └── ID: 97a542e4 | ip-26-0-163-158 | p5.48xlarge
    ├── Level 3: nn-65290... (叶子交换机 5 · 同框 3 台)
    │   ├── ID: e2c87e43 | ip-26-0-167-9   | p5.48xlarge
    │   ├── ID: afa887ea | ip-26-0-168-120 | p5.48xlarge
    │   └── ID: 66c12e70 | ip-26-0-167-177 | p5.48xlarge
    ├── Level 3: nn-27373... (叶子交换机 6 · 1 台)
    │   └── ID: 9412bdf3 | ip-26-0-168-52  | p5.48xlarge
    ├── Level 3: nn-5adeb... (叶子交换机 7 · 1 台)
    │   └── ID: 87bd4dc8 | ip-26-0-167-111 | p5.48xlarge
    ├── Level 3: nn-dbe4f... (叶子交换机 8 · 1 台)
    │   └── ID: b001549b | ip-26-0-166-244 | p5.48xlarge
    ├── Level 3: nn-fde84... (叶子交换机 9 · 同框 2 台)
    │   ├── ID: 10ed8172 | ip-26-0-107-245 | p5.48xlarge
    │   └── ID: 7c1d0a09 | ip-26-0-168-238 | p5.48xlarge
    ├── Level 3: nn-3c5c0... (叶子交换机 10 · 1 台)
    │   └── ID: 925ce932 | ip-26-0-167-217 | p5.48xlarge
    ├── Level 3: nn-94247... (叶子交换机 11 · 1 台)
    │   └── ID: c9bc34db | ip-26-0-171-168 | p5.48xlarge
    └── Level 3: nn-8f3c1... (叶子交换机 12 · 1 台)
        └── ID: 328d5d04 | ip-26-0-167-127 | p5.48xlarge
```

最小化通信节点之间的网络跳数，能直接转化为更优的互联性能。对于中小规模消融实验，确保所申请的几台实例落在同一台 Level 3 叶子交换机（如上图中挂载了 3 台实例的 `nn-65290...`）之下，往往能在延迟与带宽利用率上带来肉眼可见的收益。

#### 4. 校验关键环境变量

缺失或错误配置的网络适配器环境变量会严重制约带宽发挥。NCCL 等通信库高度依赖特定标志位来开启自适应路由（Adaptive Routing）、GPU 直接发起传输以及合理的缓冲区尺寸。

以 AWS EFA 为例，务必根据所用实例型号配置官方推荐的 NCCL 与 EFA 环境变量组合。[AWS EFA 速查表（EFA Cheatsheet）](https://github.com/aws-samples/awsome-distributed-training/blob/main/1.architectures/efa-cheatsheet.md)提供了覆盖各类集群场景的详尽调优配置指南。

#### 5. 容器环境专属注意事项

在 Docker 或 Enroot 等容器环境中运行分布式训练时，有几项配置直接决定 NCCL 能否跑出满血性能：

- **共享内存与锁页内存（Shared & Pinned Memory）**：Docker 容器默认对 `/dev/shm` 与锁页内存施加极低上限，极易引发 NCCL 初始化失败或退化。启动容器时务必附加 `--shm-size=1g --ulimit memlock=-1`（大规模训练常设更大 `--shm-size`）。
- **NUMA 支持**：Docker 默认禁用 NUMA 系统调用权限，会导致 `cuMem` 主机内存分配策略失效。启动容器时需附加 `--cap-add SYS_NICE` 以启用完整 NUMA 支持。
- **PCI 物理拓扑发现**：确保正确挂载宿主机的 `/sys` 目录，让 NCCL 能够准确探测 GPU 与 EFA/IB 网卡之间的真实 PCIe 拓扑亲和关系。若容器内的 `/sys` 暴露的是虚拟化后的残缺 PCI 拓扑，NCCL 会做出错误的网卡绑定决策，导致跨机带宽大幅缩水。

---

至此，你已经掌握了定位与排查 CPU–GPU 以及 GPU–GPU 通信瓶颈的全套方法。在[下一章《基础设施（下）：并行存储、弹性容错与吞吐压榨》](../infra-resilience-throughput/)中，我们将把目光投向一个往往更易被忽视的角落——**GPU 与存储层的通信**，以及如何在百卡集群上构建高可用、高吞吐的训练流水线！
