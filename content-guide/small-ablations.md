本章将拆解大语言模型预训练最容易被忽视、却决定全局成败的“起手式”——**如何用最小算力成本构建高信噪比（SNR）的消融实验体系**。在精学版中，我们不仅完整覆盖基线选型、框架评估、1B/3B 消融配置、评测信噪比与工程纪律，还会把原文隐含的**参数量拆解公式、$6ND$ 算力与 MFU 核算、二项分布抽样方差以及全周期 GPU-Hour 预算模型**全部显式推导出来。

<div markdown="1" class="takeaway">

**本节核心工程心智模型**

LLM 预训练是一门高成本的实验科学而非纯理论推演。优秀的消融体系必须在两个相互制约的目标之间找到帕累托最优点：
1. **迭代速度（Speed）**：单轮实验控制在 $1 \sim 2$ 天内（单节点 8×H100 跑 1B×45B tokens 仅需约 $37.2\text{ h}$），最大化单位时间内的假设吞吐量；
2. **统计分辨力（Reliability / SNR）**：评测信号必须满足单调性、低方差、高于随机基线与排序一致性，且改动须严格遵循 **Derisking（去风险化）** 与**单变量控制**原则。

</div>

## 一、经验主义与基线选择：为什么不从零设计架构？

### 1.1 直觉失效案例：为什么 arXiv “高质量语料”在小模型上反而掉点？

纯靠纸面推理设计 LLM 配方极易翻车。一个经典反直觉现象来自 DeepSeekMath / GRPO 的实证发现：将海量高质量 STEM 论文集（arXiv）大比例混入小模型预训练语料，不仅不能提升通用能力，反而会**拉低模型综合表现**。

从数据分布与表征容量视角看，小参数模型（如 1B–3B）的权重容量高度受限，arXiv 语料虽然知识密度极高，但其句法、符号与行文风格高度收窄在狭义学术范式内，过度占比会挤占通用自然语言分布的拟合预算，导致模型在开放域常识与通用理解任务上发生分布偏移。

因此，团队必须像统计力学尚未建立前的热力学家一样——**依靠严谨可控的受控实验建立经验定律，而非凭直觉拍板**。

### 1.2 基线模型选型矩阵（2025–2026 主流谱系）

所有工业级大模型都站在前人验证过的底座上迭代（Qwen1 ← Llama，Llama 3 ← Llama 2，Kimi K2 ← DeepSeek-V3）。继承成熟基线意味着直接复用社区经过数千次实验排雷后的初始化尺度、归一化位置、超参范围与底层算子实现。

挑选基线必须同时检验四项硬约束：**部署场景匹配度**、**数万亿 Token 级实战验证**、**公开可复现超参文档**、**训练/推理双端框架原生支持**。

| 架构类型 | 代表开源基线家族 | 典型参数规模 | 核心系统权衡（端侧 vs 云端） |
| --- | --- | --- | --- |
| **稠密（Dense）** | [Llama 3.1](https://huggingface.co/collections/meta-llama/llama-31-669fc079a0c406a149a5738f) / [Llama 3.2](https://huggingface.co/collections/meta-llama/llama-32-66f448ffc8c32f949b04c8cf) / [Qwen3](https://huggingface.co/collections/Qwen/qwen3-67dd247413f0e2e4f653967f) / [Gemma 3](https://huggingface.co/collections/google/gemma-3-release-67c6c6f89c4f76621268bb6d) / [SmolLM2](https://huggingface.co/collections/HuggingFaceTB/smollm2-6723884218bcda64b34d7db9) & [SmolLM3](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) | 135M – 70B（SmolLM3 选 3B） | 内存占用与计算量线性绑定；**极适合端侧内存受限场景**，训练/推理通信极简 |
| **混合专家（MoE）** | [Qwen3 MoE](https://huggingface.co/collections/Qwen/qwen3-67dd247413f0e2e4f653967f) / [gpt-oss](https://huggingface.co/collections/openai/gpt-oss-68911959590a1634ba11c7a4) / [Kimi Moonlight](https://huggingface.co/moonshotai/Moonlight-16B-A3B-Instruct) / [Kimi K2](https://huggingface.co/collections/moonshotai/kimi-k2-6871243b990f2af5ba60617d) / [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3) | 16B-A3B – 1T-A32B | 总参数决定知识容量、激活参数决定单 Token FLOPs；高吞吐云端性价比极高，但需应对 Expert Parallelism 的 All-to-All 通信与负载不均 |
| **混合架构（Hybrid）** | [Zamba2](https://huggingface.co/Zyphra/models?search=zamba2) / [Falcon-H1](https://huggingface.co/collections/tiiuae/falcon-h1-6819f2795bc406da60fab8df) | 0.5B – 34B | 将线性复杂度状态空间模型（SSM/Mamba）与 Attention 交替堆叠，大幅压缩长上下文 KV Cache 显存 |
| **MoE + Hybrid** | [Qwen3-Next](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) / [MiniMax-01](https://huggingface.co/MiniMaxAI/MiniMax-Text-01) / [MiMo-V2-Flash](https://huggingface.co/XiaomiMiMo/MiMo-V2-Flash) | 80B-A3B – 456B-A46B | 同时叠加稀疏激活与亚二次复杂度长序列优势，但框架复杂度与训练稳定性门槛最高 |

### 1.3 去风险化（Derisking）的增量演进策略

选定基线后，面对注意力机制、位置编码、激活函数、归一化方案、优化器与超参等数十个可调维度，直接做全组合网格搜索（Grid Search）在算力上完全不可行。工程上采用**增量基线演进（Greedy Sequential Integration）**：

1. **双问题准入过滤**：测试任何改动前先拷问自己——*① 这是否直接服务于我的目标部署/能力场景？② 这是否明确优化训练吞吐、显存或稳定性？* 两者皆否直接剔除。
2. **单变量消融与去风险化判定**：改动必须被实验证明“要么提升目标评测指标，要么在可接受性能损失边界内换取显著系统收益（推理加速/降显存/提稳定）”，方可视为 **Derisked**。
3. **滚动合入 + 可选留一法（Leave-One-Out）**：将验证有效的改动合入生成新基线 $B_{k+1}$，在其上继续测下一项；若预算充裕，在冻结最终架构前对已合入改动执行 Leave-One-Out 复核，排查组件间的非线性负交互（类似 ScaleRL 的实践方法论）。

## 二、训练框架的系统级评估与选型陷阱

选定训练框架时，有一条必须刻在墙上的红线：

<div markdown="1" class="algorithm">

**架构与系统红线：严禁在消融阶段与主训练阶段之间更换训练框架**

即使两个框架实现了“数学定义完全相同”的 Transformer，底层融合算子（Fused Kernel，如 FlashAttention / Fused RMSNorm / Fused CrossEntropy）的浮点累加顺序、分布式规约精度（BF16 vs FP32 All-Reduce）、权重初始化 RNG 流以及数据打包（Packing）边界实现仍存在微小差异。这些差异在大规模长程训练中极易演化为不可预期的 Loss 偏移或梯度尖峰，令前期所有消融结论失效。

</div>

### 四大主流分布式预训练框架系统对比

| 维度 | Megatron-LM | DeepSpeed | TorchTitan | Nanotron |
| --- | --- | --- | --- | --- |
| **代码规模（核心 / 总计）** | 93k / 269k LoC | 94k / 194k LoC | 7k / 9k LoC | 15k / 66k LoC |
| **核心并行抽象** | 3D 并行（TP/PP/DP）+ CP + EP 先驱 | ZeRO-1/2/3 + 3D 并行先驱 | 原生 PyTorch `DTensor` / FSDP2 / TP / PP | 精简 3D 并行（TP/PP/DP + ZeRO-1） |
| **旗舰验证案例** | Kimi K2、Nemotron | BLOOM、GLM | PyTorch 官方持续验证 | StarCoder、SmolLM 系列 |
| **性能与生态成熟度** | ✅ 极高，生产特性完备 | ✅ 极高，显存优化全面 | ⚡ 稠密模型优，MoE 演进中 | ✅ 针对 HF 生态深度优化（Ultra-Scale Playbook），MoE 建设中 |
| **二次开发与排障成本** | ⚠️ 代码耦合深，上手陡峭 | ⚠️ 抽象层厚，定制调试难 | ⚡ 极简模块化，适合快速魔改（如 Thinking Machines Lab Fork） | ⚡ 结构清晰，但需具备分布式并行功底 |

**工程选型实操建议**：
- **若追求极致迭代速度且具备 PyTorch 分布式功底**：优先考虑 **TorchTitan（或 Fork 二次开发）** / **Nanotron**；
- **若训练超大规模 MoE（百亿至万亿参数）且不想从头补齐 EP/CP 稳定性**：优先选 **Megatron-LM**；
- **多候选决策方法**：锁定相同的模型架构、Micro-Batch Size、Global Batch Size、Sequence Length 与 BF16 精度，直接在你的目标集群（NVLink + IB/EFA）上跑短程基准测试，横向对比单卡吞吐（`tokens/s/GPU`）与 MFU。

## 三、消融实验数学底座：参数拆解、$6ND$ 与 GPU-Hour 预算

### 3.1 两种缩放代理策略与非对称外推律

如何用小算力预测大训练？工业界采用两种正交缩减路径：
- **同尺寸减 Token（Same-Scale, Fewer Tokens）**：保持目标架构不变、大幅压缩训练步数。SmolLM3 在 3B 架构上用 **100B tokens** 跑消融，代理最终 **11T tokens** 主训练（算力缩放比 $110\times$）；基础架构探索则用 **1B × 45B tokens**。
- **代理小模型（Smaller Proxy Model）**：当目标模型高达数千亿/万亿参数时，必须同时缩减参数量。例如 Kimi K2（1T 总参 / 32B 激活）使用 **3B 总参 / 0.5B 激活**的微型 MoE 跑早期消融。

<div markdown="1" class="announce">

**小尺度外推的非对称决策律**

- **负向淘汰高置信**：如果在小尺度消融中某项改动明显拉低性能或破坏稳定性，可以**高置信度直接淘汰**，无需在大尺度浪费算力；
- **正向收益须谨慎外推**：若某项改动在小尺度表现优异，**必须确保训练 Token 数越过早期混沌区**（通常高于 Chinchilla 最优点 $20N$），才能以高概率外推至更大规模。

</div>

### 3.2 稠密 Transformer 参数量精确拆解与公平对比原则

改变注意力头数（MHA → GQA/MQA）或词嵌入策略（Tied → Untied）会大幅改变总参数量 $N$。若不控制等参量（Iso-Parameter）或等算力（Iso-FLOP），消融对比就会失真。

对于采用 GQA 与 SwiGLU 的标准稠密 Llama 架构（隐藏维度 $d$、层数 $L$、查询头数 $n_q$、键值头数 $n_{kv}$、单头维度 $d_h = d/n_q$、FFN 中间维度 $d_{\text{ff}}$、词表大小 $V$，无 Bias），精确参数量公式为：

$$N_{\text{emb}} = \begin{cases} V \cdot d, & \text{Tied Embeddings} \\ 2 V \cdot d, & \text{Untied Embeddings} \end{cases}$$

$$N_{\text{attn}}^{(l)} = 2 d^2 + 2 d (n_{kv} d_h) = 2 d^2 \left(1 + \frac{n_{kv}}{n_q}\right)$$

$$N_{\text{mlp}}^{(l)} = 3 \, d \, d_{\text{ff}}, \qquad N_{\text{norm}} = (2L + 1)\, d$$

$$N_{\text{total}} = N_{\text{emb}} + L \cdot \left(N_{\text{attn}}^{(l)} + N_{\text{mlp}}^{(l)}\right) + N_{\text{norm}}$$

将 SmolLM3 消融基线（Llama 3.2 1B 配置：$d=2048, L=16, n_q=32, n_{kv}=8, d_{\text{ff}}=8192, V=128{,}256$）代入验算：
- **Embedding（Tied）**：$128{,}256 \times 2{,}048 = 262.67\text{M}$（占总参数 **21.3%**！若改为 Untied，总参数直接暴涨 $262.67\text{M}$ 至 $1.50\text{B}$，对比严重失真）；
- **16 层 GQA-8 Attention**：$16 \times 2 \times 2048^2 \times (1 + 8/32) = 167.77\text{M}$（相比 MHA 节省了 $100.66\text{M}$ 参数）；
- **16 层 SwiGLU MLP**：$16 \times 3 \times 2048 \times 8192 = 805.31\text{M}$（占主体 **65.2%**）；
- **RMSNorm**：$33 \times 2048 \approx 0.07\text{M}$；
- **总参数量**：$N_{\text{total}} \approx \mathbf{1.24\text{B}}$（非嵌入参数 $N_{\text{non-emb}} \approx 0.97\text{B}$；若采用原书 Python 辅助函数中的默认值 `num_key_value_heads=4`，则总参数为 $1.22\text{B}$）。

你可以直接使用下方的交互式参数计算器，实时调整 `hidden_size`、层数、GQA 比例、词表大小与 Tied Embeddings，直观观察各模块的参数占比变化：

{% embed embeds/e04_parameter-calculator.html 450 交互式实验：稠密 Transformer 参数分布计算器（调整词表、GQA 与 Tied Embeddings 观察等参量配平） %}

### 3.3 核心算力公式：$C \approx 6ND$ 与消融 GPU-Hour 精确核算

在规划任何消融实验前，必须能手算出**总浮点计算量、墙钟时间（Wall-Clock Time）、GPU-Hours 与硬件利用率（MFU）**四项关键指标。

对于稠密 Transformer，处理 $D$ 个训练 Token 所需的有效算法浮点运算量满足经典近似：

$$C \approx 6 N D$$

{% details 推导展开：为什么稠密 Transformer 训练计算量约等于 6ND？ %}

对任意线性层矩阵乘 $Y = X W$（其中 $X \in \mathbb{R}^{B \times d_{\text{in}}}$，$W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$，含参数 $n = d_{\text{in}} d_{\text{out}}$，处理 $B$ 个 Token）：
1. **前向传播（Forward）**：输出矩阵每个元素需做 $d_{\text{in}}$ 次乘加（FMA = 2 FLOPs），共 $2 B d_{\text{in}} d_{\text{out}} = 2 n B$ FLOPs；
2. **反向传播——对输入激活求导**：$\frac{\partial \mathcal{L}}{\partial X} = \frac{\partial \mathcal{L}}{\partial Y} W^\top$，维度 $(B \times d_{\text{out}}) \times (d_{\text{out}} \times d_{\text{in}})$，共 $2 n B$ FLOPs；
3. **反向传播——对权重求梯度**：$\frac{\partial \mathcal{L}}{\partial W} = X^\top \frac{\partial \mathcal{L}}{\partial Y}$，维度 $(d_{\text{in}} \times B) \times (B \times d_{\text{out}})$，共 $2 n B$ FLOPs。

将所有线性层求和（序列长度 $S \ll 6d$ 时，Attention 二次项 $O(L S^2 d)$ 相比线性项 $6ND$ 较小；长序列下则需额外加上注意力项 $12 L S d$ 每 Token）：
$$C_{\text{step}} \approx (2 + 2 + 2) N \cdot D_{\text{step}} = 6 N D_{\text{step}}$$

**系统补充**：若开启全层 **Activation Checkpointing（重计算）** 以换取显存，反向前需重跑一次前向传播，GPU 实际执行的硬件 FLOPs 为 $8ND$，但业界计算 **MFU（Model FLOPs Utilization）** 统一以有效算法 FLOPs $6ND$ 作为分子：
$$\text{MFU} = \frac{6 N \cdot \text{TPS}_{\text{GPU}}}{F_{\text{peak}}}$$
其中 $\text{TPS}_{\text{GPU}}$ 为单卡每秒处理 Token 数，$F_{\text{peak}}$ 为单卡 BF16 稠密 Tensor Core 理论峰值算力（H100 SXM 为 $989\text{ TFLOPS}$）。

{% enddetails %}

给定集群卡数 $G$ 与单卡实测吞吐 $\text{TPS}_{\text{GPU}}$，单次消融实验的墙钟时间与 GPU 小时预算为：

$$T_{\text{wall}} = \frac{D}{G \cdot \text{TPS}_{\text{GPU}}}, \qquad \text{GPU-Hours} = G \cdot \frac{T_{\text{wall}}}{3600} = \frac{D}{3600 \cdot \text{TPS}_{\text{GPU}}}$$

#### 实战核对：SmolLM3 1B 消融 YAML 配置逐项验算

回到原文给出的 Nanotron 1B 基线 YAML：
- **并行配置**：`dp=8, tp=1, pp=1`（1B 参数量 + AdamW FP32 状态总显存轻松装入单张 80GB H100，无需引入 TP/PP 通信开销）；
- **全局批大小（GBS）精确核算**：
  $$\text{GBS} = \text{dp} \times \text{grad\_acc} \times \text{MBS} \times S = 8 \times 16 \times 3 \times 4096 = 1{,}572{,}864\text{ tokens/step} \approx 1.57\text{M tokens}$$
  - 按 YAML 注释 `train_steps: 20000` 计算：$20{,}000 \times 1.5729\text{M} = \mathbf{31.46\text{B tokens}}$（对应 30B 级短程消融）；
  - 按正文主力配置 `45B tokens` 计算：需约 $28{,}610$ 步（比 1.24B–1.7B 模型的 Chinchilla 最优点 $D \approx 20N \approx 25\text{B}\text{--}35\text{B}$ 刻意略高，以换取更低方差的评测信号）；
- **墙钟时间与 MFU 核对**（8×H100，实测 $\text{TPS}_{\text{GPU}} = 42{,}000\text{ tok/s}$）：
  $$T_{\text{wall}} = \frac{45 \times 10^9}{8 \times 42{,}000} \approx 133{,}929\text{ s} \approx \mathbf{37.2\text{ 小时（1.55 天）}}$$
  $$\text{GPU-Hours} = 8 \times 37.2 \approx \mathbf{298\text{ GPU-h}}$$
  $$\text{MFU}_{1\text{B}} = \frac{6 \times 1.236 \times 10^9 \times 42{,}000}{989 \times 10^{12}} \approx \mathbf{31.5\%}$$
  *(注：1B 模型矩阵维度 $d=2048$ 偏窄，且 $128\text{k}$ 大词表 LM Head 占比较高，在 H100 上取得约 $31.5\%$ MFU 属于典型真实工程表现。)*

- **优化器与调度核对**：AdamW（$\beta_1=0.9, \beta_2=0.95, \epsilon=10^{-8}$，梯度裁剪 `clip_grad=1.0`），峰值学习率 $5\times 10^{-4}$，线性预热 2,000 步（占 10%），余弦衰减 18,000 步至 $5\times 10^{-5}$（峰值 10%）。
- **固定架构消融数据配比**：`70% FineWeb-Edu`（通用英文）+ `20% Stack-Edu-Python`（代码）+ `10% FineMath-3plus`（数学）。架构消融锁死该配比，数据消融则锁死 `model` 与 `optimizer` 仅变动 `data_stages`。

{% details 自测思考题：SmolLM3 3B 主训练（384×H100，30 天，11T Tokens）的总 FLOPs 与端到端有效 MFU 是多少？ %}

**解析**：
1. **总有效计算量**：
   $$C = 6 N D \approx 6 \times (3 \times 10^9) \times (11 \times 10^{12}) = 1.98 \times 10^{23}\text{ FLOPs} \quad (\approx 198\text{ ZFLOPs})$$
2. **总 GPU-Hours**：$384 \times 30 \times 24 = 276{,}480\text{ GPU-h}$；
3. **含偶发停机摊销后的端到端平均单卡吞吐**：
   $$\overline{\text{TPS}}_{\text{GPU}} = \frac{11 \times 10^{12}}{276{,}480 \times 3600} \approx 11{,}052\text{ tok/s/GPU}$$
4. **端到端有效 MFU**（含集群停机、Checkpoint 与重启折损）：
   $$\text{MFU}_{\text{e2e}} = \frac{6 \times 3 \times 10^9 \times 11{,}052}{989 \times 10^{12}} \approx 20.1\%$$
   可见在百卡级长程训练中，除了内核级 MFU，**Goodput（有效训练时间占比、Checkpoint 开销与故障恢复速度）**同样对端到端吞吐具有决定性影响——这正是我们在 Part 8–9 基础设施章节重点深挖的主题。

{% enddetails %}

## 四、早期评测的信噪比（SNR）工程

### 4.1 为什么“只看训练 Loss”会误导决策？

训练 Loss 平滑下降且无 Spike 是健康训练的**必要条件**，但在以下四种场景下绝非**充分条件**：
1. **跨数据集熵差异**：Wikipedia 语料风格高度规整、条件熵低，其验证 Loss 天然低于复杂网页语料，但纯训 Wikipedia 会产出一个泛化极差的偏科模型；
2. **跨分词器不可比**：不同 Tokenizer 的词表大小与压缩率（Bytes/Token）不同，单 Token 交叉熵损失的度量单位根本不一致（若要跨分词器比较，必须换算为每字节比特数 BPB，详见 Part 3）；
3. **细分能力被均值淹没**：数学推理、代码合成或长距离检索在全局 Token 分布中占比极低，其性能退化会被海量普通自然语言 Token 的平均 Loss 完全掩盖；
4. **收敛后的隐式偏置（Implicit Bias）**：Liu et al.（2022）证明，即便预训练 Loss 趋近平台期，下游任务泛化性能依然可能因优化轨迹的隐式正则化而持续改善。

### 4.2 高信噪比基准的四项统计学判据与任务形式数学

依据 FineTasks 与 FineWeb2 的系统性研究，用于消融决策的下游评测必须同时满足：
1. **单调性（Monotonicity）**：得分随训练 Token 数单调递增；
2. **低噪声（Low Noise）**：相同配置换不同随机种子时，得分标准差足够小；
3. **高于随机基线（Above-Random）**：在消融预算区间内即能明显脱离随机猜测平台；
4. **排序一致性（Ranking Consistency）**：早期消融得出的方案优劣排位与后期大规模训练结果一致。

#### 三种评测形式（CF vs MCF vs FG）的系统对比

| 任务形式 | 提示词构造方式 | 打分机制 | 早期消融适用性 | 适用阶段 |
| --- | --- | --- | --- | --- |
| **CF（Cloze Formulation，完形填空）** | Prompt 仅含题干，**不列选项字母** | 分别计算各候选答案续写的对数似然 | ✅ **极佳早期信号**（无需指令格式对齐能力） | **小规模预训练消融首选** |
| **MCF（Multiple Choice Format，显式多选）** | Prompt 显式列出 `A/B/C/D` 选项 | 比较 `A/B/C/D` 单个选项 Token 的概率 | ⚠️ 早期长期停留在随机水平（存在 Loss 相变阈值） | **主训练中后期接入** |
| **FG（Free-form Generation，自由生成）** | Prompt 含题干（或 Few-shot 示例） | 贪心解码完整输出 + 规则/代码单测判分 | ❌ 小模型短训难度过高（1B 略去，3B 仅用于数学/代码） | **3B 消融 & 后训练主力** |

**为什么 CF 必须按字符数归一化（Character-Length Normalization）？**

在 CF 评测中，候选答案 $c \in \mathcal{C}$ 的原始联合对数似然 $\sum_{t=1}^{|c|_{\text{tok}}} \log P_\theta(w_t \mid x, w_{<t})$ 是若干个负数之和——**答案越长，累加的负项越多，似然值天然越低**，导致模型严重偏袒短选项。SmolLM3 采用按**字符长度 $|c|_{\text{char}}$** 归一化的判别准则：

$$\hat{y} = \arg\max_{c \in \mathcal{C}} \; \frac{1}{|c|_{\text{char}}} \sum_{t=1}^{|c|_{\text{tok}}} \log P_\theta(w_t \mid x, w_{<t})$$

> **工程细节**：相比按 Token 数 $|c|_{\text{tok}}$ 归一化，按**字符数 $|c|_{\text{char}}$** 归一化对不同分词器的切分粒度完全不变（Tokenizer-Invariant），在分词器消融时尤为关键。

**MMLU MCF 的涌现相变阈值**：OLMES（Gu et al., 2025）发现 7B 模型需训练至 ~500B tokens 才在 MMLU MCF 上摆脱 25% 随机猜测；SmolLM2（1.7B）则要等到 **6T tokens** 之后才跨越该拐点。Du et al.（2025）指出，其本质并非“参数量魔法”，而是**预训练交叉熵 Loss 跌破特定临界阈值**时，模型才足以把题干语义映射到 `A/B/C/D` 选项符号上。

### 4.3 SmolLM3 消融评测套件与抽样方差核算

SmolLM3 基于 [LightEval](https://github.com/huggingface/lighteval) 构建了如下消融评测矩阵（沿用 FineWeb 套件但**剔除了噪声过大的 SIQA**；为提速，多选类基准每项抽样 $n = 1{,}000$ 题并以 CF 打分；GSM8K、HumanEval 与长上下文 RULER 在 3B 消融中全量评测、在 1B 中略去）：

| 评测基准 | 能力领域 | 任务类型 | 全量题数 | 消融执行策略 |
| --- | --- | --- | --- | --- |
| MMLU | 57 学科综合知识 | 多项选择（CF） | 14k | 抽样 1,000 题 |
| ARC | 中小学科学推理 | 多项选择（CF） | 7k | 抽样 1,000 题 |
| HellaSwag | 日常情境叙事补全 | 多项选择（CF） | 10k | 抽样 1,000 题 |
| WinoGrande | 代词指代消歧 | 二选一（CF） | 1.7k | 抽样 1,000 题 |
| CommonSenseQA | 日常概念常识 | 多项选择（CF） | 1.1k | 抽样 1,000 题 |
| OpenBookQA | 基础科学推理 | 多项选择（CF） | 500 | 全量 500 题 |
| PIQA | 物理常识推理 | 二选一（CF） | 1.8k | 抽样 1,000 题 |
| GSM8K | 小学数学应用题 | 自由生成（FG） | 1.3k | 3B 全量 / 1B 略去 |
| HumanEval | Python 函数合成 | 自由生成（FG） | 164 | 3B 全量 / 1B 略去 |

你可以通过下方的 Hugging Face 交互数据浏览器直接检视各基准的原始题干与答案格式：

<iframe src="https://huggingface.co/datasets/HuggingFaceTB/llm-benchmarks-viewer/embed/viewer/default/mmlu" class="card card--p0" frameborder="0" width="100%" height="450px"></iframe>

{% details 统计推导：每项基准只抽样 1,000 题，会引入多大的评测噪声？ %}

将单题答对与否建模为独立伯努利变量 $\text{Bernoulli}(p)$，在 $n = 1{,}000$ 道题上的样本均值标准误（Standard Error）为：
$$\text{SE}(p) = \sqrt{\frac{p(1-p)}{n}}$$

当准确率 $p \approx 0.50$（方差最坏情形）时：
$$\text{SE}(0.50) = \sqrt{\frac{0.25}{1000}} \approx \mathbf{1.58\%}$$

对于 OpenBookQA（$n = 500$），单基准标准误更达 $\sqrt{0.25/500} \approx \mathbf{2.24\%}$。

**工程推论**：
1. 在单个 1,000 题基准上，$0.5\% \sim 1.0\%$ 的分差完全落在 $1\sigma$ 抽样噪声带内，**切勿凭单基准微弱起伏下结论**；
2. 将 7 个独立多选基准聚合求平均后，有效样本量提升至 $\sim 6{,}500$ 题，均值标准误压缩至 $\approx 0.6\%$，信噪比显著改善；
3. 当两个候选方案的核心聚合分差非常接近（如 $< 0.5\%$）时，必须通过**不同随机种子（Multi-Seed）重复运行**来量化训练随机性方差。

{% enddetails %}

## 五、全周期算力账本：研发与排障为何超过主训练的一半？

许多团队在申请集群预算时，只用 $6ND$ 估算一次主训练的 GPU-Hours，最终在项目中途弹尽粮绝。SmolLM3 公开的完整预训练算力账单提供了极具警醒意义的行业基准：

| 阶段 | 占用 GPU 数 | 墙钟天数 | GPU 小时 | 占总预算比例 | 占主训练比例 |
| --- | --- | --- | --- | --- | --- |
| 主预训练运行（含偶发停机） | 384 | 30 | 276,480 | 63.16% | 100.0% |
| 预训练阶段消融（~20 天累计） | 192 | 15 | 69,120 | 15.79% | 25.0% |
| Mid-training 阶段消融 | 192 | 10 | 46,080 | 10.53% | 16.7% |
| 意外扩展故障重启与排障 | 384 / 192 | 3 / 4 | 46,080 | 10.53% | 16.7% |
| **合计（不含评测）** | - | - | **437,760** | **100.0%** | **158.3%** |
| *附加：全流程评测（估算）* | *单卡/8卡* | *贯穿全程* | *< 10,000* | *~2.2%* | *~3.6%* |

**关键工程洞见**：
- **隐藏的冰山**：SmolLM3 累计跑了超过 **100 组消融实验**，消融 + 排障合计消耗 **161,280 GPU 小时**，高达主训练算力（276,480 GPU-h）的 **58.3%**；
- **评测不是免费的**：每 10B tokens 在 11T 全程上跑一次全量评测（1,100 次检查点 × 1.5h/GPU），外加长上下文单次 8 GPU × 1h，总评测开销接近 10,000 GPU-h；
- **看穿“560 万美元”表象**：DeepSeek-V3 广为流传的 **560 万美元**仅对应**最后一次成功主训练**的账面算力成本；对于具备重大架构原创性的前沿模型，水面之下的消融、探索性失败实验与系统排障成本必然远高于单次主训练；
- **团队预算规划经验公式**：若复用成熟配方，总算力应按主训练的 **$1.3\times \sim 1.5\times$** 预留；若涉及架构创新或冲击 SOTA，务必按 **$1.6\times \sim 2.0\times$** 以上预留消融与容错缓冲。

## 六、高可靠实验交战规则（Rules of Engagement）

> **一句话总结（TL;DR）**：**保持偏执（Be paranoid）**——一旦跑通可靠基线，绝不允许任何未经测试的变更静默合入。

下表将原文的四条实验交战规则转化为团队可直接落地的工程检查清单（SOP）：

| 交战规则 | 典型翻车场景 | 强制工程落地方案 |
| --- | --- | --- |
| **1. 启动前验证评测套件** | GSM8K 答案提取正则漏匹配 `\boxed{}` 或 Prompt 少一个换行符，导致全员对着错误指标调参一周 | 开训前先用评测套件跑一遍公开基线（如 Llama 3.2 / SmolLM2），**逐项对齐官方报告分数**；生成式基准（GSM8K / HumanEval）必须人工肉眼抽检样本 Prompt 与提取结果 |
| **2. 测试每一处微小变更** | 顺手升级 PyTorch / FlashAttention / Transformers 小版本或“只改了两行代码”，悄悄引入精度偏移或显存回归 | 锁定容器镜像与依赖哈希；任何 PR 或依赖升级必须跑通**核心路径单元测试 + 短程 Loss 曲线回归比对**（参考 Elana Simon 的 PyTorch 排障案例） |
| **3. 单变量控制原则** | 同时把 MHA 改成 GQA、换了学习率并调了数据配比，指标涨了却说不清归因，甚至掩盖了某项负优化 | 每组实验只改 YAML 中一个字段（`model` / `optimizer` / `data_stages`）；确认净收益后再逐项叠加复测 |
| **4. 保证足量 Token 与评测覆盖** | 为省算力只跑 5B tokens 或只盯 1 个基准，追逐随机噪声做出错误架构决策 | 1B 代理模型至少训练至高于 Chinchilla 最优点（如 30B–45B tokens）；覆盖知识、推理、常识、数学、代码多维套件，分差接近时补跑多随机种子 |

{% details 自测思考题：团队想把基线的 Tied Embeddings 改为 Untied Embeddings，同时把学习率从 5e-4 提高到 8e-4，在 1B 模型上跑 10B tokens 并仅看训练 Loss。请指出该消融方案中的 4 处工程缺陷！ %}

**参考诊断**：
1. **违反单变量控制**：同时改动了架构（Untied Embeddings）与优化超参（Peak LR），无法区分最终差异归因于哪一项；
2. **违反等参量公平对比**：在 $V=128{,}256, d=2048$ 下，取消 Tied Embeddings 会使参数量净增 $262.7\text{M}$（增幅高达 $21.3\%$），此时即便指标上升，也可能只是“模型变大了”而非 Untied 本身更优，应同步调整层数或隐藏维度配平参数量（或采用 Iso-FLOP 预算）；
3. **训练 Token 数严重不足**：10B tokens 远低于 1.2B–1.5B 模型的 Chinchilla 最优点（~25B–35B），且处于下游能力尚未充分分化的早期高噪声区，难以可靠外推；
4. **评测维度单一**：仅看预训练 Loss 无法捕捉不同组件对知识记忆、推理与下游泛化的结构性影响，必须接入满足四项原则的 CF 下游评测套件。

{% enddetails %}
