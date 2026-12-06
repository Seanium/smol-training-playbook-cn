## 模型架构设计

既然实验框架已经搭建就绪，接下来就要做出定义模型形态的关键决策。从模型规模、注意力机制到分词器，每一项选择都会引入新的约束与机遇，直接影响模型的训练效率与最终使用体验。

回想一下[训练指南针（为什么、做什么、怎么做）](../index.html#training-compass-why--what--how)：在做任何技术拍板之前，必须先厘清**为什么（why）**和**做什么（what）**。我们为什么要训练这个模型？它最终应该长什么样？

这听起来像是常识，但正如前文所强调的，在这一步保持克制与清醒能够为后续决策定调，避免陷入永无止境的实验泥潭。我们的目标是打造英文 SOTA 模型？长上下文是否是核心优先级？还是为了验证某种全新架构？尽管不同场景下的训练主循环大同小异，但需要运行的消融实验和愿意接受的权衡取舍截然不同。尽早回答这些问题，有助于在启动正式训练前，合理分配数据工程与架构研发的时间精力，并决定在各自领域投入多少创新风险。

因此，我们不妨以身作则，先梳理指导 SmolLM3 设计的核心目标：打造一款面向端侧设备（on-device）部署的强力模型，兼具出色的多语言能力、扎实的数学与代码实力以及稳健的长上下文处理能力。正如前文所述，这些目标将我们引向了一个 **3B 参数量的稠密（Dense）模型**——大到足以支撑强劲能力，又小到足以流畅装入手机内存。考虑到边缘设备的显存/内存限制以及紧凑的项目周期（大约三个月），我们选择了稠密 Transformer，而非混合专家（MoE）或混合（Hybrid）架构。

虽然我们手里已有 SmolLM2 在较小规模（1.7B 参数）上的英文成功配方<d-footnote>SmolLM2 是我们上一代小语言模型系列，包含 135M、360M 和 1.7B 三个面向端侧部署的规格，仅支持英文且上下文长度为 8k。</d-footnote>，但放大规模意味着必须重新验证一切，并正面迎接多语言和超长上下文等全新挑战。清晰的目标直接塑造了我们的技术路线。例如，在 SmolLM2 预训练尾声阶段，我们在扩展上下文长度时遇到了不少阻力；因此到了 SmolLM3，我们从一开始就在架构上做好铺垫——引入 **NoPE** 和**文档内掩码（intra-document masking）**（下文详述）——以最大化长上下文扩展的成功率，事实证明这一策略非常奏效。

目标明确之后，就可以着手制定将其落地的技术方案了。在本章及下一章中，我们将系统性地展开这些核心决策：架构设计、数据配比与超参数配置。请把这一阶段视为战略规划期——把地基打牢，才能在真正的训练马拉松中避免代价高昂的失误。

## 架构选择概览

观察近期发布的代表性模型——例如 Qwen3、Gemma 3 或 DeepSeek-V3——你会发现尽管细节各异，它们依然共享同一座基石：2017 年提出的 Transformer 架构（Vaswani et al., 2017）。多年过去，其主干结构并未发生颠覆性变化，但核心组件经历了持续的工程演进。无论你构建的是稠密模型、MoE 模型还是混合架构，手中的积木本质上仍是同一套。

这些演进源自各团队对更优性能的极致追求，以及对特定瓶颈的定向攻克：推理期的显存墙、大规模训练中的数值不稳定性、以及处理超长上下文的需求。其中一些改进已成行业共识，例如将多头注意力（MHA）替换为计算更高效的分组查询注意力（GQA，Ainslie et al., 2023）；而另一些方向（例如不同的位置编码方案）仍在激烈演进中。终有一天，今天的探索性实验会沉淀为明天的默认基线。

那么，当代大语言模型（LLM）究竟在用什么配置？让我们看看前沿模型收敛出的技术版图。遗憾的是，并非所有模型都公开了训练细节，但 DeepSeek、OLMo、Kimi 和 SmolLM 等开源家族提供的透明度，已经足以让我们窥见当前主流格局<d-footnote>Sebastian Raschka 的博客 <a href="https://sebastianraschka.com/blog/2025/the-big-llm-architecture-comparison.html">《Big LLM Architecture Comparison》</a> 对 2025 年现代 LLM 架构做了非常出色的全景综述。</d-footnote>：

| 模型 | 架构 | 参数量 | 训练 Token 数 | 注意力机制 | 最终上下文长度 | 位置编码 | 训练精度 | 初始化标准差 | 优化器 | 峰值学习率 | 学习率调度 | Warmup 步数 | Batch Size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek LLM 7B | Dense | 7B | 2T | GQA | 4k | RoPE | BF16 | 0.006 | AdamW | 4.2×10⁻⁴ | Multi-step | 2k | 9.4M |
| DeepSeek LLM 67B | Dense | 67B | 2T | GQA | 4k | RoPE | BF16 | 0.006 | AdamW | 3.2×10⁻⁴ | Multi-step | 2k | 18.9M |
| DeepSeek-V2 | MoE | 236B（激活 21B） | 8.1T | MLA | 128k | Partial RoPE | - | 0.006 | AdamW | 2.4×10⁻⁴ | Multi-step | 2k | 9.4M→37.7M（warmup 225B） |
| DeepSeek-V3 | MoE | 671B（激活 37B） | 14.8T | MLA | 128k | Partial RoPE | FP8 | 0.006 | AdamW | 2.2×10⁻⁴ | Multi-step + cosine | 2k | 12.6M→62.9M（warmup 469B） |
| MiniMax-01 | MoE + hybrid | 456B（激活 45.9B） | 11.4T | 线性注意力 + GQA | 4M | Partial RoPE | - | Xavier + DeepNorm 缩放 | AdamW | 2×10⁻⁴ | Multi-step | 500 | 16M→32M→64M→128M |
| Kimi K2 | MoE | 1T（激活 32B） | 15.5T | MLA | 128k | Partial RoPE | BF16 | 推测为 0.006 | MuonClip | 2×10⁻⁴ | WSD | 500 | 67M |
| OLMo 2 7B | Dense | 7B | 5T | MHA | 4k | RoPE | BF16 | 0.02 | AdamW | 3×10⁻⁴ | Cosine | 2k | 4.2M |
| SmolLM3 | Dense | 3B | 11T | GQA | 128k | NoPE | BF16 | 0.02 | AdamW | 2×10⁻⁴ | WSD | 2k | 2.3M |

如果表中出现了一些尚不熟悉的术语（如 MLA、NoPE 或 WSD），不必担心，我们将在后续章节逐一拆解。眼下只需留意它们的多样性：不同的注意力机制（MHA、GQA、MLA）、不同的位置编码（RoPE、NoPE、Partial RoPE）以及不同的学习率调度策略（Cosine、Multi-step、WSD）。

面对如此庞大的架构选型清单，初看之下甚至不知该从何下手。处理这类问题一贯的策略是循序渐进、由简入繁。我们将先聚焦最基础的**稠密模型**，逐一深入剖析每个架构组件；随后再深入探讨 **MoE** 和**混合模型**，分析各自的适用场景；最后（在下一章中）转向常被低估却至关重要的组件——分词器（Tokenizer）：该直接沿用现有分词器还是从头训练？又该如何评估分词器的好坏？

<div markdown="1" class="announce">
**📍 消融实验统一配置**

本章其余部分将沿用上一章确立的消融基准来验证绝大多数架构决策：基于 Llama 3.2 1B 架构的 **1B 基线模型**，在由 FineWeb-Edu、FineMath 与 Python-Edu 混合构成的 **45B Token** 上训练。每组实验均同时展示训练 Loss 曲线与下游评测基准得分，以全面评估每项改动的影响。所有实验的 Nanotron 配置文件均已开源在 [HuggingFaceTB/training-guide-nanotron-configs](https://huggingface.co/datasets/HuggingFaceTB/training-guide-nanotron-configs/tree/main)。
</div>

我们先从每个大语言模型的心脏出发：注意力机制。

## 注意力机制（Attention）

注意力机制是 Transformer 架构研究中竞争最激烈的领域之一。尽管预训练阶段的计算量主要由前馈网络（FFN）主导，但到了推理阶段（尤其是长上下文推理），注意力层会迅速演变为核心瓶颈——大幅推高算力消耗与 GPU 显存占用，进而压低吞吐量。下面我们快速巡礼主流注意力机制，看看它们如何在模型容量与推理速度之间做权衡。

### 注意力头应该怎么配？

**多头注意力（Multi-Head Attention, MHA）**是原始 Transformer（Vaswani et al., 2017）引入的标准注意力机制<d-footnote>如需快速重温 Transformer 基础原理，推荐阅读 Jay Alammar 的经典博文 <a href="https://jalammar.github.io/illustrated-transformer/">《The Illustrated Transformer》</a>。</d-footnote>。其核心思想是设置 $N$ 个注意力头，每个头独立执行相同的检索任务：将隐藏状态投影为查询（Query, $Q$）、键（Key, $K$）和值（Value, $V$），利用当前位置的 $Q$ 与历史 $K$ 匹配检索出最相关的 Token，最后汇总匹配 Token 对应的 $V$。

在推理阶段，我们无需为历史 Token 重复计算 $K$ 和 $V$，而是将其缓存复用——这部分显存被称为 **KV Cache**。随着上下文窗口不断拉长，KV Cache 极易成为推理瓶颈，吞噬巨额 GPU 显存。下面以采用 MHA 的 Llama 3 架构为例，简单估算序列长度为 8,192（BF16，即 $n_{\text{bytes}} = 2$）时的 KV Cache 大小 $s_{KV}$：

$$
\begin{aligned}
s_{KV} &= 2 \times n_{\text{bytes}} \times \text{seq} \times n_{\text{layers}} \times n_{\text{heads}} \times \text{dim}_{\text{heads}} \\
&= 2 \times 2 \times 8192 \times 32 \times 32 \times 128 = 4 \text{ GB} \quad (\text{Llama 3 8B}) \\
&= 2 \times 2 \times 8192 \times 80 \times 64 \times 128 = 20 \text{ GB} \quad (\text{Llama 3 70B})
\end{aligned}
$$

公式最前面的系数 $2$ 源于同时存储 Key 和 Value 两份缓存。可以看到，KV Cache 容量随序列长度线性增长；而如今上下文窗口正以指数级速度扩张，甚至迈向百万 Token 级别。因此，提升 KV Cache 效率对于推理期的长上下文扩展至关重要。

一个很自然的问题随之浮现：每个注意力头真的都需要独占一份独立的 KV 吗？大概率并不需要——**多查询注意力（Multi-Query Attention, MQA，Shazeer, 2019）**和**分组查询注意力（Grouped-Query Attention, GQA，Ainslie et al., 2023）**正是为此而生。最极致的方案是让所有 Query 头共享同一组 KV，从而直接将 KV Cache 压缩为原来的 $1 / n_{\text{heads}}$（对 Llama 3 70B 而言相当于足足缩小 64 倍！）。这就是 MQA 的思路，曾被 StarCoder 等模型用来替代 MHA。然而，MQA 在表达容量上的让步有时超出了我们的承受范围。折中方案是将 Query 头划分为若干组，每组共享同一份 KV——例如每 4 个 Query 头共享 1 组 KV。这就是 GQA，它在 MHA 的容量与 MQA 的效率之间取得了优雅的平衡。

更近期，DeepSeek-V2 提出了**多头潜在注意力（Multi-Head Latent Attention, MLA，DeepSeek-AI, 2024）**（并在 DeepSeek-V3 中延续使用），采用了截然不同的 KV Cache 压缩范式：它不是减少 KV 头的数量，而是压缩 KV 的维度——仅缓存一个低维潜在向量（latent vector），在推理运行时再实时解压还原出各头的 $K$ 和 $V$。凭借这一设计，DeepSeek 在取得超越 MHA 性能的同时，将 KV Cache 压缩到了等效于仅 2.25 组 KV 的 GQA 水平！为了让 MLA 与 RoPE（旋转位置编码）<d-footnote>RoPE（Rotary Position Embeddings，旋转位置编码）通过依据 Token 在序列中的位置对 Query 和 Key 向量施加旋转变换来注入位置信息，是目前绝大多数 LLM 的标准方案；我们将在本章“位置编码与长上下文”一节详细剖析。</d-footnote>兼容，还需要引入一小段独立的潜在向量专门承载 RoPE 信息。在 DeepSeek-V2 中，主潜在向量维度设为 $4 \times \text{dim}_{\text{head}}$，RoPE 专用部分设为 $0.5 \times \text{dim}_{\text{head}}$，合计 $4.5 \times \text{dim}_{\text{head}}$。由于该潜在向量同时用于重建 K 和 V，因此省去了公式开头原本针对 K、V 分别存储的系数 2。

下图直观对比了上述四种注意力机制的结构差异：

{% embed embeds/e05_attention-mechanisms.html 450 多头注意力（MHA）、分组查询注意力（GQA）、多查询注意力（MQA）与多头潜在注意力（MLA）结构示意图。通过将 Key 与 Value 联合压缩进低维潜在向量，MLA 显著削减了推理阶段的 KV Cache 占用。 %}

下表汇总了这四种注意力机制每个 Token 所需的 KV Cache 参数量。为简洁起见，此处按每 Token 的元素数量对比；若需计算实际显存字节数，只需再乘以每参数字节数（BF16/FP16 通常为 2）以及序列长度即可：

| 注意力机制 | 每 Token 的 KV Cache 参数量 |
| --- | --- |
| MHA | $2 \times n_{\text{heads}} \times n_{\text{layers}} \times \text{dim}_{\text{head}}$ |
| MQA | $2 \times 1 \times n_{\text{layers}} \times \text{dim}_{\text{head}}$ |
| GQA | $2 \times g \times n_{\text{layers}} \times \text{dim}_{\text{head}}$（通常 $g = 2, 4, 8$） |
| MLA | $4.5 \times n_{\text{layers}} \times \text{dim}_{\text{head}}$ |

接下来，看看这些注意力机制在真实消融实验中的表现！

#### 消融实验：GQA 综合表现胜过 MHA

我们的 [1B 基线模型](https://huggingface.co/datasets/HuggingFaceTB/ablations-training-configs/blob/main/baseline_config_1B.yaml)配备了 32 个 Query 头和 8 个 KV 头，对应 GQA 分组比例（Query 头数 / KV 头数）为 $32 / 8 = 4$<d-footnote>部分训练框架将该比值称为 GQA ratio：即每组共享 KV 的 Query 头数量 = Query heads / KV heads。</d-footnote>。如果我们换成标准 MHA，或者进一步减少 KV 头数、提高 GQA 比例，模型性能会如何变化？

改变 KV 头数会影响总参数量，尤其是 MHA 情形下参数量会暴涨超过 100M。为保证公平对比，我们对 MHA 和部分大 KV 组配置微调了层数，使总参数量对齐在约 1.2B 附近；其余组保持默认 16 层。我们对比了 MHA、MQA 以及四种 GQA 配置（比例分别为 2、4、8、16）。所有实验的 Nanotron 配置均可在 [attention 消融目录](https://huggingface.co/datasets/HuggingFaceTB/training-guide-nanotron-configs/tree/main/attention)找到：

| 注意力类型 | Query 头数 | KV 头数 | 层数 | 总参数量 | 备注 |
| --- | --- | --- | --- | --- | --- |
| MQA | 32 | 1 | 16 | 1.21B | — |
| GQA（比例 16） | 32 | 2 | 16 | 1.21B | — |
| GQA（比例 8） | 32 | 4 | 16 | 1.22B | **我们的基线** |
| GQA（比例 4） | 32 | 8 | 16 | 1.24B | — |
| GQA（比例 2） | 32 | 16 | 15 | 1.22B | 减少层数对齐参数量 |
| MHA | 32 | 32 | 14 | 1.20B | 减少层数对齐参数量 |
| GQA（比例 2） | 32 | 16 | 16 | 1.27B | 参数偏大——未纳入消融 |
| MHA | 32 | 32 | 16 | 1.34B | 参数偏大——未纳入消融 |

观察消融实验结果可以发现：MQA 和比例为 16 的 GQA（分别仅有 1 个和 2 个 KV 头）明显落后于 MHA；而比例为 2、4、8 的 GQA 配置则基本与 MHA 持平：

{% embed embeds/e06_d3-line-chart.html 450 注意力机制消融实验：MHA、MQA 与不同分组比例 GQA 的训练 Loss 曲线对比 %}

{% embed embeds/e07_d3-six-line-charts.html 560 注意力机制消融实验：MHA、MQA 与不同分组比例 GQA 在六项下游基准评测上的得分曲线 %}

训练 Loss 曲线与下游评测基准的结论高度一致：在 HellaSwag、MMLU 和 ARC 等基准上差距清晰可辨，而在 OpenBookQA 和 WinoGrande 上则带有一定评测噪声。

基于这组消融结果，GQA 是替代 MHA 的稳健之选：在守住模型质量的同时显著提升推理效率。虽然部分最新模型采用了 MLA 以换取更高的 KV Cache 压缩比，但其生态普及度目前尚不及 GQA；此外，在我们进行消融实验时 Nanotron 尚未实现 MLA，因此未纳入测试。最终，SmolLM3 采用了 **4 组 KV 头的 GQA**（GQA ratio = 4）。

除了注意力模块本身的结构设计，训练期间施加的**注意力掩码模式（attention pattern）**同样至关重要。我们接着看文档掩码。

### 文档掩码（Document Masking） {#document_masking}

在训练序列中如何施加注意力掩码，既影响计算效率，也影响模型效果。这引出了**文档掩码（document masking）**以及一个更本质的问题：Dataloader 应该如何组织训练样本？

预训练阶段通常采用固定长度的序列，而原始语料中的文档长度千差万别——一篇科研论文可能有 10k Token，一段简短代码可能只有几百 Token。如何把变长文档塞进定长训练序列？如果对短文档补零（padding）凑齐目标长度，大量算力将被白白浪费在毫无意义的填充 Token 上。因此，工业界普遍采用**序列打包（packing）**：先将文档随机打乱，用序列结束符 `<EOS>` 拼接成长流<d-footnote>另一种常见做法是在每篇文档开头添加序列起始符（BOS），此时模型与分词器配置中会出现单独的 <code>bos_token_id</code>。</d-footnote>，再按固定上下文长度切分成等长片段。

实际打包效果如下所示：

```markdown
File 1: "Recipe for granola bars..." (400 tokens) <EOS>
File 2: "def hello_world()..." (300 tokens) <EOS>
File 3: "Climate change impacts..." (1000 tokens) <EOS>
File 4: "import numpy as np..." (3000 tokens) <EOS>
...

拼接并按 4k 长度切分后：
Sequence 1: [File 1] + [File 2] + [File 3] + [File 4 前半段]
Sequence 2: [File 4 剩余部分] + [File 5] + [File 6] + ...
```

一条训练序列偶尔会恰好装下一篇完整长文档，但绝大多数文档远短于 4k，因此每条序列里往往拼接着多篇彼此毫无关联的随机文档。

在标准的因果掩码（causal masking）下，序列中的每个 Token 都可以关注此前出现过的所有 Token。于是上述例子中，File 4 的 Python 脚本里的 Token，会去注意前面毫不相干的燕麦棒食谱、函数定义以及气候变化文章。

不妨看看一条典型的 4k 预训练上下文里到底装着什么。Harm de Vries 的一项[长度分布分析](https://www.harmdevries.com/post/context-length/)指出，Common Crawl 和 GitHub 数据集中高达 80%–90% 的文档长度不足 2k Token。下图统计了本指南所用的最新预训练数据集的文档长度分布：

{% embed embeds/e08_token-distribution.html 450 FineWeb-Edu、DCLM、FineMath 与 Python-Edu 等主流预训练数据集的文档 Token 长度分布 %}

可以看到，在 FineWeb-Edu、DCLM、FineMath 和 Python-Edu 中，超过 80% 的文档同样少于 2k Token。这意味着在 2k 或 4k 训练窗口下使用标准因果掩码时，绝大多数 Token 的注意力算力都消耗在了关注同批次拼在一起的无关文档上。

<div markdown="1" class="announce">
**PDF 数据集中的更长文档**

虽然绝大多数网页语料由短文档主导，但源自 PDF 的数据集往往包含长得多的高质量文本。[FinePDFs](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) 的文档平均长度约为网页文本的 2 倍，将其与 FineWeb-Edu、DCLM 混合训练能够有效提升模型表现。
</div>

除了计算浪费，Zhao et al. (2024) 指出跨文档注意力还会引入无关上下文噪声，损害模型性能。他们提出**文档内掩码（intra-document masking）**：修改注意力掩码矩阵，令每个 Token 只能关注**同一篇文档内**的先前 Token。下图直观对比了两种掩码的差异：

{% embed embeds/e09_doc-masking.html 450 标准因果掩码（Causal Masking）与文档内掩码（Intra-Document Masking）注意力可见范围对比 %}

SkyLadder（Zhu et al., 2025）同样验证了文档内掩码的收益，但给出了另一个视角的解释：他们发现较短的有效上下文长度往往更有利于预训练收敛，而文档内掩码恰好降低了训练时的平均有效上下文长度。

![SkyLadder 论文实验结果：（a）预训练阶段较短上下文往往具有更低的验证困惑度；（b）文档内掩码（IntraDoc）在困惑度上优于随机打包（Random）与语义聚类打包（BM25）；（c）即使不使用位置编码，短上下文优势依然成立；（d）IntraDoc 将有效上下文长度分布显著拉向较短区间。](/assets/images/image_27c1384e-bcac-807c-807b-fac08be1d884.png)

Meta 在训练 Llama 3（Dubey et al., 2024）时也启用了文档内掩码：他们发现该技术对短上下文预训练影响有限，但在长上下文扩展阶段（此时二次方注意力计算开销显著放大）收益巨大。此外，ProLong 论文（Gao et al., 2024）同样证明，在对 Llama 3 8B 进行继续预训练扩展上下文时，启用文档掩码对长上下文和短上下文基准均有正向收益。

我们在 1B 基线模型上跑了一组消融实验，验证文档掩码是否会影响短上下文表现（配置文件见 [doc_masking.yaml](https://huggingface.co/datasets/HuggingFaceTB/training-guide-nanotron-configs/blob/main/doc_masking/doc_masking.yaml)）。在 Nanotron 中开启文档掩码非常简单，只需将 `_use_doc_masking` 设为 `true`：

```diff
model_config:
  _attn_implementation: flash_attention_2
  _fused_rms_norm: true
  _fused_rotary_emb: true
- _use_doc_masking: false
+ _use_doc_masking: true
```

如下方曲线所示，开启文档掩码后的训练 Loss 曲线和下游评测得分与标准因果掩码几乎完全一致：

{% embed embeds/e10_d3-line-chart.html 450 文档内掩码消融实验：开启与关闭 Document Masking 的训练 Loss 曲线对比 %}

{% embed embeds/e11_d3-six-line-charts.html 560 文档内掩码消融实验：开启与关闭 Document Masking 在六项下游基准上的评测曲线 %}

与 Llama 3 的观察一致，我们在短上下文任务上未见明显差异（仅在 PIQA 上有微弱提升）。但一旦扩展到长序列，文档掩码就成为加速训练的关键利器——尤其是在我们将上下文从 4k 扩展至 64k 的长上下文扩展阶段（详见[《预训练马拉松》](../training-marathon/)）。因此，SmolLM3 在整个预训练全程均默认启用了文档掩码。

讨论完注意力如何处理序列，接下来我们转向 Transformer 中另一块举足轻重的参数模块：词嵌入层（Embeddings）。

## 词嵌入共享（Embedding Sharing）

如果你仔细查看过 1B 消融基线的[配置文件](https://huggingface.co/datasets/HuggingFaceTB/training-guide-nanotron-configs/blob/main/baseline_config_1B.yaml)，会注意到它与经典 Transformer 的一处不同：通过标志位 `tie_word_embeddings` 启用了**词嵌入共享（embedding sharing / tied embeddings）**。

大语言模型包含两组词嵌入权重：其一是**输入嵌入（input embeddings）**，作为 Token ID 到向量的查表矩阵，形状为 $\text{vocab\_size} \times \text{hidden\_dim}$；其二是**输出嵌入（output embeddings / LM head）**，即最后一层将隐藏状态映射为词表 logits 的线性投影矩阵，形状为 $\text{hidden\_dim} \times \text{vocab\_size}$。若两者独立存储，总计占用 $2 \times \text{vocab\_size} \times \text{hidden\_dim}$ 个参数。对于小语言模型而言，一旦词表较大，这两块矩阵会占据总参数量的极高比例——这让权重共享（输出头复用输入嵌入矩阵的转置）成为小模型非常自然的优化选项。

{% embed embeds/e12_embedding-calculator.html 450 交互计算器：词表大小与隐藏维度对 Embedding 参数占比及 Tied Embeddings 节省比例的影响 %}

反观大模型，由于隐藏层和 FFN 主体极其庞大，嵌入层占比微乎其微，因此大模型通常不共享嵌入权重。例如在不共享嵌入的情况下，嵌入层在 Llama 3.2 8B 中仅占总参数量的 13%，而在 Llama 3.1 70B 中更是仅占 3%，如下方饼图所示：

{% embed embeds/e13_parameter-comparison.html 450 不同规模模型中 Embedding 参数占总参数量的比例对比 %}

#### 消融实验：共享嵌入模型追平参数更大的非共享变体

我们来实测词嵌入共享对 1B 消融模型的影响。这项测试受到 [MobileLLM](https://arxiv.org/abs/2402.14905) 在 125M 规模下系统消融的启发——MobileLLM 证明共享嵌入可削减 11.8% 的参数量，同时精度几乎无损。

在我们的 1B 基线上，取消词嵌入共享（untied）会使总参数量从 1.2B 膨胀到 1.46B。为做严谨对比，我们额外训练了一个减少层数的非共享变体，将其总参数量压回 1.2B。这样就有三组对照：
1. **1.2B 共享基线**（Tied，16 层）；
2. **1.2B 非共享等参变体**（Untied，12 层）；
3. **1.46B 非共享同层参考模型**（Untied，16 层）。

实验配置可在 [baseline_config_1B.yaml](https://huggingface.co/datasets/HuggingFaceTB/training-guide-nanotron-configs/blob/main/baseline_config_1B.yaml) 查看：

{% embed embeds/e14_d3-line-chart.html 450 词嵌入共享消融实验：1.2B Tied（16 层）、1.2B Untied（12 层）与 1.46B Untied（16 层）训练 Loss 对比 %}

{% embed embeds/e15_d3-six-line-charts.html 560 词嵌入共享消融实验：三种词嵌入配置在六项下游基准上的评测曲线 %}

训练 Loss 与下游评测结果给出了明确信号：尽管参数量少了 18%，我们的 1.2B 共享嵌入基线在除 WinoGrande 以外的所有基准上都追平了 1.46B 非共享模型；反观把层数从 16 层削减到 12 层的 1.2B 非共享模型，在 Loss 和各项基准上全面落后。这表明，**在同等参数预算下，把参数花在增加 Transformer 深度上，收益远高于解绑输入输出词嵌入**。

基于上述实测证据，SmolLM3-3B 坚定保留了词嵌入共享（`tie_word_embeddings: true`）。

不过，词嵌入本身并不编码 Token 的先后顺序——这项职责落在**位置编码**肩上。下一节，我们将追踪位置编码从标准 RoPE 到 NoPE（无位置编码）的演进脉络，看看如何为超长上下文铺平道路。

## 位置编码与长上下文（Positional Encoding & Long Context）

Transformer 处理文本时面临一个固有难题：它通过并行注意力一次性读取整个序列，天生没有“词序”概念。若缺乏显式的位置信号，在模型眼中，“Adam beats Muon”和“Muon beats Adam”并无本质区别。

解法便是**位置编码（positional embeddings）**——一套为每个 Token 赋予唯一序列“地址”的数学编码。然而，随着上下文窗口从早期 BERT 的 512 Token 一路狂飙至如今的数百万 Token，位置编码的选择对模型效果和计算效率的影响变得前所未有的关键。

### 位置编码的演进

早期 Transformer 采用简单的**绝对位置编码（absolute positional embeddings）**（Vaswani et al., 2017），本质上是一张可学习查表，把每个绝对位置（1, 2, 3...）映射为一个向量并加到词嵌入上。这在短序列上行之有效，却存在致命短板：模型推理时的最大输入长度被死死锁死在训练长度之内，开箱即用时几乎毫无长度外推能力。

于是学界转向**相对位置编码（relative positional embeddings）**，聚焦于 Token 之间的相对距离而非绝对坐标<d-footnote>想系统了解从基础位置编码到旋转位置编码的推导历程，推荐阅读 Hugging Face 博客 <a href="https://huggingface.co/blog/designing-positional-encoding">《Designing Positional Encoding》</a>。</d-footnote>。这非常符合语言直觉：两个词相距 3 个位置这一事实，远比它们具体出现在第 (5, 8) 位还是第 (105, 108) 位重要得多。

其中，**ALiBi（Attention with Linear Biases，Press et al., 2022）**直接按 Token 距离修正注意力分数：两个 Token 相距越远，其注意力权重受到的线性负偏置惩罚就越大（详细代码实现可参考 [labml.ai](https://nn.labml.ai/transformers/alibi/index.html)）。

但真正统治现代大语言模型江湖的技术，是 **RoPE（Rotary Position Embedding，Su et al., 2021）**。

### RoPE：将位置编码为旋转

RoPE 的核心洞察，是将位置信息表达为高维空间中的**旋转角度**。它不把位置向量加到词嵌入上，而是根据 Token 的绝对位置，直接旋转 Query 和 Key 向量。

其几何直觉非常清晰：将向量中每相邻两个维度视为二维平面上的一个圆周坐标，并绕原点旋转一个角度，该角度由两个因素共同决定：
- Token 在序列中的位置索引 $p$；
- 当前维度对的编号 $k$（不同维度对以不同频率旋转，频率构成以基准频率 `base` 为底的几何级数）。

```python
import torch

def apply_rope_simplified(x, pos, dim=64, base=10000):
    """
    Rotary Positional Embedding (RoPE)

    核心思想：
    - 每个 Token 拥有位置索引 p (0, 1, 2, ...)。
    - 向量中每两个相邻维度组成一对，索引为 k (0 .. dim/2 - 1)。
    - RoPE 将每对维度 [x[2k], x[2k+1]] 旋转角度 θ_{p,k}。

    公式：
      θ_{p,k} = p * base^(-k / (dim/2))

    - 较小的 k（靠前的维度对）→ 振荡快（角速度高）→ 捕捉局部精细位置关系；
    - 较大的 k（靠后的维度对）→ 振荡慢（角速度低）→ 捕捉长距离位置依赖。
    """
    rotated = []
    for i in range(0, dim, 2):
        k = i // 2  # 当前维度对的索引

        # 频率项：inv_freq 随 k 增大而指数衰减
        inv_freq = 1.0 / (base ** (k / (dim // 2)))
        theta = pos * inv_freq  # 位置 p 与维度对 k 对应的旋转角

        cos_t = torch.cos(torch.tensor(theta, dtype=x.dtype, device=x.device))
        sin_t = torch.sin(torch.tensor(theta, dtype=x.dtype, device=x.device))

        x1, x2 = x[i], x[i+1]

        # 施加二维旋转变换
        rotated.extend([x1 * cos_t - x2 * sin_t,
                        x1 * sin_t + x2 * cos_t])

    return torch.stack(rotated)


## Q, K: [batch, heads, seq, d_head]
Q = torch.randn(1, 2, 4, 8)
K = torch.randn(1, 2, 4, 8)

## 👉 在做点积之前，先对 Q 和 K 分别施加 RoPE
Q_rope = torch.stack([apply_rope_simplified(Q[0, 0, p], p, dim=8) for p in range(Q.size(2))])
K_rope = torch.stack([apply_rope_simplified(K[0, 0, p], p, dim=8) for p in range(K.size(2))])

scores = (Q_rope @ K_rope.T) / math.sqrt(Q.size(-1))
attn_weights = torch.softmax(scores, dim=-1)
```

如果觉得代码略显抽象，不妨用具体例子拆解一下。以短语 `"The quick brown fox"` 中的词 `"fox"` 为例：在我们的 1B 基线模型中，每个注意力头的 Query/Key 向量为 64 维，RoPE 将其两两配对为 32 组二维平面坐标：$(x_1, x_2), (x_3, x_4), (x_5, x_6), \dots$。我们先聚焦第一对维度 $(x_1, x_2)$（$k=0$）。`"fox"` 位于索引 3，因此 RoPE 对第一对维度施加的旋转角度为：

```python
rotation_angle = position × θ₀
               = 3 × (1 / 10000^(0/32))
               = 3 × 1.0
               = 3.0 radians
               ≈ 172°
```

尽管基准频率（base）为 10,000，但由于第一对维度的指数为 0，基准频率此处不起作用（任何非零数的 0 次幂均为 1）。下方交互演示直观展示了这一旋转过程：

{% embed embeds/e16_rope-demo.html 450 交互演示：RoPE 如何按 Token 位置与维度对频率旋转二维子空间向量 %}

当两个 Token 通过注意力点积交互时，奇迹便发生了：旋转后向量的内积天然只通过旋转角的**相位差**编码两者的相对距离（设两 Token 位置分别为 $m$ 和 $n$）：

```python
dot_product(RoPE(x, m), RoPE(y, n)) = Σₖ [xₖ * yₖ * cos((m - n) * θₖ)]
```

注意力模式严格只依赖于相对位移 $(m - n)$：无论两个 Token 出现在序列的什么绝对位置，只要相隔 5 个词，它们之间的角度关系便恒定不变。因此，模型得以学习平移不变的距离模式，并具备向更长序列外推的潜力。

### 配置 RoPE 基准频率（ABF 与 YaRN）

工程实践中，绝大多数 LLM 预训练初期都使用较短的上下文长度（2k–4k Token）和较低的 RoPE 基准频率（如 10k 或 50k）。从零开始直接训超长序列不仅计算极其昂贵（注意力开销呈二次方增长），而且长于 4k 的高质量文档本身稀缺（如前文[文档掩码](#document_masking)一节所统计）；相关研究也表明过早引入长序列反而会拖累短上下文表现（SkyLadder）。模型初期主要学习局部词汇关联，长上下文帮不上大忙。因此主流范式是：先用短序列完成主体预训练，再在继续预训练或最后的几千亿 Token 阶段拉长上下文窗口。

然而，随着序列长度骤增，与位置索引成正比的旋转角度随之剧烈放大，导致远距离 Token 之间的注意力分数衰减过快（Xiong et al., 2023；Rozière et al., 2024）：

```python
θ = position × 1 / (base^(k / (dim / 2)))
```

破解之道，是在拉长上下文的同时调高 RoPE 的基准频率，减缓远距离衰减——代表方法为 **ABF** 与 **YaRN**。

- **RoPE ABF（Adjusted Base Frequency，Xiong et al., 2023）**通过直接增大 RoPE 公式中的基准频率 `base` 来缓解长上下文注意力衰减。调高 `base` 会放慢各维度对随位置变化的旋转速率，从而避免远距 Token 的注意力分数过快塌陷。ABF 既可以单阶段一步拉高，也可以随上下文扩张分多阶段逐步递增。它实现极简，且能以更细粒度排布位置向量，帮助模型区分远距离位置。
- 尽管 ABF 简单有效，但它对所有维度施以统一缩放，在超长上下文下未必最优。**YaRN（Yet another RoPE extensioN，Peng et al., 2023）**则更为精细：它借助分段斜坡/缩放函数，对不同频率分量施加非均匀插值，以适配扩展后的上下文窗口；同时引入动态注意力缩放与注意力 logits 温度修正，在超长窗口下稳住分布。YaRN 非常契合“短训长测（train short, test long）”策略，只需少量继续训练 Token 即可实现稳健外推，甚至可以直接用于纯推理期的免微调外推。

这类调频技术有效遏制了远距注意力衰减，保留了远端 Token 的信息贡献。例如，Qwen3 在将上下文从 4k 扩展到 32k 时，借助 ABF 将 RoPE 基准频率从 10k 提升至 1M，随后再叠加 YaRN 实现 4 倍外推达到 131k。需要指出的是，最优 RoPE 频率并无放之四海而皆准的定值，通常需要在长上下文扩展阶段针对具体模型和评测集多做实验调优。

如今绝大多数主流模型（Llama、Qwen、Gemma 等）均采用 RoPE，它在稠密、MoE 和混合架构以及各种参数规模上都久经考验。

### 混合位置编码方案（NoPE、RNoPE 与 Partial RoPE）

尽管如此，随着模型向超长上下文持续迈进（例如 Qwen 1M、Llama 4），即便是调频后的 RoPE 也开始触及性能天花板。当评测从相对简单的“大海捞针（NIAH）”升级到 **RULER** 和 **HELMET** 等更严苛的长上下文基准时，单纯调高 RoPE 频率逐渐力不从心，催生出新一代位置编码思路。

我们在本节开头曾指出，Transformer 需要位置信息来感知词序——但近期研究挑战了这一前提：显式位置编码真的不可或缺吗？

**NoPE（No Positional Embedding，Kazemnejad et al., 2023）**在训练 Transformer 时彻底移除所有显式位置编码，转而依靠因果掩码（causal mask）与注意力机制隐式学习位置关系。论文表明，NoPE 的长度泛化能力显著优于 ALiBi 和 RoPE——既然不存在会在超长序列下越界的显式位置函数，NoPE 天然能平滑处理更长上下文。但在工程实践中，纯 NoPE 模型在短上下文推理与知识密集型任务上往往弱于 RoPE（Yang et al., 2025，RNoPE 论文）。这说明显式位置编码虽然束缚了长度外推，却在训练窗口内提供了颇有价值的归纳偏置。

权衡两者利弊，Yang et al. (2025) 提出了混合方案 **RNoPE**：在模型层间交替排布 RoPE 层与 NoPE 层。RoPE 层提供显式局部位置感与近因偏置，NoPE 层则专注打通超长距离的信息检索。这一设计近期已被 Llama 4、Command A 以及 SmolLM3 采纳。

<div markdown="1" class="announce">
**📍 命名约定**

为行文简洁，下文将直接把交替使用 RoPE 与 NoPE 的混合架构（RNoPE）简称为 **NoPE**（在长上下文模型讨论中，社区也常常如此简称）。
</div>

#### 消融实验：NoPE 在短上下文文档上追平纯 RoPE

我们来实测混合 NoPE 策略。实验对比三组 1B 配置：
1. 纯 RoPE 基线；
2. 混合 NoPE 变体（每 4 层移除 1 层的 RoPE 位置编码）；
3. **NoPE + 文档掩码**组合配置，用于排查两项技术叠加是否存在负向交互。

核心问题是：我们能否在不牺牲短上下文性能的前提下，提前为长上下文打下更好的基础？

{% embed embeds/e17_d3-line-chart.html 450 位置编码消融实验：纯 RoPE、NoPE（每 4 层无位置编码）与 NoPE + Document Masking 的训练 Loss 曲线对比 %}

{% embed embeds/e18_d3-six-line-charts.html 560 位置编码消融实验：纯 RoPE、NoPE 与 NoPE + Document Masking 在六项下游基准上的得分曲线 %}

Loss 曲线与下游评测表明，三种配置在短上下文上难分伯仲——说明 NoPE 既守住了短上下文实力，又为后续长上下文扩展留足了潜力。据此，SmolLM3 正式采纳了 **NoPE + 文档掩码**组合。

另一条互补思路是仅对隐藏维度的**一部分**施加 RoPE。与 RNoPE 按整层交替不同，**部分旋转位置编码（Partial RoPE）**在**同一层内部**混合 RoPE 与 NoPE。GLM-4.5 与 MiniMax-01 等新锐模型采用了此方案（早在 GPT-J 中就曾出现过）。此外，所有采用 MLA 注意力的模型也都必选 Partial RoPE，因为这是保障 MLA 推理成本可控的先决条件。

<div markdown="1" class="algorithm">
**🔧 技术解析：为什么 MLA 必须搭配 Partial RoPE？**

MLA 之所以在推理时极其高效，核心依赖于**投影矩阵吸收（projection absorption）**技巧：它不存储每个注意力头的独立 Key 向量 $k_i^{(h)}$，而是仅缓存一个共享的小型潜在向量 $c_i = x_i W_c \in \mathbb{R}^{d_c}$，并在计算注意力分数时把 Query 投影与 Key 解压矩阵提前合并。设 $q_t^{(h)} = x_t W_q^{(h)}$、$k_i^{(h)} = c_i E^{(h)}$，定义吸收后的合并矩阵 $U^{(h)} = W_q^{(h)} E^{(h)}$，则注意力分数可改写为：

$$
s_{t,i}^{(h)} \;=\; \frac{1}{\sqrt{d_k}}\,\big(q_t^{(h)}\big)^\top k_i^{(h)} \;=\; \frac{1}{\sqrt{d_k}}\,\big(x_t U^{(h)}\big)^\top c_i
$$

于是只需用 $\tilde{q}_t^{(h)} = x_t U^{(h)} \in \mathbb{R}^{d_c}$ 直接与极小的缓存向量 $c_i$ 做内积，完全无需解压或缓存各头的 $k_i^{(h)}$。

但全维度 RoPE 会破坏这种矩阵结合律——因为它在两个投影矩阵之间插入了一个依赖相对位置 $(t-i)$ 的旋转矩阵 $R_{t-i}$：

$$
s_{t,i}^{(h)} \;=\; \frac{1}{\sqrt{d_k}}\,\big(x_t W_q^{(h)}\big)^\top \underbrace{R_{t-i}}_{\text{依赖 } t-i}\,\big(c_i E^{(h)}\big)
$$

由于 $R_{t-i}$ 夹在中间，无法再将 $W_q^{(h)}$ 与 $E^{(h)}$ 静态合并为固定矩阵 $U^{(h)}$。**Partial RoPE** 巧妙化解了这一矛盾：将每个头的维度拆分为 $d_k = d_{\text{nope}} + d_{\text{rope}}$，主体部分 $d_{\text{nope}}$ 不做旋转、照常执行矩阵吸收 $(x_t U_{\text{nope}}^{(h)})^\top c_i$，仅在一小段独立维度 $d_{\text{rope}}$ 上施加 RoPE。
</div>

### 限制长上下文的注意力范围

至此，我们探讨了围绕位置信息的长上下文解法：启用 RoPE、禁用位置编码（NoPE）、按层交替（RNoPE）、按维度切分（Partial RoPE）以及调频外推（ABF、YaRN）。这些方法本质上都在调整“位置如何编码”。除此之外，还有一条互补路径：**直接限制哪些 Token 之间允许互相注意**。

为了理解这一思路，不妨设想一个在 8-Token 序列上预训练的模型，推理时要处理 16 个 Token（超出训练长度）。位置 8–15 对位置编码而言属于分布外（OOD）。与 RoPE ABF 调频不同，注意力范围约束方法策略性地收窄每个 Token 的可见域，在遍历完整长序列的同时，让所有相对距离始终落在模型熟悉的训练区间内，顺带削减计算与显存开销。

下图对比了在 8-Token 预训练窗口下处理 16-Token 序列的五种策略：

{% embed embeds/e19_position-masking.html 450 在预训练窗口为 8 时处理 16-Token 序列的五种注意力范围与位置掩码策略对比 %}

- **分块注意力（Chunked Attention）**：将长序列切分为固定大小的块，Token 只能在所属块内部互相注意。上例中 16 个 Token 被切分为两个 8-Token 块（0–7 与 8–15），后一块完全看不到前一块，块边界处注意力彻底重置。Llama 4 在 3/4 的 RoPE 解码层中采用了 8,192 长度的分块注意力，同时依靠其余 1/4 的 NoPE 层维系全局上下文访问。这种做法大幅压缩了单层 KV Cache，但跨块信息阻断可能对部分长上下文任务造成一定制约。
- **滑动窗口注意力（Sliding Window Attention, SWA）**：由 Mistral 7B（Jiang et al., 2023；Child et al., 2019）发扬光大，基于“最近邻 Token 最相关”的局部性直觉。它不设硬性块边界，而是让每个 Token 仅关注最近的 $N$ 个 Token。如上图所示，每个 Token 最多回看 8 个位置：Token 15 可见位置 8–15，Token 10 可见位置 3–10，窗口沿序列平滑滑动，避免了分块带来的人为断层。Gemma 3 则采取交替排布 SWA 与全注意力的混合策略，与 RNoPE 异曲同工。
- **双块注意力（Dual Chunk Attention, DCA，An et al., 2024）**：一种免训练（training-free）方法，在分块基础上恢复了跨块信息流。上例中块大小设为 $s=4$，将 16 个 Token 划分为 4 个块（主对角线上呈 4×4 方块）。DCA 融合了三种机制：
  1. **块内注意力（Intra-chunk）**：同一块内按正常相对位置计算注意力（对角线区域）；
  2. **块间注意力（Inter-chunk）**：Query 统一使用位置索引 $c-1=7$ 访问先前块，使相对位置上限锁定在 7 以内；
  3. **相邻块局部注意力（Successive chunk）**：配合局部窗口 $w=3$ 保持相邻块交界处的局部连续性。

  这使得所有相对位置始终落在训练分布（0–7）之内，同时跨块过渡自然平滑。凭借 DCA，Qwen2.5 等模型无需在百万长度语料上继续预训练，就能在推理期支持高达 100 万 Token 的超长窗口。

<div markdown="1" class="announce">
**📊 注意力汇聚（Attention Sinks）**

在长上下文 Transformer 中，会出现一个颇具意思的现象：即便序列开头的最初几个 Token 语义上毫无重要性，模型也会向它们分配异常高昂的注意力权重。这些初始 Token 充当了稳定 Softmax 分布的“汇聚点（sink）”，承接多余的注意力质量（[Xiao et al., 2024](https://arxiv.org/abs/2309.17453)）。

这一发现带来了一个极其实用的工程推论：当上下文超出缓存上限时，只需在滑动窗口之外额外常驻保留序列最开头几个 Token 的 KV Cache，模型即可在不微调的情况下处理长得多的序列而不崩溃。

现代架构对 Attention Sinks 的实现各有巧思：原始论文建议在预训练时插入专用占位符 Token 充当显式汇聚点；而近期如 gpt-oss 等模型，则将其实现为**每个注意力头独立学习的一组偏置 logits（learned per-head bias logits）**，直接附加在注意力分数末尾，无需改动输入分词序列即可达成同等稳态效果。

有趣的是，gpt-oss 还在注意力层本身保留了偏置项（bias units）——这是自 GPT-2 以来极为罕见的设计。虽然在常规注意力运算中偏置常被视为冗余（[Dehghani et al.](https://arxiv.org/pdf/2302.08626) 的实验表明其对测试 Loss 几乎无影响），但在这里它恰好胜任了实现 Attention Sinks 的特化职责。归根结底，无论是特殊 Token、可学习偏置还是每头独立 logit，Attention Sinks 都在超长上下文场景下充当了稳定的分布“锚点”。
</div>

至此，我们已经拆解完注意力机制的全部核心维度：权衡显存与算力的多头配置（MHA、GQA、MLA）、赋予序列秩序的位置编码（RoPE、NoPE 及其变体）、以及让长上下文切实可控的范围约束技术（SWA、Chunked、DCA 与 Attention Sinks），同时也检验了词嵌入配置。这些组件共同决定了模型如何感知与表征序列。

但选对架构只是成功了一半——即便设计精良的模型，在大规模训练中依然可能遭遇训练不稳定。接下来，我们来看看稳住训练曲线的实用架构技巧。

## 提升训练稳定性（Improving Stability）

现在，我们直面大语言模型预训练中最令人头疼的顽疾之一：**训练不稳定性**。它常表现为 Loss 尖刺（loss spikes）或训练 Loss 突然跳升，且随着模型规模增大愈发频繁。

关于不同类型尖刺的成因与排障（包括浮点精度、优化器与学习率），我们将在[《预训练马拉松》](../training-marathon/)中深入剖析；不过，也有若干简洁有效的架构级与正则化手段能从源头压低不稳定风险。本节重点考察近期大规模训练（如 OLMo 2 与 Qwen3）广泛采用的三项技术：**Z-loss**、**移除词嵌入层的权重衰减**，以及 **QK-norm**。

### Z-loss

**Z-loss**（PaLM，Chowdhery et al., 2022）通过在目标函数中叠加惩罚项，防止最终输出 logits 的数值无限膨胀。它约束 Softmax 分母 $Z = \sum_i e^{z_i}$ 始终维持在合理量级附近，从而守护大规模训练的数值稳定性：

$$
\mathcal{L}_{\text{z-loss}} = \lambda \cdot \log^2(Z)
$$

在我们的 1B 消融模型上，加入 Z-loss 既没有损害训练 Loss，也没有影响下游评测表现。不过 SmolLM3 最终未启用 Z-loss，原因很务实：在我们正式启动训练时，框架里的 Z-loss 实现仍存在尚未优化掉的额外计算开销。

{% embed embeds/e20_d3-line-chart.html 450 Z-loss 消融实验：启用与关闭 Z-loss 的训练 Loss 曲线对比 %}

{% embed embeds/e21_d3-six-line-charts.html 560 Z-loss 消融实验：启用与关闭 Z-loss 在六项下游基准上的得分曲线 %}

### 移除词嵌入层的权重衰减（Weight Decay）

权重衰减（weight decay）通常作为正则项施加于全部模型参数，但 OLMo 2 团队发现：**将词嵌入层排除在权重衰减之外，能明显改善训练稳定性**。其背后的数学机制在于：权重衰减会导致词嵌入向量的范数在训练过程中逐步萎缩；而 LayerNorm 的雅可比矩阵（Jacobian）与输入向量范数成反比，嵌入范数过小会放大早期层的反向传播梯度，诱发梯度爆炸与 Loss 尖刺（Takase et al., 2025）。

我们设计了三组对照实验：
1. 标准全局权重衰减基线；
2. 仅移除词嵌入层权重衰减的变体；
3. **全家桶组合配置（无词嵌入权重衰减 + NoPE + 文档掩码）**，以验证最终选定的所有架构改动叠加后不存在意外的负交互。

如下方曲线所示，三组配置的 Loss 与下游评测得分几乎完全重合。因此，SmolLM3 顺理成章地将这三项改进一并纳入最终训练配方：

{% embed embeds/e22_d3-line-chart.html 450 词嵌入权重衰减与组合消融实验：基线、移除 Embedding Weight Decay 及全套改动组合的训练 Loss 曲线 %}

{% embed embeds/e23_d3-six-line-charts.html 560 词嵌入权重衰减与组合消融实验：三组配置在六项下游基准上的评测曲线 %}

### QK-norm

**QK-norm**（Dehghani et al., 2023）在计算注意力点积之前，先对 Query 和 Key 向量各自做一次归一化（LayerNorm / RMSNorm），防止注意力 logits 增长过大，现已被众多前沿大模型用作稳定器。

然而，RNoPE 论文（Yang et al., 2025）发现 **QK-norm 会损害长上下文任务性能**。其机理分析揭示：施加 QK-norm 后，分配到关键目标 Token（“针”）上的注意力权重下降，而分配到无关背景上下文的权重上升——因为归一化抹平了 Query 与 Key 的向量幅值信息，使注意力 logits 的数值差距被压缩。基于这一长上下文顾虑（外加 3B 小规模模型本身面临的数值失稳风险远低于百亿/千亿级巨兽），我们在 SmolLM3 中放弃了 QK-norm。

### 其他架构细节考量

除上述核心组件外，还有几项常见架构配置值得补充说明，以求完整：

- **参数初始化**：现代模型通常采用截断正态分布初始化（均值 0，标准差 0.02 或 0.006），或采用 **μP（Maximal Update Parametrization，Yang et al., 2022）** 等随宽度自适应的初始化与学习率缩放方案（如 Cohere Command A）。这也完全可以作为单独的消融议题。
- **激活函数**：**SwiGLU** 已成为现代 LLM 前馈层的事实标准，全面取代了早期的 ReLU 和 GELU（少数例外如 Gemma 2 采用 GeGLU，NVIDIA Nemotron 系列采用 $\text{ReLU}^2$）。
- **深度与宽度权衡**：尽管总参数量主导模型容量，参数在深度（层数）与宽度（隐藏维度）之间的分配同样塑造模型特性。Petty et al. (2024) 发现，在收益饱和之前，更深更窄的模型在语言建模与组合泛化任务上优于同等参数量、更宽更浅的模型；MobileLLM 在十亿参数以下规模的消融中也印证了“深而窄（deep and thin）”策略的优势。相对地，更宽的模型凭借更高的层内并行度往往具备更低的推理延迟。当代主流架构对此各有侧重（详见 Sebastian Raschka 的 [LLM 架构对比](https://sebastianraschka.com/blog/2025/the-big-llm-architecture-comparison.html)）。

至此，稠密 Transformer 架构中所有值得打磨的核心模块已悉数讲清。不过近年来，另一类着眼于全局结构的架构范式强势崛起——**混合专家（MoE）**与**混合架构（Hybrid）**。接下来让我们先走进稀疏世界：MoE。

## 走向稀疏：混合专家模型（MoE）

混合专家（Mixture of Experts, MoE）的直觉很朴素：预测每一个 Token 并不需要动用整个模型的全部参数，就像人类大脑处理不同任务时只激活对应功能区（视觉皮层或运动皮层）一样。对 LLM 而言，做翻译任务时并不必唤醒专攻代码语法的权重。只要路由足够精准，推理和训练阶段每步只需执行全模型的一小部分，即可节省海量算力。

从技术层面看，MoE 的目标非常纯粹：**在不增加每个 Token 实际“激活参数量（active parameters）”的前提下，大幅扩充总参数量（total parameters）**。粗略来说，总参数量决定模型的知识与表达上限，而激活参数量决定训练成本与推理速度。正因如此，当今绝大多数前沿旗舰模型（DeepSeek-V3、Kimi K2，以及闭源的 Gemini、Grok 等）纷纷拥抱 MoE 架构。下方来自 Ling 1.5 论文的图表直观对比了 MoE 与稠密模型的缩放律：

![Ling 1.5 论文中 MoE 与稠密模型的缩放律对比：在同等计算量下，MoE 持续获得更低的训练与验证 Loss。](/assets/images/image_2931384e-bcac-80c4-ab02-f22c53e6fdee.png)

如果这是你初次接触 MoE，不必发怵，它的核心机制并不复杂。对比标准稠密 Transformer 与 MoE Transformer 的结构差异（图示由 [Sebastian Raschka](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/07_moe) 绘制）：

![标准稠密 Transformer 块与 MoE Transformer 块对比：将单个前馈网络（MLP）替换为多个专家 MLP，并前置一个可学习的路由器（Router）为每个 Token 选择少数专家执行。](/assets/images/image_2931384e-bcac-8062-bc11-d1ee3706d996.png)

在 MoE 中，我们将标准 Transformer 里的单个多层感知机（MLP）替换为一组并行的 MLP（即“专家”），并在前面加装一个可学习的**路由器（Router）**。面对每个输入 Token，路由器仅挑选其中一小部分专家参与前向与反向计算。总参数量与激活参数量的分野正源于此：模型整体挂载着众多专家，但单个 Token 只唤醒寥寥数个。

设计一个 MoE 层必须回答两大核心问题：
- **专家形态与稀疏度**：是造很多小专家，还是少数大专家？每个 Token 激活几个专家、总共设多少专家（即稀疏度与 top-$k$）？是否需要若干始终激活的“通用共享专家”？
- **利用率与专业化**：如何路由才能让所有专家雨露均沾（避免算力空转），同时又鼓励专家分化出领域专长？工程上这是一个极其关键的**负载均衡（load balancing）**问题，直接决定训练与推理效率。

此处我们先聚焦单一目标：**在给定固定算力预算下，如何配置 MoE 参数以最小化 Loss？**（这与纯粹的系统吞吐/延迟优化属于不同维度，后文会再讨论系统约束。）

本节分析主要遵循蚂蚁集团的 MoE 缩放律论文（Tian et al., 2025），并沿用他们提出的**效率杠杆（Efficiency Leverage, EL）**指标。简单来说，EL 衡量的是：**稠密模型需要消耗多少倍的计算量（FLOPs），才能追平某个 MoE 架构达到的同等 Loss**。EL 越高，说明该 MoE 设计相对稠密训练的算力回报率越高。

{% embed embeds/e24_efficiency-leverage.html 450 效率杠杆（Efficiency Leverage, EL）概念交互图解：衡量 MoE 相对稠密模型在同等 Loss 下的 FLOPs 节省倍数 %}

下面我们逐一拆解影响效率杠杆的四大核心旋钮：稀疏度、粒度、共享专家与负载均衡。

### 稀疏度与激活比（Sparsity / Activation Ratio）

> **核心结论（TL;DR）**：更高稀疏度 → 更高 FLOPs 效率 → 超高稀疏度下收益递减 → 最优甜点取决于你的算力预算。

想要找到最优 MoE 配置，先看两个极端便知端倪：如果每步激活全部专家，就退化成了所有参数全时运转的稠密模型；反之，如果激活参数极少（极端到每 Token 只激活 1 个参数），模型连最窄的子任务都无法胜任。显然，最优解落在中间地带。我们先定义一对互为倒数的关键指标——**激活比（activation ratio）**与**稀疏度（sparsity）**：

$$
\text{activation ratio} \;=\; \frac{\#\text{activated experts}}{\#\text{total experts}}
$$

$$
\text{sparsity} \;=\; \frac{\#\text{total experts}}{\#\text{activated experts}} \;=\; \frac{1}{\text{activation ratio}}
$$

从纯算力视角看，计算开销几乎完全由激活参数量主导。只要固定激活专家的数量与尺寸，不断扩充专家总数，每步的训练/推理 FLOPs 基本不变，模型总容量却水涨船高——只要训练 Token 足够充分，模型效果通常就会持续提升。

综观近期 MoE 论文，可以提炼出一条清晰的经验规律：**在固定激活专家数和单专家规模的前提下，增加总专家数（即提高稀疏度）能稳定降低 Loss，但当稀疏度极高时边际收益逐渐放缓**。以下两张实证曲线印证了这一趋势：
- **Kimi K2 曲线**：同时呈现了稀疏度越高 Loss 越低、以及高稀疏区收益渐趋平缓的双重效应；
- **蚂蚁集团曲线**：得出相同结论，并进一步揭示——**总算力预算越大，高稀疏度 MoE 获得的增益越显著**。

![Kimi K2 论文稀疏度扩展曲线：固定激活参数下提升专家稀疏度可显著降低验证 Loss，但随着稀疏度升高边际收益逐步收敛。](/assets/images/Capture_decran_2025-10-20_a_13_25_47_2921384e-bcac-8087-83e5-fa7a40c1f342.png)

![蚂蚁集团 MoE 缩放律论文：不同稀疏度 MoE 随计算预算增长的效率杠杆（EL）变化曲线，高稀疏度在大算力区间优势进一步扩大。](/assets/images/Capture_decran_2025-10-20_a_13_26_08_2921384e-bcac-80b5-ac36-fb73d6374208.png)

下表统计了近年来代表性开源 MoE 模型的稀疏度演进：

| 模型 | 总专家数 | 每 Token 激活专家数（含共享） | 稀疏度（Sparsity） |
| --- | --- | --- | --- |
| Mixtral-8×7B | 8 | 2 | 4.0 |
| Grok-1 | 8 | 2 | 4.0 |
| Grok-2 | 8 | 2 | 4.0 |
| OLMoE-1B-7B-0924 | 64 | 8 | 8.0 |
| gpt-oss-20b | 32 | 4 | 8.0 |
| Step-3 | 48 路由 + 1 共享 = 49 | 3 路由 + 1 共享 = 4 | 12.25 |
| GLM-4.5-Air | 128 路由 + 1 共享 = 129 | 8 路由 + 1 共享 = 9 | 14.3 |
| Qwen3-30B-A3B | 128 | 8 | 16.0 |
| Qwen3-235B-A22B | 128 | 8 | 16.0 |
| GLM-4.5 | 160 路由 + 1 共享 = 161 | 8 路由 + 1 共享 = 9 | 17.8 |
| DeepSeek-V2 | 160 路由 + 2 共享 = 162 | 6 路由 + 2 共享 = 8 | 20.25 |
| DeepSeek-V3 | 256 路由 + 1 共享 = 257 | 8 路由 + 1 共享 = 9 | 28.6 |
| gpt-oss-120b | 128 | 4 | 32.0 |
| Kimi K2 | 384 路由 + 1 共享 = 385 | 8 路由 + 1 共享 = 9 | 42.8 |
| Qwen3-Next-80B-A3B-Instruct | 512 路由 + 1 共享 = 513 | 10 激活路由 + 1 共享 = 11 | 46.6 |

行业趋势一目了然：**MoE 模型正变得越来越稀疏**。话虽如此，落地时的最优稀疏度仍受硬件与端到端系统效率掣肘。例如，Step-3 为追求特定集群硬件和通信带宽下的极致推理性价比，有意没有将稀疏度拉满；而 gpt-oss-20b 则因端侧显存约束（未激活的专家同样常驻显存）选择了较低的稀疏度。

### 专家粒度（Granularity）

除了稀疏度，还需确定单个专家的尺寸——蚂蚁集团用**粒度（Granularity, $G$）**来刻画这一维度。由于不同论文的定义略有差异，这里明确采用与后文参考图表一致的公式：

$$
G = \frac{\alpha \cdot d_{\text{model}}}{d_{\text{expert}}}, \quad \alpha = 2 \text{ 或 } 4
$$

在总参数量固定时，$G$ 越大，意味着专家切得越细（单个专家的中间维度 $d_{\text{expert}}$ 越小、专家数量越多）。

在传统稠密模型中，MLP 中间层宽度的经验法则是 $d_{\text{intermediate}} = 4 \cdot d_{\text{model}}$。若取 $\alpha = 4$（如 Krajewski et al., 2024），可以粗略将粒度理解为“需要多少个细粒度专家拼在一起才等价于一个标准稠密 MLP 的宽度”（$4 d_{\text{model}} = G \cdot d_{\text{expert}}$）。当然，这只是启发式理解：现代 MoE 分配的总专家容量往往远超单个稠密 MLP，严格的一一对应已不再成立。蚂蚁集团的论文选用 $\alpha = 2$ 作为归一化约定，下文表格与分析将统一沿用此口径<d-footnote>由于 $G$ 的定义直接依赖于 $d_{\text{model}}$，当不同模型的隐藏层宽度差异较大时，跨模型直接横向比较 $G$ 值需保持审慎。</d-footnote>：

| 模型 | $d_{\text{model}}$ | $d_{\text{expert}}$ | 粒度 $G = 2 d_{\text{model}} / d_{\text{expert}}$ | 发布年份 |
| --- | --- | --- | --- | --- |
| Mixtral-8×7B | 4,096 | 14,336 | 0.571 | 2023 |
| Grok-2 | 8,192 | 16,384 | 1.0 | 2024 |
| gpt-oss-120b | 2,880 | 2,880 | 2.0 | 2025 |
| gpt-oss-20b | 2,880 | 2,880 | 2.0 | 2025 |
| StepFun Step-3 | 7,168 | 5,120 | 2.8 | 2025 |
| OLMoE-1B-7B | 2,048 | 1,024 | 4.0 | 2025 |
| Qwen3-30B-A3B | 2,048 | 768 | 5.3 | 2025 |
| Qwen3-235B-A22B | 4,096 | 1,536 | 5.3 | 2025 |
| GLM-4.5-Air | 4,096 | 1,408 | 5.8 | 2025 |
| DeepSeek-V2 | 5,120 | 1,536 | 6.6 | 2024 |
| GLM-4.5 | 5,120 | 1,536 | 6.6 | 2025 |
| Kimi K2 | 7,168 | 2,048 | 7.0 | 2025 |
| DeepSeek-V3 | 7,168 | 2,048 | 7.0 | 2024 |
| Qwen3-Next-80B-A3B | 2,048 | 512 | 8.0 | 2025 |

下面看蚂蚁集团论文（[arXiv:2507.17702](https://arxiv.org/pdf/2507.17702)）中粒度对效率杠杆的影响曲线：

![蚂蚁集团论文实验结果：不同专家粒度 G 对 MoE 效率杠杆（EL）的影响，G > 2 后有稳定收益但在过高粒度处趋于平缓。](/assets/images/75ae60ff-50be-48e1-aad2-a8fc56120d3d_2921384e-bcac-80c2-984b-d81404e4bb7c.png)

可以看出，粒度并非驱动效率杠杆的首要引擎——把粒度推过 2 确实带来增益，但不是决定 Loss 的主因，且存在明显甜点：超过某一阈值后收益迅速趋平。因此，尽管近两年业界整体明显向更细粒度演进，但粒度是一个需要与稀疏度、系统通信开销协同权衡的调参旋钮，切忌孤立优化。

### 共享专家（Shared Experts）

另一种广受青睐的 MoE 增强技巧是**共享专家（shared experts）**：让每个 Token 都无条件经过一小撮常驻激活的专家。这些共享专家负责吸收语料中最基础、高频复现的通用语言模式，从而解放路由专家，让它们更彻底地分化专攻细分子领域。实践中并不需要太多共享专家，通常设 1 个、至多 2 个即可。随着专家粒度变细（例如从 Qwen3 演进至 Qwen3-Next），共享专家的价值愈发凸显。从蚂蚁集团的实测图来看，共享专家对 EL 的整体提振幅度相对温和；因此一条简单实用的经验法则是：**直接配 1 个共享专家**——这与 DeepSeek-V3、Kimi K2 和 Qwen3-Next 的选择完全吻合，能在不引入额外复杂度的前提下榨取最高性价比。

![蚂蚁集团论文实验结果：共享专家数量对 MoE 效率杠杆（EL）的影响曲线，配置 1 个共享专家往往即可取得较优平衡。](/assets/images/Capture_decran_2025-10-21_a_11_11_38_2931384e-bcac-8008-ad8d-d5ab0c539d3a.png)

共享专家保证所有 Token 都能走通用通道；那么其余路由专家该如何学习分工，既不至于扎堆拥堵到少数热门专家，又不让其余专家沦为摆设？这正是下一节的核心——负载均衡。

### 负载均衡（Load Balancing）

负载均衡是 MoE 架构的命门。一旦失控，前面所有精心设计的架构红利都将付诸东流。不妨设想一个极简的 4 卡分布式训练场景：4 个专家均匀部署在 4 张 GPU 上。如果路由发生坍缩（routing collapse），所有 Token 统统涌向 1 号专家，那么集群 75% 的 GPU 算力瞬间闲置，训练与推理吞吐断崖式暴跌；同时由于其余专家长期得不到梯度更新，模型的有效学习容量也严重缩水。

经典解法是在路由目标中叠加一项**辅助负载均衡损失（auxiliary load-balancing loss）**：

$$
\mathcal{L}_{\text{Bal}} \;=\; \alpha \sum_{i=1}^{N_r} f_i \, P_i
$$

公式简洁却环环相扣：$\alpha$ 是平衡系数，控制惩罚力度；$f_i$ 是实际流量占比（真正被路由到第 $i$ 个专家的 Token 比例）；$P_i$ 是路由概率质量（所有 Token 分配给第 $i$ 个专家的平均 Softmax 概率）。两者缺一不可：$f_i$ 反映真实的离散负载分布，但不可导；$P_i$ 光滑可微，负责把梯度反向传导回路由器参数。

在理想均匀负载下，有 $f_i = P_i = 1 / N_r$。但系数 $\alpha$ 必须精细拿捏：设得太小，不足以遏制路由坍缩；设得太大，模型就会把“追求均匀分流”看得比“降低语言建模主 Loss”还重要，反而拖垮模型质量。

<div markdown="1" class="announce">
**💡 无辅助损失负载均衡（Loss-Free Load Balancing）**

不依赖显式辅助损失也能实现优雅的负载均衡。DeepSeek-V3 引入了一项极简机制：在送入路由决策的亲和度分数上叠加一个可动态调整的偏置项 $b_i$。若某专家负载过重，则将其偏置调低一个微小步长 $\gamma$，降低被选中概率；若长期闲置，则调高 $\gamma$。这套自适应反馈机制完全不干扰主语言模型的梯度方向，却能稳定维持全局负载均衡。
</div>

还有一个极易被忽视的工程魔鬼细节：**统计 $f_i$ 和 $P_i$ 的作用域**——究竟是在每个计算节点/微批次的**局部批次（local micro-batch）**内各自计算，还是跨设备聚合在**全局批次（global batch）**上计算？Qwen 团队的分析（Qiu et al., 2025）揭示：当单个局部批次内的 Token 领域多样性不足时，基于局部统计施加均衡惩罚会迫使同领域 Token 被强行打散到无关专家，同时损害**专家专业化程度**（衡量路由健康度的重要代理指标）与整体模型性能。所谓专家专业化，是指某些专家在特定领域（如数学、代码或特定语种）中被激活的频率显著高于其他领域。局部批次视野过窄会导致路由统计充满噪声与偏差，因此只要通信开销允许，**应尽量使用全局统计量（或至少跨设备聚合）**。值得注意的是，在该论文发表时，包括 Megatron 在内的许多主流框架默认仍采用局部微批次统计。

下方来自 Qwen 团队论文的图表直观对比了微批次统计与全局批次聚合在模型性能与专家专业化上的差异：

![Qwen 团队论文对比：全局批次（Global-batch）与局部微批次（Micro-batch）负载均衡统计对模型 Loss 表现及专家领域专业化程度的影响。](/assets/images/Capture_decran_2025-10-21_a_15_34_27_2931384e-bcac-8066-834b-c485ae8d1fa5.png)

总体而言，MoE 架构消融比稠密模型棘手得多，因为各项超参之间存在强耦合——例如共享专家的增益高度依赖专家粒度。因此务必精心规划受控消融矩阵，避免得出误导性结论。

本文仅覆盖了 MoE 的核心基石，这一领域还有大量前沿议题值得进一步钻研（非穷举清单）：
- 零计算专家（Zero-computation experts）、MoE 层重缩放与训练监控（详见 [LongCat-Flash 论文](https://arxiv.org/abs/2509.01322)）；
- 正交损失负载均衡（如 [ERNIE 4.5](https://github.com/PaddlePaddle/ERNIE)）；
- 训练全程动态调度负载均衡系数；
- MoE 与优化器之间的深度交互，例如：
  - MoE 架构下不同优化器的性能排序是否会洗牌；
  - 如何将 μP 推广到 MoE；
  - 如何针对 MoE 调整学习率（因为每个专家在单步中看到的 Token 数远少于稠密层）；
- 模型最前面保留多少层稠密 Transformer 层。

这些深水区留待充满好奇心的读者继续探索。接下来，我们转向最后一大架构分支：**混合模型（Hybrid Models）**。

## 拓展专题：混合模型（Hybrid Models）

近期的另一大趋势，是在标准稠密或 MoE 架构中融合**状态空间模型（State Space Models, SSMs）**或**线性注意力机制（Linear Attention）**（如 Falcon H1、MiniMax-01）。这类新架构直击 Transformer 在超长上下文下的固有痛点，试图在两极之间走出一条黄金中间路线：循环神经网络（RNN）能以线性复杂度吞吐任意长度序列，但难以充分召回复杂上下文模式；Transformer 上下文检索能力极强，但在超长序列下二次方开销令人望而却步。

已有不少实证研究剖析了纯 SSM 架构的优劣。例如，Waleffe et al. (2024) 系统评估了 Mamba（一种代表性 SSM），发现它在多项基准上表现不俗，却在 MMLU 及若干任务上明显落伍；作者推测瓶颈源于纯 SSM 在上下文学习（in-context learning）与精确召回能力上的短板。将 SSM 模块与稠密或 MoE Transformer 注意力层交错组合，便能兼得二者所长——这正是**混合模型（hybrid models）**的由来。

线性注意力机制的核心魔法，在于**重排矩阵乘法结合顺序**，将注意力的时间复杂度从难以承受的 $O(n^2 d)$ 降至线性。具体如何做到？先回顾标准 Softmax 注意力在推理第 $t$ 步的输出公式：

$$
\mathbf{o}_t \;=\; \sum_{j=1}^{t} \frac{\exp\!\big(\mathbf{q}_t^\top \mathbf{k}_j\big)\,\mathbf{v}_j}{\sum_{l=1}^{t} \exp\!\big(\mathbf{q}_t^\top \mathbf{k}_l\big)}
$$

现在拿掉 Softmax 归一化：

$$
\mathbf{o}_t = \sum_{j=1}^{t} (\mathbf{q}_t^\top \mathbf{k}_j)\,\mathbf{v}_j
$$

利用标量乘法的交换律与矩阵乘法结合律重排求和项：

$$
\sum_{j=1}^{t} (\mathbf{q}_t^\top \mathbf{k}_j)\,\mathbf{v}_j \;=\; \Big(\sum_{j=1}^{t} \mathbf{v}_j \mathbf{k}_j^\top\Big)\,\mathbf{q}_t
$$

定义一个维度固定、随时间步滚动累加的**循环状态矩阵（running state）**：

$$
\mathbf{S}_t \;\triangleq\; \sum_{j=1}^{t} \mathbf{v}_j \mathbf{k}_j^\top \;=\; V_{1:t}^\top K_{1:t} \;\in\; \mathbb{R}^{d \times d}
$$

它拥有极其简洁的增量递推更新式：

$$
\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top
$$

于是第 $t$ 步的输出直接化简为一次矩阵-向量乘法：

$$
\mathbf{o}_t = \mathbf{S}_t \mathbf{q}_t = \mathbf{S}_{t-1} \mathbf{q}_t + \mathbf{v}_t (\mathbf{k}_t^\top \mathbf{q}_t)
$$

为什么一次简单的括号重排威力如此惊人？左侧形式 $\sum_{j \le t} (\mathbf{q}_t^\top \mathbf{k}_j)\mathbf{v}_j$ 意味着每生成一步都要回头扫描全部历史 Token $j$、逐一做点积缩放再累加，单步代价 $O(td)$，生成 $T$ 个 Token 总计 $O(T^2 d)$；而右侧形式只需维护一个固定尺寸的摘要矩阵 $\mathbf{S}_t \in \mathbb{R}^{d \times d}$，每来一个新 Token 仅需一次外积更新（$O(d^2)$）和一次矩阵-向量乘（$O(d^2)$），生成 $T$ 个 Token 总代价仅为 $O(T d^2)$——**用对维度平方的依赖，换掉了对序列长度平方的依赖**！上述推导虽以推理期循环形式展示，在训练期并行计算中同样生效，其矩阵结合律转换甚至只需一行公式：

$$
\underset{n \times n}{(Q K^\top)}\, V \;=\; Q \, \underset{d \times d}{(K^\top V)}
$$

这让注意力摇身一变成了类 RNN 结构。大功告成了吗？还差临门一脚。实践中 Softmax 承担着关键的数值稳定作用，直接拿掉 Softmax 的朴素线性注意力极易发散。为此，研究者提出了一系列带归一化与门控的工程变体。

### Lightning Attention

基于 NormAttention（Qin et al., 2022）用范数归一化替代 Softmax 以稳定注意力幅值的思想，[Lightning Attention](https://arxiv.org/abs/2405.17381) 聚焦硬件友好的高速实现，并引入了几项关键结构改良。两者公式对比如下：

**NormAttention**：

$$
\text{RMSNorm}\big(Q (K^\top V)\big)
$$

**Lightning Attention**：
- **第 1 步：QKV 投影 + SiLU 激活与输出门控**

$$
Q = \text{SiLU}(Q), \quad K = \text{SiLU}(K), \quad V = \text{SiLU}(V), \quad G = \sigma(G)
$$

- **第 2 步：带指数衰减的状态更新**（此处以 $KV_t$ 记作前文的循环状态 $\mathbf{S}_t$，采用行向量写法）

$$
KV_t = \lambda \, KV_{t-1} + k_t^\top v_t
$$

$$
o_t = q_t \, KV_t
$$

- **第 3 步：RMSNorm + 门控输出**

$$
Y = G \odot \text{RMSNorm}(O)
$$

根据 MiniMax-01 的实测报告，融合 Lightning Attention 的混合模型在绝大多数通用基准上都能追平全 Softmax 注意力模型：

{% embed embeds/e25_benchmark-performance.html 450 混合架构（Lightning Attention + Softmax Attention）与纯 Softmax 注意力模型在主流基准评测上的性能对比 %}

更耐人寻味的是，在 NIAH（大海捞针）等长上下文检索任务上，混合架构的表现甚至大幅超越纯 Softmax 注意力——暗示线性层与 Softmax 层之间或许存在某种协同增效。

<div markdown="1" class="announce">
**MiniMax-M2 的反转启示**

出人意料的是，最新发布的 MiniMax-M2 却并未沿用混合或线性注意力架构。据团队[预训练负责人](https://x.com/zpysky1125/status/1983383094607347992)透露：尽管早期 MiniMax-M1 上针对 Lightning Attention 的小规模实验在当时流行的基准（MMLU、BBH、MATH）上看似前景光明，但放大规模后他们发现其在**复杂多跳推理任务上存在明显短板**；此外，强化学习（RL）后训练阶段的数值精度问题与基础设施成熟度也是关键阻碍。他们总结道：在大规模下设计全新架构是一个高度敏感的多变量耦合难题（受数据分布、优化器等因素剧烈牵动），算力试错成本极高。不过他们也坦承：“随着 GPU 算力增速放缓而上下文长度持续攀升，线性与稀疏注意力的优势终将逐步显现。”这番复盘生动揭示了架构消融的复杂性，以及前沿研究与大规模生产落地之间的真实鸿沟。
</div>

接下来，我们将视野拓宽到更多现代线性注意力方案，看看它们如何被统一进同一个数学框架。

### 进阶门控线性注意力（Advanced Linear Attention）

循环神经网络留给我们的宝贵教训是：**必须赋予状态矩阵“适时遗忘历史”的能力**。在公式上，这意味着在历史状态 $\mathbf{S}_{t-1}$ 前引入一个门控矩阵 $\mathbf{G}_t$：

$$
\mathbf{S}_t \;=\; \mathbf{G}_t \odot \mathbf{S}_{t-1} \;+\; \mathbf{v}_t \mathbf{k}_t^\top
$$

几乎所有现代线性注意力与 SSM 变体都具备这一门控结构，差异核心在于 $\mathbf{G}_t$ 的参数化形式。下表引自 [Yang et al. (2024)](https://arxiv.org/abs/2312.06635)，汇总了各大代表架构的门控公式（省略偏置项）：

| 模型 | 门控 $\mathbf{G}_t$ 参数化形式 | 可学习参数 |
| --- | --- | --- |
| Mamba（Gu & Dao, 2023） | $\mathbf{G}_t = \exp\!\big(-(\mathbf{1}^\top \boldsymbol{\alpha}_t) \odot \exp(\mathbf{A})\big), \quad \boldsymbol{\alpha}_t = \text{softplus}(\mathbf{x}_t \mathbf{W}_{\alpha_1} \mathbf{W}_{\alpha_2})$ | $\mathbf{A} \in \mathbb{R}^{d_k \times d_v},\; \mathbf{W}_{\alpha_1} \in \mathbb{R}^{d \times \frac{d}{16}},\; \mathbf{W}_{\alpha_2} \in \mathbb{R}^{\frac{d}{16} \times d_v}$ |
| Mamba-2（Dao & Gu, 2024） | $\mathbf{G}_t = \gamma_t \mathbf{1}^\top \mathbf{1}, \quad \gamma_t = \exp\!\big(-\text{softplus}(\mathbf{x}_t \mathbf{W}_\gamma)\exp(a)\big)$ | $\mathbf{W}_\gamma \in \mathbb{R}^{d \times 1},\; a \in \mathbb{R}$ |
| mLSTM（Beck et al., 2025；Peng et al., 2021） | $\mathbf{G}_t = \gamma_t \mathbf{1}^\top \mathbf{1}, \quad \gamma_t = \sigma(\mathbf{x}_t \mathbf{W}_\gamma)$ | $\mathbf{W}_\gamma \in \mathbb{R}^{d \times 1}$ |
| Gated Retention（Sun et al., 2024） | $\mathbf{G}_t = \gamma_t \mathbf{1}^\top \mathbf{1}, \quad \gamma_t = \sigma(\mathbf{x}_t \mathbf{W}_\gamma)^{\frac{1}{\tau}}$ | $\mathbf{W}_\gamma \in \mathbb{R}^{d \times 1}$ |
| DFW（[Mao, 2022](https://arxiv.org/abs/2210.04243)；[Pramanik et al., 2023](https://arxiv.org/abs/2310.15719)） | $\mathbf{G}_t = \boldsymbol{\alpha}_t^\top \boldsymbol{\beta}_t, \quad \boldsymbol{\alpha}_t = \sigma(\mathbf{x}_t \mathbf{W}_\alpha),\; \boldsymbol{\beta}_t = \sigma(\mathbf{x}_t \mathbf{W}_\beta)$ | $\mathbf{W}_\alpha \in \mathbb{R}^{d \times d_k},\; \mathbf{W}_\beta \in \mathbb{R}^{d \times d_v}$ |
| GateLoop（Katsch, 2024） | $\mathbf{G}_t = \boldsymbol{\alpha}_t^\top \mathbf{1}, \quad \boldsymbol{\alpha}_t = \sigma(\mathbf{x}_t \mathbf{W}_{\alpha_1})\exp(\mathbf{x}_t \mathbf{W}_{\alpha_2}\mathrm{i})$ | $\mathbf{W}_{\alpha_1} \in \mathbb{R}^{d \times d_k},\; \mathbf{W}_{\alpha_2} \in \mathbb{R}^{d \times d_k}$ |
| HGRN-2（Qin et al., 2024） | $\mathbf{G}_t = \boldsymbol{\alpha}_t^\top \mathbf{1}, \quad \boldsymbol{\alpha}_t = \gamma + (1-\gamma)\sigma(\mathbf{x}_t \mathbf{W}_\alpha)$ | $\mathbf{W}_\alpha \in \mathbb{R}^{d \times d_k},\; \gamma \in (0,1)^{d_k}$ |
| RWKV-6（Peng et al., 2024） | $\mathbf{G}_t = \boldsymbol{\alpha}_t^\top \mathbf{1}, \quad \boldsymbol{\alpha}_t = \exp\!\big(-\exp(\mathbf{x}_t \mathbf{W}_\alpha)\big)$ | $\mathbf{W}_\alpha \in \mathbb{R}^{d \times d_k}$ |
| Gated Linear Attention / GLA（[Yang et al., 2024](https://arxiv.org/abs/2312.06635)） | $\mathbf{G}_t = \boldsymbol{\alpha}_t^\top \mathbf{1}, \quad \boldsymbol{\alpha}_t = \sigma(\mathbf{x}_t \mathbf{W}_{\alpha_1} \mathbf{W}_{\alpha_2})^{\frac{1}{\tau}}$ | $\mathbf{W}_{\alpha_1} \in \mathbb{R}^{d \times 16},\; \mathbf{W}_{\alpha_2} \in \mathbb{R}^{16 \times d_k}$ |

其中颇具代表性的 **Mamba-2** 已被 Nemotron-H、Falcon H1 和 Granite-4.0-h 等多款混合模型采纳。不过该领域仍处早期，向超大规模混合模型扩展时潜藏诸多微妙挑战。

尽管 MiniMax-M2 的经历提醒我们小规模收益未必能无损迁移至大规模生产系统，混合架构仍在飞速进化，依然是前沿探索的强有力竞争者。例如，引入门控 DeltaNet 更新机制的 **Qwen3-Next** 报告称其在长上下文推理速度、训练吞吐及标准基准分数上均实现了全面跃升；我们也高度关注 Kimi 下一代可能采用的 [Kimi Delta Attention](https://arxiv.org/abs/2510.26692)。此外，同样不可忽视**稀疏注意力（Sparse Attention）**路线——通过仅对筛选出的局部块或关键查询计算精确注意力来破解长上下文扩展难题，代表工作包括原生稀疏注意力（NSA）、DeepSeek Sparse Attention（DSA）以及 InfLLM v2（MiniCPM4）。

摸清了所有主流架构牌面之后，临门一脚的问题是：面对自己的具体项目，究竟该选哪一种？

## 选稠密还是选 MoE？基础架构决策树

决定采用稠密模型、MoE 还是混合架构，通常取决于三个核心约束：**部署场景、团队技术积累以及项目时间表**。下面我们简明梳理三类架构的利弊，并给出一张可落地的选型决策树。

### 稠密 Transformer（Dense Transformers）

标准的 Decoder-only Transformer 架构，每个 Token 均激活全部参数（数学实现可参考哈佛 NLP 博客[《The Annotated Transformer》](https://nlp.seas.harvard.edu/2018/04/03/attention.html)，直观图解可参考 Jay Alammar 的[《The Illustrated Transformer》](https://jalammar.github.io/illustrated-transformer/)）。

- **优点**：框架生态支持最完善、行为特征摸得最透、训练最稳定、单位参数性价比高。
- **缺点**：计算量随参数规模线性膨胀——70B 模型的单步算力开销约为 3B 模型的 23 倍。

<div markdown="1" class="takeaway">
**✅ 适用建议**：显存受限场景或首次从头训练 LLM 团队的默认首选。
</div>

### 混合专家模型（Mixture of Experts, MoE）

用多个“专家”MLP 替换标准前馈层，通过门控路由器为每个 Token 仅激活其中少数专家，从而以极低单步算力撬动超大模型容量（例如 [Kimi K2](https://huggingface.co/moonshotai/Kimi-K2-Instruct) 总参数高达 1T，每 Token 仅激活 32B）。代价是全部专家权重仍需常驻显存（可视化图解推荐 Maarten Grootendorst 的[《A Visual Guide to Mixture of Experts》](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mixture-of-experts)）。

- **优点**：训练与推理阶段的单位算力性能显著更优。
- **缺点**：显存门槛极高（所有专家必须载入内存），训练复杂度远高于稠密模型；虽然框架支持正在快速补齐，但分布式并行下的专家放置、负载均衡与 All-to-All 集合通信仍极具工程挑战。

<div markdown="1" class="takeaway">
**✅ 适用建议**：显存充裕、希望在固定算力下榨取极限性能时优先选用。
</div>

### 混合模型（Hybrid Models）

将标准 Transformer 与 Mamba 等状态空间模型结合，让部分层以线性复杂度处理序列，打破纯注意力的二次方瓶颈（推荐阅读 Sasha Rush 的[《The Annotated Mamba》](https://srush.github.io/annotated-mamba/hard.html)与 Maarten Grootendorst 的[《A Visual Guide to Mamba and State Space Models》](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mamba-and-state)）<d-footnote>目前也有部分团队在探索文本扩散模型（diffusion models for text），但这类实验性架构尚处于非常早期的阶段，不在本实战指南讨论范围之内。</d-footnote>。

- **优点**：具备更强的超长上下文处理潜力，超长序列推理效率突出。
- **缺点**：成熟度落后于稠密与 MoE 架构，久经验证的开源训练配方更少，训练与推理框架支持有限。

<div markdown="1" class="takeaway">
**✅ 适用建议**：核心诉求是扩展至极长上下文、同时压低标准 Transformer 推理开销时值得考虑。
</div>

做决策时，请先锚定**模型将部署在哪里**，再结合**团队经验**与**项目周期**评估自己能承受多少架构探索风险：

{% embed embeds/e26_model-architecture-decision-flowchart.html 520 基础模型架构选型决策流程图：基于显存约束、团队经验与长上下文目标在稠密、MoE 与混合架构间做出权衡 %}

回到 SmolLM3：我们的目标是打造一款面向端侧部署的强力小模型，项目周期仅有大约三个月，且团队过往主力经验集中在稠密模型训练。这直接排除了 MoE（端侧显存吃紧）和混合架构（探索周期不足，且稠密模型配合 NoPE 与文档掩码已足以稳健支撑 128k 目标上下文）。因此，我们果断选定了 **Llama 风格的稠密架构**。

主干模型架构拍板之后，下一章我们将把目光投向连接原始语料与神经网络的桥梁——分词器（Tokenizer），以及优化器、学习率调度与缩放律。
