<div markdown="1" class="takeaway">
**🎯 本章学习目标（工程视角）**

本精学版对应原书《Designing the Model Architecture》全章，结合 SmolLM3 的 1B/45B 消融实测数据，从 **GPU 显存墙（HBM Bandwidth）**、**Roofline 算术强度**、**FlashAttention `varlen` 内核执行**与**数值梯度动力学**四个系统维度，彻底拆解现代 LLM 的五大架构决策：
1. **Attention 与 KV Cache 压缩**：定量推导 MHA / MQA / GQA / MLA 的 KV Cache 占用与压缩比，理解投影吸收与 Partial RoPE 的硬耦合关系；
2. **Document Masking 与长上下文效率**：解析 Sequence Packing 下的跨文档噪声与 FlashAttention `cu_seqlens` 变长块对角计算；
3. **Embedding Sharing 与小模型参数配比**：量化词表参数占比，理解为何在 1B–3B 规模下优先保深度而非解绑词嵌入；
4. **位置编码与长上下文外推力学**：从复数旋转矩阵推导 RoPE 相对位移不变性、ABF/YaRN 波长外推，以及 RNoPE（3:1 RoPE/NoPE 交替）与 SWA/Chunked/DCA/Attention Sinks；
5. **训练稳定性、MoE 稀疏扩展与 Hybrid 线性注意力**：推导 LayerNorm Jacobian 与 Embedding Weight Decay 失稳机理、Z-loss 与 QK-norm 权衡、MoE 的 Efficiency Leverage / 负载均衡与门控线性注意力统一框架。
</div>

## 架构设计总纲：约束驱动与前沿技术版图

在大模型工程中，架构设计不是在真空里追求单点指标，而是**部署约束 × 算力预算 × 工程周期**联合求解的结果。SmolLM3 锚定了四个核心目标：端侧设备部署、多语言竞争实力、数学与代码能力、以及 128k 稳健长上下文。这直接锁定了 **3B 稠密（Dense）架构**：
- **排除 MoE**：端侧手机/边缘设备受限于 DRAM 容量，MoE 必须将所有未激活专家权重常驻内存，无法满足端侧驻留要求；
- **排除 Hybrid（SSM + Attention）**：研发周期仅约 3 个月，缺乏足够算力与时间去重新摸索混合架构的大规模训练与后训练配方；
- **吸取 SmolLM2 教训**：SmolLM2（135M / 360M / 1.7B，8k 英文）在预训练尾声扩展长上下文时遇到明显阻力，因此 SmolLM3 从 Step 0 就内置 **NoPE（RNoPE）+ Document Masking**，提前扫除长上下文扩展障碍。

下表汇总了当代八个高透明度前沿模型的预训练架构与训练超参版图，方便横向对照各家的工程取舍：

| 模型 | 架构 | 总参数（激活） | 训练 Token | 注意力 | 最终上下文 | 位置编码 | 精度 | Init Std | 优化器 | 峰值 LR | LR 调度 | Warmup | Batch Size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek LLM 7B | Dense | 7B | 2T | GQA | 4k | RoPE | BF16 | 0.006 | AdamW | 4.2×10⁻⁴ | Multi-step | 2k | 9.4M |
| DeepSeek LLM 67B | Dense | 67B | 2T | GQA | 4k | RoPE | BF16 | 0.006 | AdamW | 3.2×10⁻⁴ | Multi-step | 2k | 18.9M |
| DeepSeek-V2 | MoE | 236B (21B) | 8.1T | MLA | 128k | Partial RoPE | - | 0.006 | AdamW | 2.4×10⁻⁴ | Multi-step | 2k | 9.4M→37.7M |
| DeepSeek-V3 | MoE | 671B (37B) | 14.8T | MLA | 128k | Partial RoPE | FP8 | 0.006 | AdamW | 2.2×10⁻⁴ | Multi-step+Cosine | 2k | 12.6M→62.9M |
| MiniMax-01 | MoE+Hybrid | 456B (45.9B) | 11.4T | Linear+GQA | 4M | Partial RoPE | - | Xavier+DeepNorm | AdamW | 2×10⁻⁴ | Multi-step | 500 | 16M→128M |
| Kimi K2 | MoE | 1T (32B) | 15.5T | MLA | 128k | Partial RoPE | BF16 | ~0.006 | MuonClip | 2×10⁻⁴ | WSD | 500 | 67M |
| OLMo 2 7B | Dense | 7B | 5T | MHA | 4k | RoPE | BF16 | 0.02 | AdamW | 3×10⁻⁴ | Cosine | 2k | 4.2M |
| SmolLM3 | Dense | 3B | 11T | GQA | 128k | NoPE (RNoPE) | BF16 | 0.02 | AdamW | 2×10⁻⁴ | WSD | 2k | 2.3M |

<div markdown="1" class="announce">
**📍 本章受控消融实验基准（Ablation Harness）**

本章所有架构消融均在同一受控基准上完成：**1B 基线模型**（Llama 3.2 1B 架构，16 层，32 Q 头 / 8 KV 头，Tied Embeddings），在 FineWeb-Edu + FineMath + Python-Edu 混合语料上训练 **45B Token**。每次仅改动单一架构变量，并同时追踪训练 Loss 与六项下游基准（HellaSwag、MMLU、ARC、PIQA、OpenBookQA、WinoGrande）。全套 Nanotron 配置开源于 [HuggingFaceTB/training-guide-nanotron-configs](https://huggingface.co/datasets/HuggingFaceTB/training-guide-nanotron-configs/tree/main)。
</div>

---

## 注意力机制深度解析：KV Cache 显存公式、GQA 与 MLA 压缩比

在预训练阶段（大 Batch Prefill 形态），FFN 的大型矩阵乘法主导 FLOPs，GPU 处于 **Compute-bound** 区间；但在自回归推理的 **Decode 阶段**，每生成一个新 Token 都要从 HBM 完整读取所有历史 Token 的 Key/Value 缓存与模型权重，此时算术强度极低，系统彻底落入 **Memory-bandwidth-bound（HBM 带宽受限）** 区间。因此，压低 KV Cache 字节数不仅决定单卡能容纳的最大并发 Batch Size 与上下文长度，更直接成比例提升 Decode Token/s 吞吐。

### KV Cache 显存通用公式与压缩比推导

设 batch size 为 $B$、序列长度为 $S$、层数为 $L$、Query 头数为 $n_q$、KV 头数为 $n_{kv}$（令 GQA 分组倍率 $r = n_q / n_{kv}$）、每头维度为 $d_h$、数据类型字节数为 $b$（BF16/FP16 取 $b=2$，FP8 取 $b=1$）。

**1. 标准多头注意力（MHA，$n_{kv} = n_q$）**：

$$
M_{\text{MHA}} = 2 \cdot b \cdot B \cdot S \cdot L \cdot n_q \cdot d_h
$$

代入 BF16（$b=2$）、$B=1$、$S=8192$ 检验原书示例：
- **Llama 3 8B（MHA 设定下 $L=32, n_q=32, d_h=128$）**：$2 \times 2 \times 8192 \times 32 \times 32 \times 128 = 4{,}294{,}967{,}296\text{ B} = 4.0\text{ GiB}$；
- **Llama 3 70B（MHA 设定下 $L=80, n_q=64, d_h=128$）**：$2 \times 2 \times 8192 \times 80 \times 64 \times 128 = 21{,}474{,}836{,}480\text{ B} = 20.0\text{ GiB}$。

如果把上下文拉长到 $S=128\text{k}$（$16\times$），单条请求在 70B MHA 下仅 KV Cache 就会爆到 **320 GiB**，直接撑爆整台 4×80GB H100 节点！

**2. 多查询注意力（MQA，$n_{kv} = 1$）与分组查询注意力（GQA，$n_{kv} = g$）**：

$$
M_{\text{GQA}} = 2 \cdot b \cdot B \cdot S \cdot L \cdot g \cdot d_h, \qquad \text{压缩比 } \rho_{\text{GQA}} = \frac{M_{\text{MHA}}}{M_{\text{GQA}}} = \frac{n_q}{g} = r
$$

当 $g=1$ 即退化为 MQA，压缩比高达 $n_q\times$（如 64×），但单一 KV 头会削弱不同注意力头独立追踪异构语法/语义关系的能力。GQA 取 $g \in \{2, 4, 8\}$（如 Llama 3 8B 取 $g=8, r=4$），在 Decode HBM 搬运量下降 $r$ 倍的同时，基本无损维持多头表达容量。

**3. 多头潜在注意力（MLA，DeepSeek-V2/V3）**：

MLA 跳出了“削减 KV 头数”的思路，改为对每层隐藏状态 $x_t \in \mathbb{R}^{d_{\text{model}}}$ 执行**联合低秩下投影**，仅缓存单个压缩潜向量 $c_t^{KV} \in \mathbb{R}^{d_c}$ 与一个解耦的共享 RoPE 键向量 $k_t^R \in \mathbb{R}^{d_r}$：

$$
M_{\text{MLA}} = b \cdot B \cdot S \cdot L \cdot (d_c + d_r)
$$

注意公式最前面**没有系数 2**——因为 $K$ 和 $V$ 均由同一份 $c_t^{KV}$ 通过各自的上投影矩阵 $W^{UK}, W^{UV}$ 还原。以 DeepSeek-V2/V3 参数为例（$n_q = 128, d_h = 128, d_c = 512 = 4 d_h, d_r = 64 = 0.5 d_h$）：

$$
\text{每 Token 每层缓存标量数} = d_c + d_r = 4.5 \, d_h = 576
$$

横向对比其等效压缩比：
- **相对 MHA（$2 \times 128 \times d_h = 256 \, d_h$）**：压缩比高达 $\rho_{\text{MLA/MHA}} = \frac{256}{4.5} \approx \mathbf{56.9\times}$！
- **等效 GQA KV 头数**：令 $2 \cdot g_{\text{eq}} \cdot d_h = 4.5 \, d_h \implies g_{\text{eq}} = \mathbf{2.25}$。即 MLA 仅用相当于 2.25 个 KV 头的显存，却在训练与推理表达上保留了全部 128 个完整注意力头的低秩重构能力，甚至在评测中超越标准 MHA。

{% embed embeds/e05_attention-mechanisms.html 450 四种主流注意力机制（MHA、GQA、MQA、MLA）的 KV 投影与缓存结构交互图解 %}

| 注意力机制 | 每 Token KV Cache 元素数 | 相对 MHA 压缩比（以 $n_q=32$ 计） | Decode 算术强度增益 | 工程生态与权衡 |
| --- | --- | --- | --- | --- |
| MHA | $2 \cdot n_q \cdot L \cdot d_h$ | $1\times$ | $1\times$ | 显存墙最重，大上下文并发受限 |
| GQA（$g$ 组 KV） | $2 \cdot g \cdot L \cdot d_h$ | $(n_q / g)\times$（如 $4\times$–$8\times$） | $\approx r\times$ | 工业界最稳健默认方案，FlashAttention/vLLM 原生满速 |
| MQA（$g=1$） | $2 \cdot L \cdot d_h$ | $32\times$ | 最高 | KV 容量不足导致质量和收敛明显受损 |
| MLA | $(d_c + d_r) \cdot L = 4.5 \cdot L \cdot d_h$ | $(2 n_q / 4.5)\times$（$n_q=128$ 时 $56.9\times$） | 极高（矩阵吸收后） | 需搭配 Partial RoPE 及专用吸收核（如 FlashMLA） |

### SmolLM3 注意力消融实测分析

由于增减 KV 头会改变 $W_K, W_V$ 参数量（MHA 较 GQA 多出超 100M 参数），团队通过微调层数将所有对比组对齐在 **1.20B–1.24B** 等参区间（16 层基线为 32 Q 头 / 4 KV 头或 8 KV 头；GQA ratio=2 调为 15 层，MHA 调为 14 层）：

| 注意力配置 | Query 头数 | KV 头数 | 层数 | 参数量 | 实验结论 |
| --- | --- | --- | --- | --- | --- |
| MQA | 32 | 1 | 16 | 1.21B | Loss 与下游分数显著落后 |
| GQA (ratio=16) | 32 | 2 | 16 | 1.21B | 仍明显弱于 MHA |
| GQA (ratio=8) | 32 | 4 | 16 | 1.22B | 与 MHA 持平（1B 消融基线） |
| GQA (ratio=4) | 32 | 8 | 16 | 1.24B | 与 MHA 持平（SmolLM3-3B 最终采纳） |
| GQA (ratio=2) | 32 | 16 | 15 | 1.22B | 与 MHA 持平，但 KV Cache 偏大 |
| MHA | 32 | 32 | 14 | 1.20B | 参数效率与推理显存均不如 GQA |

{% embed embeds/e06_d3-line-chart.html 450 注意力消融实验：MHA、MQA 与 GQA（ratio 2/4/8/16）的训练 Loss 曲线对比 %}

{% embed embeds/e07_d3-six-line-charts.html 560 注意力消融实验：MHA、MQA 与不同 GQA 配置在六项下游评测基准上的曲线 %}

**工程决策**：GQA ratio=4（每 4 个 Query 共享 1 个 KV 头）位于质量-显存的帕累托最优前沿；同时在 Tensor Parallelism（TP）切分时，只要 `n_kv_heads >= TP_size`，每张卡都能分到整数个独立 KV 头而无需重复复制 KV 权重，因此 SmolLM3 最终敲定 4 组 GQA。

{% details 自测推导：计算 SmolLM3 风格 3B 模型在 128k 上下文下的 KV Cache 显存 %}
设某 3B 模型采用 $L=36$ 层、$n_q=16$、$d_h=128$、BF16（$b=2$），序列长度 $S=131{,}072$（128k），Batch Size $B=1$：
1. 若采用 **MHA**（$n_{kv}=16$）：
   $$M_{\text{MHA}} = 2 \times 2 \times 131072 \times 36 \times 16 \times 128 \approx 38.65 \text{ GiB}$$
   ——单条请求的 KV Cache 竟然是 3B 模型 BF16 权重（6 GiB）的 **6.4 倍**！
2. 若采用 **GQA ratio=4**（$n_{kv}=4$）：
   $$M_{\text{GQA}} = 38.65 / 4 \approx \mathbf{9.66 \text{ GiB}}$$
   显存占用立降 75%，Decode 阶段 HBM 读取量同步缩减为 1/4。
{% enddetails %}

---

## 文档内掩码（Document Masking）与 FlashAttention `varlen` 机制

### 序列打包（Packing）的跨文档污染问题

预训练语料呈现强烈的短尾分布：FineWeb-Edu、DCLM、FineMath、Python-Edu 以及 Common Crawl/GitHub 中，**超过 80%–90% 的文档短于 2k Token**（仅有 FinePDFs 等 PDF 语料平均长度约为网页的 2 倍）。

{% embed embeds/e08_token-distribution.html 450 主流预训练数据集（FineWeb-Edu、DCLM、FineMath、Python-Edu）的文档长度分布统计 %}

为避免 Padding 浪费算力，Dataloader 将多篇随机文档用 `<EOS>` 拼接成定长序列（如 4k 或 64k）：
```markdown
Sequence 1: [Doc 1 (400 tok) <EOS>] + [Doc 2 (300 tok) <EOS>] + [Doc 3 (1000 tok) <EOS>] + [Doc 4 前半段]
```
如果使用标准下三角因果掩码，Doc 4 的注意力计算不仅白白把大量 $O(S^2)$ 算力浪费在前面 3 篇毫不相干的文档上，还把无关语义噪声混进了 Softmax 分布。**文档内掩码（Intra-Document Masking）**将注意力矩阵限制为沿主对角线排布的**块对角下三角矩阵（Block-Diagonal Causal Mask）**，彻底切断跨 `<EOS>` 的注意力连接：

{% embed embeds/e09_doc-masking.html 450 标准因果掩码 vs 文档内块对角掩码的注意力可见区域交互对比 %}

### FlashAttention `varlen` 内核执行细节与 FLOPs 节省定量分析

在系统工程层面，**绝对不要**通过构造一个 $S \times S$ 的显式布尔 Mask 矩阵来实施文档内掩码——那样不仅要承受 $O(S^2)$ 的显存分配（$S=64\text{k}$ 时单头单样本 Mask 矩阵就会占数 GB），而且 GPU 依然会对被 Mask 掉的零元素执行矩阵乘！

现代训练框架（如 Nanotron 启用 `_use_doc_masking: true` 后）调用的是 **FlashAttention-2/3 的变长核函数 `flash_attn_varlen_func`**：
1. **构造累积长度偏移数组 `cu_seqlens`**：在 CPU/DataLoader 扫描批次中所有 `<EOS>` 位置，得到单调递增的 1D 整型索引数组 `cu_seqlens = [0, L_1, L_1+L_2, ..., S]`，以及单篇文档最大长度 `max_seqlen`；
2. **Thread Block 边界提前剪枝（Block-Level Skipping）**：FlashAttention 将 $Q, K, V$ 切块加载进 SM 的片上 SRAM 执行在线 Softmax Tiling。在 `varlen` 模式下，每个 CUDA Thread Block 在循环遍历 KV 块前，根据 `cu_seqlens` 精确限定只扫描**当前所属文档内部且满足因果序的 KV 块**，对跨文档区域**零加载、零计算**！
3. **RoPE 位置索引重置**：搭配 `position_ids` 在每个 `<EOS>` 后从 `0` 重新计数，保证每篇文档都从位置 0 开始旋转编码，避免短文档无故暴露在大位置索引下。

**FLOPs 节省定量推导**：设序列总长 $S$ 被均分为 $m$ 篇长度为 $L = S/m$ 的文档。标准因果注意力有效计算元素数为 $S^2 / 2$，而文档内块对角注意力有效元素数为：

$$
m \cdot \frac{L^2}{2} = m \cdot \frac{(S/m)^2}{2} = \frac{1}{m} \cdot \frac{S^2}{2}
$$

注意力计算量直接缩减为原来的 **$1/m$**！当我们在长上下文阶段把序列拉长到 $S=64\text{k}$，若其中仍混有大量平均长度 2k 的短文档（$m \approx 32$），`flash_attn_varlen_func` 能将这部分序列的 Attention FLOPs 削减超过 **95%**，带来立竿见影的 MFU 与吞吐飞跃！

### SkyLadder 理论视角与 1B 消融实测

除了 Zhao et al. (2024) 的“去噪”视角和 Llama 3 / ProLong 的长上下文收益外，SkyLadder 论文给出了另一重要发现：预训练早期模型天然偏好较短的有效上下文窗口，而 Intra-Document Masking 将有效上下文长度分布拉向更短区间，即使在没有位置编码的设定下也能降低验证困惑度：

![SkyLadder 论文实证：（a）较短训练上下文获得更低验证困惑度；（b）IntraDoc 优于 Random 与 BM25 聚类打包；（c）无位置编码时同样成立；（d）IntraDoc 有效缩短了实际注意力跨度分布。](/assets/images/image_27c1384e-bcac-807c-807b-fac08be1d884.png)

在 Nanotron 中的开启配置仅需一行：
```diff
model_config:
  _attn_implementation: flash_attention_2
  _fused_rms_norm: true
  _fused_rotary_emb: true
- _use_doc_masking: false
+ _use_doc_masking: true
```

45B 消融结果显示，在 2k/4k 短上下文阶段，开启文档掩码与标准因果掩码的 Loss 与六项下游基准曲线高度重合（PIQA 略有提升），证明其**对短上下文零副作用，却为后续 64k/128k 扩展带来巨大训练加速与质量红利**，因此 SmolLM3 全程默认开启。

{% embed embeds/e10_d3-line-chart.html 450 文档内掩码消融：开启 vs 关闭 Document Masking 的训练 Loss 曲线 %}

{% embed embeds/e11_d3-six-line-charts.html 560 文档内掩码消融：开启 vs 关闭 Document Masking 的六项下游基准曲线 %}

---

## 词嵌入共享（Embedding Sharing）：小模型的参数性价比杠杆

大语言模型的输入词表查表矩阵 $W_{\text{in}} \in \mathbb{R}^{V \times d}$ 与输出语言模型头（LM Head）$W_{\text{out}} \in \mathbb{R}^{d \times V}$ 若独立存储，合计占据 $2 V d$ 个参数。设非嵌入主体参数为 $N_{\text{body}}$，则嵌入层占比为：

$$
\eta_{\text{emb}} = \frac{k \cdot V \cdot d}{N_{\text{body}} + k \cdot V \cdot d}, \quad k = \begin{cases} 1 & \text{Tied（共享）} \\ 2 & \text{Untied（独立）} \end{cases}
$$

对于现代化大词表（例如多语言模型 $V \approx 128\text{k}$）与小模型隐藏维度（$d = 2048$）：
- 单份词嵌入矩阵即占 $128{,}000 \times 2048 \approx \mathbf{262\text{M}}$ 参数；
- 若不共享，两份矩阵合计 **524M**——在 1.5B 模型中吞掉超过 **35%** 的总参数预算！
- 而在 Llama 3.2 8B 中双份嵌入仅占 13%，到 Llama 3.1 70B 中更是跌至 3%，因此大模型通常不共享，而小模型几乎必选共享。

{% embed embeds/e12_embedding-calculator.html 450 交互计算器：调节词表大小、隐藏维度与层数，实时测算 Tied Embeddings 节省的参数占比 %}

{% embed embeds/e13_parameter-comparison.html 450 不同参数规模模型（1B / 8B / 70B）中词嵌入层与 Transformer 主体参数占比对比 %}

### 等参 vs 同层消融实验（1.2B Tied vs 1.2B Untied 12L vs 1.46B Untied 16L）

借鉴 MobileLLM（125M 规模共享省参 11.8% 且精度几乎无损），团队设计了精巧的三组对照：
- **1.2B Tied（16 层，基线）**
- **1.2B Untied（12 层，等参对照）**：为解绑词嵌入牺牲 4 层 Transformer 深度
- **1.46B Untied（16 层，同层上限对照）**：保留 16 层同时多花 260M 参数解绑嵌入

{% embed embeds/e14_d3-line-chart.html 450 词嵌入共享消融：1.2B Tied (16L)、1.2B Untied (12L) 与 1.46B Untied (16L) 训练 Loss 对比 %}

{% embed embeds/e15_d3-six-line-charts.html 560 词嵌入共享消融：三种配置在六项下游评测基准上的曲线对比 %}

<div markdown="1" class="takeaway">
**📌 核心工程结论**

1. **1.2B Tied（16L）几乎完全追平 1.46B Untied（16L）**——省下 18% 总参数（及对应显存与算力），仅 WinoGrande 略有波动；
2. **1.2B Untied（12L）全面落后**——说明在固定参数预算下，**Transformer 计算深度（层数）的边际回报远高于解绑输入/输出词嵌入矩阵**。因此 SmolLM3-3B 坚定启用 `tie_word_embeddings: true`。
</div>

---

## 位置编码与长上下文外推力学：RoPE、ABF/YaRN、RNoPE 与范围掩码

自注意力本身是置换等变的（Permutation-Equivariant），必须通过位置编码打破对称性。从无法外推的绝对位置编码、到通过线性负偏置惩罚距离的 ALiBi，现代 LLM 全面收敛至 **RoPE（旋转位置编码）** 及其长上下文演进家族。

### RoPE 旋转矩阵与相对位移不变性严格推导

对于任意维度 $d_h$（偶数）的 Query 或 Key 向量 $\mathbf{x} \in \mathbb{R}^{d_h}$，RoPE 将其划分为 $d_h/2$ 个二维子空间，第 $k \in \{0, 1, \dots, d_h/2 - 1\}$ 对分量 $(x_{2k}, x_{2k+1})$ 赋予角频率（逆频率）：

$$
\theta_k = \text{base}^{-2k / d_h} = \text{base}^{-k / (d_h/2)}
$$

在位置 $m$ 处，对第 $k$ 个二维子空间施加旋转角 $m\theta_k$ 的正交旋转矩阵 $\mathbf{R}_k(m)$：

$$
\mathbf{R}_k(m) = \begin{pmatrix} \cos(m\theta_k) & -\sin(m\theta_k) \\ \sin(m\theta_k) & \cos(m\theta_k) \end{pmatrix}
$$

整体旋转矩阵 $\mathbf{R}_{\Theta, m} = \text{diag}\big(\mathbf{R}_0(m), \mathbf{R}_1(m), \dots, \mathbf{R}_{d_h/2 - 1}(m)\big)$ 是分块对角正交矩阵，满足正交群的核心代数恒等式：

$$
\mathbf{R}_{\Theta, m}^\top \, \mathbf{R}_{\Theta, n} = \mathbf{R}_{\Theta, n - m}
$$

因此，位置 $m$ 的 Query 与位置 $n$ 的 Key 在施加 RoPE 后的内积严格化简为：

$$
\big(\mathbf{R}_{\Theta, m} \mathbf{q}_m\big)^\top \big(\mathbf{R}_{\Theta, n} \mathbf{k}_n\big) = \mathbf{q}_m^\top \mathbf{R}_{\Theta, m}^\top \mathbf{R}_{\Theta, n} \mathbf{k}_n = \mathbf{q}_m^\top \mathbf{R}_{\Theta, n - m} \mathbf{k}_n
$$

若用复数表示每对维度（$q_m^{(k)} = q_{m,2k} + \mathrm{i}\,q_{m,2k+1}$），则旋转等价于乘以单位复数 $e^{\mathrm{i} m \theta_k}$，内积即为实部求和 $\sum_{k=0}^{d_h/2 - 1} \text{Re}\!\big(q_m^{(k)} \overline{k_n^{(k)}} e^{\mathrm{i}(m-n)\theta_k}\big)$。**可见注意力打分严格只依赖相对位移 $(m-n)$**，同时旋转矩阵正交性保证 $\|\mathbf{R}_{\Theta, m}\mathbf{x}\|_2 = \|\mathbf{x}\|_2$，不会扭曲向量模长。

{% embed embeds/e16_rope-demo.html 450 交互可视化：直观探索不同位置索引与频率基数下 RoPE 的二维平面旋转角度 %}

```python
import math, torch

def apply_rope_simplified(x, pos, dim=64, base=10000):
    rotated = []
    for i in range(0, dim, 2):
        k = i // 2
        inv_freq = 1.0 / (base ** (k / (dim // 2)))
        theta = pos * inv_freq
        cos_t = torch.cos(torch.tensor(theta, dtype=x.dtype, device=x.device))
        sin_t = torch.sin(torch.tensor(theta, dtype=x.dtype, device=x.device))
        x1, x2 = x[i], x[i + 1]
        rotated.extend([x1 * cos_t - x2 * sin_t, x1 * sin_t + x2 * cos_t])
    return torch.stack(rotated)
```

### 长上下文外推瓶颈与 ABF / YaRN 波长缩放原理

每对维度 $k$ 对应的旋转周期（波长）为：

$$
\lambda_k = \frac{2\pi}{\theta_k} = 2\pi \cdot \text{base}^{2k / d_h}
$$

- **高频维度（小 $k$）**：$\lambda_k \ll L_{\text{train}}$，在训练窗口内早已完整旋转过很多圈，负责编码**局部精细相对距离**；
- **低频维度（大 $k$）**：$\lambda_k \gtrsim L_{\text{train}}$，在训练期间只转过不到一圈，负责编码**全局/长距趋势**。

当推理序列长度 $L_{\text{test}} \gg L_{\text{train}}$ 时，低频维度的旋转角首次踏入训练未见过的相位区间（OOD），导致远距离注意力分数剧烈衰减或振荡。两种主流调频外推方法对比如下：

1. **RoPE ABF（Adjusted Base Frequency）**：直接大幅提高 `base`（例如 Qwen3 扩展 4k→32k 时将 `base` 从 $10^4$ 提至 $10^6$），拉长所有维度的波长，压低旋转角增速。实现最简，通常配合几百亿 Token 的继续预训练效果极佳。
2. **YaRN（Yet another RoPE extensioN）**：依据各维度的旋转圈数 $r(k) = L_{\text{train}} / \lambda_k$ 执行 **NTK-by-parts 分段缩放**：
   - 高频维度（$r(k) > \beta$）：**不做插值**，保住局部位置分辨率；
   - 低频维度（$r(k) < \alpha$）：**完全按缩放倍率 $s = L_{\text{test}} / L_{\text{train}}$ 线性插值**，拉回训练相位分布内；
   - 中频过渡带：按线性斜坡平滑过渡；
   - 同时对注意力 logits 乘以温度修正系数 $t^{-1} \approx (0.1 \ln s + 1)^2$（等价于缩放 Q/K 模长 $\sqrt{1/t}$），补偿外推导致的注意力熵漂移。Qwen3 在 ABF 达到 32k 后再叠加 YaRN 实现 4× 外推直达 131k。

### RNoPE（RoPE + NoPE 交替）与 Partial RoPE-MLA 矩阵吸收证明

面对 RULER、HELMET 等超越简单“大海捞针（NIAH）”的高难长上下文检索任务，单纯调频 RoPE 仍会衰减。研究发现：
- **纯 NoPE**：移除所有显式位置编码，仅凭因果掩码隐式建立位置感，长度外推极强，但短上下文知识与推理表现偏弱；
- **RNoPE（文中简称 NoPE）**：每 4 层中设 3 层 RoPE（提供局部近因归纳偏置）+ 1 层 NoPE（提供无距离衰减的全局长距直连检索通道），被 Llama 4、Command A 与 SmolLM3 共同采纳。

SmolLM3 团队在 1B/45B 上对比了 **Pure RoPE**、**NoPE（每 4 层去除 1 层 RoPE）**以及 **NoPE + Document Masking**：

{% embed embeds/e17_d3-line-chart.html 450 位置编码消融：Pure RoPE、NoPE（3:1 交替）与 NoPE + Document Masking 训练 Loss 对比 %}

{% embed embeds/e18_d3-six-line-charts.html 560 位置编码消融：三组配置在六项短上下文下游基准上的得分曲线 %}

结果显示三者短上下文表现完全持平——意味着 SmolLM3 **零成本白嫖了 NoPE 的长上下文检索潜力**。

<div markdown="1" class="algorithm">
**🔧 矩阵代数推导：为何 MLA 必须强制采用 Partial RoPE（而非全维 RoPE）？**

在 MLA 中，历史 Token $i$ 仅缓存低维潜向量 $c_i = x_i W_c \in \mathbb{R}^{d_c}$，第 $h$ 个头的 Query 为 $q_t^{(h)} = x_t W_q^{(h)}$，解压 Key 为 $k_i^{(h)} = c_i E^{(h)}$。

- **无 RoPE（可静态吸收）**：利用矩阵乘法结合律，把 $W_q^{(h)}$ 与 $(E^{(h)})^\top$ 离线融合为固定矩阵 $U^{(h)} = W_q^{(h)} (E^{(h)})^\top$：
  $$s_{t,i}^{(h)} = \frac{1}{\sqrt{d_k}} (x_t W_q^{(h)}) (c_i E^{(h)})^\top = \frac{1}{\sqrt{d_k}} \big(x_t U^{(h)}\big) c_i^\top$$
  推理时无需在显存里物化各头的完整 Key $k_i^{(h)}$，直接拿投影后的 $\tilde{q}_t^{(h)} \in \mathbb{R}^{d_c}$ 扫读压缩缓存 $c_i$ 即可！
- **全维 RoPE（结合律失效）**：若对完整维度施加 RoPE，两个投影矩阵间被插入了依赖相对距离 $(t-i)$ 的旋转矩阵 $R_{t-i}$：
  $$s_{t,i}^{(h)} = \frac{1}{\sqrt{d_k}} (x_t W_q^{(h)}) \underbrace{R_{t-i}}_{\text{随 } t-i \text{ 动态变化}} (c_i E^{(h)})^\top$$
  $W_q^{(h)}$ 与 $E^{(h)}$ 被 $R_{t-i}$ 隔断无法离线合并，被迫在推理时重新解压全部 KV 头，MLA 的显存与带宽红利瞬间归零！
- **Partial RoPE（解耦破局）**：将头维度拆分为 $d_k = d_{\text{nope}} + d_{\text{rope}}$。主体维度 $d_{\text{nope}}$ 不施旋转、完整执行矩阵吸收；仅在极小独立分支 $d_{\text{rope}} = 0.5 d_h$ 上施加 RoPE 并额外缓存一小段共享的 $k_i^R$。这就是 DeepSeek-V2/V3 与 Kimi K2 均采用 **MLA + Partial RoPE** 的根本数学原因。
</div>

### 限制注意力范围的工程模式与 Attention Sinks

除调频和混合位置编码外，另一互补思路是**约束注意力可见范围**，使所有相对位置始终落在训练窗口内，同时降低计算与 KV Cache 占用：

{% embed embeds/e19_position-masking.html 450 五种长上下文注意力范围与位置掩码策略交互对比（训练窗口 8 → 推理长度 16） %}

| 策略 | 注意力模式 | KV Cache 上限 | 跨窗口信息流 | 代表模型 |
| --- | --- | --- | --- | --- |
| **Chunked Attention** | 切分固定块，块内可见、块边界清零 | 限单块大小（如 8k） | 无（依赖交替 NoPE 层跨块） | Llama 4（3/4 RoPE 层） |
| **Sliding Window (SWA)** | 每 Token 仅看最近 $N$ 个 Token | 固定环形缓冲 $O(N)$ | 靠多层堆叠线性扩大感受野 | Mistral 7B、Gemma 3（交替全注意） |
| **Dual Chunk Attention (DCA)** | 块内正常 + 块间固定相对上限 + 相邻局部窗口 | 全量（推理免训练外推） | 完整跨块连续过渡 | Qwen2.5（免训外推 1M） |
| **Attention Sinks** | 滑动窗口 + 常驻最开头 $k$ 个汇聚 Token（或可学习头偏置 logits） | $O(N + k)$ | 稳定 Softmax 归一化锚点 | StreamingLLM、gpt-oss |

---

## 训练稳定性工程：Z-loss、Embedding 权重衰减与 QK-norm

大规模预训练中的 Loss Spike 往往源于激活/logits 数值漂移或梯度范数骤增。本章结合 1B 消融实测，剖析三项最常用的架构级稳定器：

### 1. Z-loss：约束输出 Softmax 配分函数

在交叉熵损失上叠加 $\mathcal{L}_{\text{z-loss}} = \lambda \cdot \log^2 Z$（其中 $Z = \sum_{v=1}^{V} e^{z_v}$）。由于交叉熵对 logits 整体平移不变（$z_v \leftarrow z_v + c$ 交叉熵不变），在 BF16 混合精度下 logits 容易向极大值漂移引发指数溢出。对 $z_v$ 求导可得：

$$
\frac{\partial \mathcal{L}_{\text{z-loss}}}{\partial z_v} = 2\lambda \cdot \log(Z) \cdot p_v
$$

该梯度以柔和的二次势阱将 $\log Z$ 拉回 0 附近。1B 消融表明 Z-loss 对模型质量完全无损；SmolLM3 最终未开启仅是因为开训前尚未优化掉框架中 Z-loss 的额外算子开销。

{% embed embeds/e20_d3-line-chart.html 450 Z-loss 消融实验：开启与关闭 Z-loss 的训练 Loss 曲线对比 %}

{% embed embeds/e21_d3-six-line-charts.html 560 Z-loss 消融实验：开启与关闭 Z-loss 的六项下游评测基准曲线 %}

### 2. 移除 Embedding 权重衰减：LayerNorm Jacobian $1/\|x\|$ 放大机理

OLMo 2 与 Takase et al. (2025) 揭示了一条极其隐蔽的失稳通路：
- 对于 RMSNorm / LayerNorm 算子 $y = \frac{x}{\|x\|_2 / \sqrt{d}} \odot \gamma$，其输出对输入 $x$ 的 Jacobian 矩阵范数与输入向量的 $L_2$ 范数成反比：

$$
\left\|\frac{\partial \text{RMSNorm}(x)}{\partial x}\right\| \propto \frac{1}{\|x\|_2}
$$

- 在长周期训练中，低频词的词嵌入行向量鲜少收到任务梯度，却在每一步都被全局 Weight Decay 持续收缩，导致 $\|x_{\text{emb}}\|_2$ 不断变小；
- 一旦这些词被采样命中，反向传播穿过第一层 Norm 时梯度会被 $1/\|x_{\text{emb}}\|_2$ 剧烈放大，成为引爆底层梯度激增与 Loss Spike 的导火索！

**工程解药**：在优化器参数分组中，将 `word_embeddings` 排除在 `weight_decay` 之外。团队验证了单独移除词嵌入权重衰减，以及 **无词嵌入权重衰减 + NoPE + Document Masking 全家桶组合**，结果与基线 Loss/评测完全吻合，安全进入 SmolLM3 正式配方：

{% embed embeds/e22_d3-line-chart.html 450 稳定性与组合消融：基线、无 Embedding Weight Decay 及全套改动组合的训练 Loss 对比 %}

{% embed embeds/e23_d3-six-line-charts.html 560 稳定性与组合消融：三组配置在六项下游评测基准上的曲线对比 %}

### 3. QK-norm 与其他架构细节权衡

- **QK-norm 陷阱**：在点积前对 $Q, K$ 施加 RMSNorm 虽能封顶注意力 logits 防止千亿模型炸梯，但 RNoPE 论文指出它会抹除向量模长信息，压缩注意力分布的尖锐度，从而**稀释长上下文检索中对“目标针（needle）”的注意力质量**。鉴于 SmolLM3 仅 3B 且长上下文是核心目标，故放弃 QK-norm。
- **初始化与激活函数**：主流使用截断正态初始化（$\sigma = 0.02$ 或 $0.006$）或宽度无关缩放的 **μP**（如 Command A）；FFN 激活函数几乎全面统一为 **SwiGLU**（极少数如 Gemma 2 用 GeGLU，Nemotron 用 $\text{ReLU}^2$）。
- **深度 vs 宽度（Depth vs Width）**：等参条件下，“深而窄”（Petty et al., 2024；MobileLLM）在语言建模和组合泛化上占优（直到深度饱和）；而“宽而浅”拥有更高的 GEMM 矩阵维度与单步 SM 并行度，Decode 延迟更低。端侧小模型需根据 NPU/GPU 并行特征精细权衡。

---

## MoE 稀疏架构系统工程：效率杠杆、粒度、共享专家与负载均衡

混合专家（MoE）的核心架构诉求是**解耦模型容量（总参数 $N_{\text{total}}$）与单 Token 计算开销（激活参数 $N_{\text{active}}$）**，让模型在同等 FLOPs 预算下取得远超稠密模型的验证 Loss（如下方 Ling 1.5 缩放律与架构图所示）：

![Ling 1.5 论文中 MoE 与稠密模型的缩放律对比：同等计算预算下 MoE 拥有显著更优的 Loss 边界。](/assets/images/image_2931384e-bcac-80c4-ab02-f22c53e6fdee.png)

![稠密 Transformer 与 MoE Transformer 结构对比（Sebastian Raschka 绘）：单 MLP 替换为多专家 MLP + 可学习路由器。](/assets/images/image_2931384e-bcac-8062-bc11-d1ee3706d996.png)

### 效率杠杆（Efficiency Leverage, EL）与稀疏度扩展规律

蚂蚁集团 MoE 缩放律论文定义了核心评估指标 **Efficiency Leverage（EL）**：在达到相同验证 Loss 时，稠密模型所需训练 FLOPs 与 MoE 模型所需 FLOPs 之比（$\text{EL} = C_{\text{dense}} / C_{\text{MoE}}$）。

{% embed embeds/e24_efficiency-leverage.html 450 效率杠杆（Efficiency Leverage, EL）交互可视化：定量理解 MoE 相对稠密训练的算力倍增效应 %}

定义互为倒数的**激活比**与**稀疏度**：

$$
\text{Activation Ratio} = \frac{K_{\text{active}}}{E_{\text{total}}}, \qquad \text{Sparsity} = \frac{E_{\text{total}}}{K_{\text{active}}}
$$

Kimi K2 与蚂蚁集团的两组大规模实证揭示了三条硬规律：
1. **固定激活参数时，提升稀疏度稳定降低 Loss**（因知识容量增大而单步 FLOPs 不变）；
2. **超高稀疏度区存在边际收益递减**；
3. **总训练算力越大，高稀疏度 MoE 的 EL 优势扩张得越明显**（大规模训练必须喂够 Token 才能让所有稀疏专家充分收敛）。

![Kimi K2 稀疏度扩展曲线：提升稀疏度持续降低验证 Loss，但高稀疏区间边际收益逐步收敛。](/assets/images/Capture_decran_2025-10-20_a_13_25_47_2921384e-bcac-8087-83e5-fa7a40c1f342.png)

![蚂蚁集团 MoE 缩放律曲线：随总计算量提升，更高稀疏度的 MoE 展现出更强劲的效率杠杆（EL）爬升斜率。](/assets/images/Capture_decran_2025-10-20_a_13_26_08_2921384e-bcac-80b5-ac36-fb73d6374208.png)

观察行业演进，稀疏度正从早期 Mixtral-8×7B / Grok 的 **4.0**，一路攀升至 DeepSeek-V3 的 **28.6**、Kimi K2 的 **42.8** 与 Qwen3-Next 的 **46.6**：

| 代表模型 | 总专家数（含共享） | 激活专家数（含共享） | 稀疏度 | $d_{\text{model}}$ | $d_{\text{expert}}$ | 粒度 $G = 2d_{\text{model}}/d_{\text{expert}}$ |
| --- | --- | --- | --- | --- | --- | --- |
| Mixtral-8×7B | 8 | 2 | 4.0 | 4,096 | 14,336 | 0.571 |
| Grok-2 | 8 | 2 | 4.0 | 8,192 | 16,384 | 1.0 |
| gpt-oss-20b / 120b | 32 / 128 | 4 / 4 | 8.0 / 32.0 | 2,880 | 2,880 | 2.0 |
| StepFun Step-3 | 48+1=49 | 3+1=4 | 12.25 | 7,168 | 5,120 | 2.8 |
| OLMoE-1B-7B | 64 | 8 | 8.0 | 2,048 | 1,024 | 4.0 |
| Qwen3-30B-A3B / 235B | 128 | 8 | 16.0 | 2,048 / 4,096 | 768 / 1,536 | 5.3 |
| GLM-4.5-Air / GLM-4.5 | 129 / 161 | 9 / 9 | 14.3 / 17.8 | 4,096 / 5,120 | 1,408 / 1,536 | 5.8 / 6.6 |
| DeepSeek-V2 | 160+2=162 | 6+2=8 | 20.25 | 5,120 | 1,536 | 6.6 |
| DeepSeek-V3 | 256+1=257 | 8+1=9 | 28.6 | 7,168 | 2,048 | 7.0 |
| Kimi K2 | 384+1=385 | 8+1=9 | 42.8 | 7,168 | 2,048 | 7.0 |
| Qwen3-Next-80B-A3B | 512+1=513 | 10+1=11 | 46.6 | 2,048 | 512 | 8.0 |

### 专家粒度（Granularity）与共享专家（Shared Experts）

细粒度切分（增大 $G = \frac{\alpha d_{\text{model}}}{d_{\text{expert}}}$，此处取 $\alpha=2$）令每个 Token 能够组合更灵活的微型子网络；但从系统硬件看，专家切得过细会降低每个 Grouped-GEMM 的矩阵维度、增大 Expert Parallelism（EP）的 **All-to-All 通信碎片化开销**。蚂蚁集团实验表明：$G > 2$ 带来正向 EL 收益，但过高处趋于平缓，并非唯一主导项；同时配备 **1 个共享专家**即可吸收高频公共特征、释放路由专家的专业化空间（如 DeepSeek-V3、Kimi K2、Qwen3-Next 的统一实践）：

![蚂蚁集团实验：专家粒度 G 对 MoE 效率杠杆（EL）的影响曲线。](/assets/images/75ae60ff-50be-48e1-aad2-a8fc56120d3d_2921384e-bcac-80c2-984b-d81404e4bb7c.png)

![蚂蚁集团实验：共享专家数量对效率杠杆（EL）的影响，通常 1 个共享专家性价比最高。](/assets/images/Capture_decran_2025-10-21_a_11_11_38_2931384e-bcac-8008-ad8d-d5ab0c539d3a.png)

### 负载均衡动力学：辅助损失 vs 无损偏置 vs 全局批次统计

在 Expert Parallelism（EP）分布式集群中，若路由发生坍缩（所有 Token 拥堵在少数专家所在 GPU 上），不仅产生严重的 **Straggler 木桶效应**令其余 GPU 空转等待，还会令大量专家权重失活。

1. **传统辅助损失**：$\mathcal{L}_{\text{Bal}} = \alpha \sum_{i=1}^{N_r} f_i P_i$。由于 $f_i$（实际分配比例）离散不可微，借助可微的路由平均概率 $P_i$ 将均衡梯度回传给门控网络。理想均衡时 $f_i = P_i = 1/N_r$，最小值 $\alpha / N_r$。痛点在于 $\alpha$ 的梯度与主交叉熵梯度直接博弈。
2. **DeepSeek-V3 无辅助损失均衡（Auxiliary-Loss-Free）**：在 Top-$k$ 路由选路阶段给每个专家加上独立动态偏置 $b_i$（不参与最终加权融合，仅影响选路）；每步按专家过载/欠载符号以步长 $\gamma$ 增减 $b_i$，实现“零主 Loss 梯度干扰”的动态负载均衡。
3. **魔鬼细节——全局批次 vs 微批次统计**：Qwen 团队（Qiu et al., 2025）证明，若在 Token 多样性不足的局部 Micro-batch 内强行做负载均衡，会逼迫本应聚集在同一专业专家上的同领域文本被强行拆散，显著破坏**专家专业化程度**并拉高 Loss。工程上务必改为**跨设备 Global-batch 聚合统计 $f_i, P_i$**：

![Qwen 团队对比：Global-batch 聚合统计相比 Micro-batch 局部统计显著提升了专家领域专业化程度与整体模型性能。](/assets/images/Capture_decran_2025-10-21_a_15_34_27_2931384e-bcac-8066-834b-c485ae8d1fa5.png)

此外，MoE 前沿仍包含零计算专家（LongCat-Flash）、正交损失均衡（ERNIE 4.5）、负载均衡系数调度、MoE 专属学习率/μP 适配以及前置稠密层数量等高阶工程议题。

---

## 混合架构与门控线性注意力（Hybrid & Linear Attention）

纯 Transformer 的二次方注意力复杂度 $O(T^2 d)$ 与线性膨胀的 KV Cache，推动了 **SSM（Mamba / Mamba-2）+ Attention** 与 **Linear Attention + Softmax Attention** 等混合架构的兴起（如 Falcon H1、Nemotron-H、MiniMax-01、Qwen3-Next）。

### 矩阵结合律重排：从 $O(T^2 d)$ 降维至 $O(T d^2)$

去掉标准注意力中的 Softmax 归一化后，推理第 $t$ 步的输出可借助矩阵结合律重写为**固定尺寸循环状态（Recurrent State）**：

$$
\mathbf{o}_t = \sum_{j=1}^{t} (\mathbf{q}_t^\top \mathbf{k}_j)\mathbf{v}_j = \underbrace{\Big(\sum_{j=1}^{t} \mathbf{v}_j \mathbf{k}_j^\top\Big)}_{\mathbf{S}_t \in \mathbb{R}^{d \times d}} \mathbf{q}_t
$$

递推更新与输出仅需两次 $O(d^2)$ 运算：

$$
\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top, \qquad \mathbf{o}_t = \mathbf{S}_t \mathbf{q}_t
$$

在训练并行形态下，即等价于一次结合律转换：

$$
\underset{n \times n}{(Q K^\top)} V \;=\; Q \underset{d \times d}{(K^\top V)}
$$

**系统维度对比**：
- **Softmax 注意力**：每步 Decode 需读取不断增长的 $O(T d)$ KV Cache，总生成计算 $O(T^2 d)$；
- **线性注意力**：每步 Decode 仅维护常数大小 $O(d^2)$ 的状态矩阵 $\mathbf{S}_t$（与序列长度 $T$ 无关！），总生成计算 $O(T d^2)$。当上下文长度 $T \gg d$（例如 $T=10^6, d=128$）时，理论上具有数量级吞吐优势。

### Lightning Attention 与 MiniMax-M2 生产复盘

由于去掉 Softmax 会导致数值幅值失控，**NormAttention** 引入 $\text{RMSNorm}(Q(K^\top V))$ 稳幅；**Lightning Attention** 进一步引入 SiLU 激活、静态衰减因子 $\lambda$ 与输出门控 $G = \sigma(G)$：

$$
Q=\text{SiLU}(Q),\; K=\text{SiLU}(K),\; V=\text{SiLU}(V), \qquad KV_t = \lambda KV_{t-1} + k_t^\top v_t, \qquad Y = G \odot \text{RMSNorm}(O)
$$

MiniMax-01 的混合架构在通用基准上追平全 Softmax，且在 NIAH 长上下文检索上表现突出：

{% embed embeds/e25_benchmark-performance.html 450 Lightning Attention 混合架构与纯 Softmax 注意力模型在多项评测基准上的对比 %}

<div markdown="1" class="announce">
**⚠️ 大规模生产落地警示（MiniMax-M2 复盘）**

MiniMax-M2 最终回归了全 Softmax 架构，其预训练负责人复盘了三大生产卡点：
1. **小规模消融的“规模陷阱”**：Lightning Attention 在 MMLU/BBH/MATH 等旧基准的小模型实验表现良好，但放大后在**复杂多跳推理任务**上暴露出明显容量短板（固定尺寸状态 $\mathbf{S}_t$ 的信息压缩上限所致）；
2. **RL 后训练数值精度脆弱**：线性循环状态在长轨迹强化学习阶段对低精度数值误差极为敏感；
3. **生态与耦合复杂度**：新架构对优化器、数据分布及算子基础设施高度敏感，试错算力代价高昂。
</div>

### 门控线性注意力统一框架：$\mathbf{S}_t = \mathbf{G}_t \odot \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$

为了克服无衰减状态矩阵容易“内存写满溢出”的缺陷，现代线性注意力与 SSM 全面引入了**数据依赖的遗忘门控 $\mathbf{G}_t$**，下表统一了九大代表架构的门控参数化形式（Yang et al., 2024）：

| 模型 | 门控矩阵 $\mathbf{G}_t$ 参数化形式 | 可学习参数规模 |
| --- | --- | --- |
| Mamba | $\mathbf{G}_t = \exp\!\big(-(\mathbf{1}^\top \boldsymbol{\alpha}_t) \odot \exp(\mathbf{A})\big),\; \boldsymbol{\alpha}_t = \text{softplus}(\mathbf{x}_t \mathbf{W}_{\alpha_1} \mathbf{W}_{\alpha_2})$ | $\mathbf{A} \in \mathbb{R}^{d_k \times d_v},\; \mathbf{W}_{\alpha_1} \in \mathbb{R}^{d \times \frac{d}{16}},\; \mathbf{W}_{\alpha_2} \in \mathbb{R}^{\frac{d}{16} \times d_v}$ |
| Mamba-2 | $\mathbf{G}_t = \gamma_t \mathbf{1}^\top \mathbf{1},\; \gamma_t = \exp\!\big(-\text{softplus}(\mathbf{x}_t \mathbf{W}_\gamma)\exp(a)\big)$ | $\mathbf{W}_\gamma \in \mathbb{R}^{d \times 1},\; a \in \mathbb{R}$ |
| mLSTM | $\mathbf{G}_t = \gamma_t \mathbf{1}^\top \mathbf{1},\; \gamma_t = \sigma(\mathbf{x}_t \mathbf{W}_\gamma)$ | $\mathbf{W}_\gamma \in \mathbb{R}^{d \times 1}$ |
| Gated Retention | $\mathbf{G}_t = \gamma_t \mathbf{1}^\top \mathbf{1},\; \gamma_t = \sigma(\mathbf{x}_t \mathbf{W}_\gamma)^{\frac{1}{\tau}}$ | $\mathbf{W}_\gamma \in \mathbb{R}^{d \times 1}$ |
| DFW | $\mathbf{G}_t = \boldsymbol{\alpha}_t^\top \boldsymbol{\beta}_t,\; \boldsymbol{\alpha}_t = \sigma(\mathbf{x}_t \mathbf{W}_\alpha),\; \boldsymbol{\beta}_t = \sigma(\mathbf{x}_t \mathbf{W}_\beta)$ | $\mathbf{W}_\alpha \in \mathbb{R}^{d \times d_k},\; \mathbf{W}_\beta \in \mathbb{R}^{d \times d_v}$ |
| GateLoop | $\mathbf{G}_t = \boldsymbol{\alpha}_t^\top \mathbf{1},\; \boldsymbol{\alpha}_t = \sigma(\mathbf{x}_t \mathbf{W}_{\alpha_1})\exp(\mathbf{x}_t \mathbf{W}_{\alpha_2}\mathrm{i})$ | $\mathbf{W}_{\alpha_1}, \mathbf{W}_{\alpha_2} \in \mathbb{R}^{d \times d_k}$ |
| HGRN-2 | $\mathbf{G}_t = \boldsymbol{\alpha}_t^\top \mathbf{1},\; \boldsymbol{\alpha}_t = \gamma + (1-\gamma)\sigma(\mathbf{x}_t \mathbf{W}_\alpha)$ | $\mathbf{W}_\alpha \in \mathbb{R}^{d \times d_k},\; \gamma \in (0,1)^{d_k}$ |
| RWKV-6 | $\mathbf{G}_t = \boldsymbol{\alpha}_t^\top \mathbf{1},\; \boldsymbol{\alpha}_t = \exp\!\big(-\exp(\mathbf{x}_t \mathbf{W}_\alpha)\big)$ | $\mathbf{W}_\alpha \in \mathbb{R}^{d \times d_k}$ |
| GLA | $\mathbf{G}_t = \boldsymbol{\alpha}_t^\top \mathbf{1},\; \boldsymbol{\alpha}_t = \sigma(\mathbf{x}_t \mathbf{W}_{\alpha_1} \mathbf{W}_{\alpha_2})^{\frac{1}{\tau}}$ | $\mathbf{W}_{\alpha_1} \in \mathbb{R}^{d \times 16},\; \mathbf{W}_{\alpha_2} \in \mathbb{R}^{16 \times d_k}$ |

同时，**Delta Rule 升级路线**（Qwen3-Next 的 Gated DeltaNet、Kimi Delta Attention）以及**块级稀疏注意力路线**（NSA、DeepSeek Sparse Attention、InfLLM v2）正成为突破超长上下文瓶颈的两大前沿引擎。

---

## 基础架构选型决策树与 SmolLM3 最终拍板

将前述所有架构消融收束为一张可执行的工程选型清单：

| 维度 | Dense Transformer | MoE | Hybrid（SSM / Linear + Attn） |
| --- | --- | --- | --- |
| **算力效率（Perf/FLOP）** | 基线 | **最优**（高 EL） | 超长上下文最优 |
| **显存占用** | **最低**（适合端侧/小卡） | 极高（所有专家常驻） | 中低（常量循环状态） |
| **分布式工程难度** | 低（DP/TP/PP 成熟） | 高（EP、All-to-All、负载均衡） | 中高（专用核与混合并行） |
| **长上下文成熟度** | 成熟（GQA/MLA + RNoPE + ABF/YaRN） | 成熟（同左） | 潜力最大但多跳推理/RL 待打磨 |
| **推荐场景** | 显存受限、端侧部署、短周期、首次自训 | 集群显存充裕、追求极限训练/推理性价比 | 百万级超长窗口刚需、具备底层内核研发团队 |

{% embed embeds/e26_model-architecture-decision-flowchart.html 520 基础架构工程选型决策流程图：从部署显存约束、团队经验与长上下文目标出发锁定技术路线 %}

<div markdown="1" class="takeaway">
**✅ SmolLM3-3B 最终架构配置清单**

- **主干**：3B 稠密 Llama 风格 Decoder-only Transformer（端侧内存友好、3 个月周期可控）；
- **注意力**：**GQA（ratio=4）**，在保住 MHA 精度的同时将 KV Cache 与 Decode HBM 搬运量压降至 1/4；
- **掩码模式**：全程开启 **Intra-Document Masking**（基于 FlashAttention `varlen`），短上下文零损失、64k/128k 长上下文大幅提速；
- **词嵌入**：**Tied Word Embeddings**，把宝贵参数预算留给 Transformer 深度；
- **位置编码**：**RNoPE（每 4 层去除 1 层 RoPE）**，短上下文持平纯 RoPE、大幅强化长上下文检索外推；
- **稳定器**：**移除词嵌入层 Weight Decay**；放弃 QK-norm（规避长上下文注意力稀释）与 Z-loss（规避未优化算子开销）。
</div>

{% details 本章综合自测题：四道核心系统与架构面试题 %}
1. **为什么在 1B–3B 规模下，把参数从 Untied Embeddings 挪去增加 Transformer 层数能稳定提升性能，而到了 70B 规模大家反而不再共享词嵌入？**
   - 答：因为嵌入层参数 $2Vd$ 随 $d$ 线性增长，而主体参数 $\approx 12 L d^2$ 随 $L d^2$ 增长。在 1B 规模（大词表 $V \approx 128\text{k}$）下，解绑嵌入耗掉 18%–35% 总参数，挤占核心计算深度；到了 70B 规模，双份嵌入仅占 3%，解绑允许输入表征与输出分类头自由特化而不挤占计算层预算。
2. **如果某团队在 MLA 架构里不小心把 Partial RoPE 改成了全维度 RoPE，训练还能跑通吗？推理会发生什么？**
   - 答：训练照常能跑通（因为训练期可以显式解压出各头 $K, V$）；但推理 Decode 阶段由于旋转矩阵 $R_{t-i}$ 阻断了 $W_q^{(h)}$ 与 $E^{(h)}$ 的离线吸收，不得不实时解压并缓存（或重算）所有注意力头的完整 $K$，导致 MLA 最核心的 $56\times$ KV Cache 压缩优势与矩阵吸收加速彻底失效。
3. **在 64k 上下文扩展阶段启用 FlashAttention `varlen` 文档掩码，除了消除跨文档噪声，为何能直接拉高有效吞吐（Tokens/s）？**
   - 答：因为绝大多数网页文档长度远短于 64k。`flash_attn_varlen_func` 根据 `cu_seqlens` 在 SRAM Tiling 层面直接跳过所有跨文档块，将有效 Attention FLOPs 从 $O(S^2)$ 压降为 $O(\sum_j L_j^2)$（若平均拼入 $m$ 篇文档则计算量降至 $1/m$），彻底消除了无效的二次方计算浪费。
4. **为何 Qwen 团队强调 MoE 负载均衡损失 $\mathcal{L}_{\text{Bal}} = \alpha \sum f_i P_i$ 必须使用 Global-batch 统计而非默认 Micro-batch 统计？**
   - 答：单个 Micro-batch 的 Token 数少、领域覆盖极不均匀（例如恰好主要包含代码或某一语种）。局部强行拉平 $f_i$ 会迫使本应由“代码专家”处理的 Token 被硬塞给其他专家，破坏专家专业化分工并抬高验证 Loss；改用跨卡 Global-batch 聚合后，批次内领域分布趋近真实语料分布，既保证设备级负载均衡又允许专家按领域深度特化。
{% enddetails %}
