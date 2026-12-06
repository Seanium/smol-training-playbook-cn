> **本节精学导航**：本部分聚焦大语言模型从“纸面架构”迈向“可收敛、高吞吐训练系统”的四大底层工程支柱——**分词器与词表对齐**、**Embedding 绑定与 SmolLM3 架构定型**、**优化器（AdamW / Muon）显存与几何机制**，以及 **WSD 学习率调度、临界批大小与缩放律（Chinchilla vs. Over-training）**。精学版在完整涵盖原书全部消融图表与结论的基础上，补充了 Tensor Core 维度对齐、混合精度优化器显存账本、Newton-Schulz 正交化、WSD 河谷退火动力学、梯度噪声尺度与拉格朗日缩放律推导，并内嵌交互式 WSD 预算实验室。

<div class="guide-hero-grid">
  <div class="guide-card">
    <div style="font-size:0.78rem;color:var(--primary);font-weight:700;">PILLAR 1 · TOKENIZER</div>
    <div style="font-weight:700;margin:0.2rem 0;">128k 词表与 Fertility 权衡</div>
    <div style="font-size:0.84rem;color:var(--text-muted);">平衡压缩率、KV Cache 节省、Embedding 占比与 GPU 128 对齐。</div>
  </div>
  <div class="guide-card">
    <div style="font-size:0.78rem;color:var(--primary);font-weight:700;">PILLAR 2 · OPTIMIZER</div>
    <div style="font-weight:700;margin:0.2rem 0;">AdamW 16Φ 账本 vs. Muon 正交化</div>
    <div style="font-size:0.84rem;color:var(--text-muted);">解耦权重衰减、矩阵奇异值各向同性步长与大 Batch 容忍度。</div>
  </div>
  <div class="guide-card">
    <div style="font-size:0.78rem;color:var(--primary);font-weight:700;">PILLAR 3 · SCHEDULE & BATCH</div>
    <div style="font-weight:700;margin:0.2rem 0;">WSD 10% 退火与临界批大小</div>
    <div style="font-size:0.84rem;color:var(--text-muted);">河谷退火动力学、平方根 LR 缩放律与 Batch Size Warmup。</div>
  </div>
  <div class="guide-card">
    <div style="font-size:0.78rem;color:var(--primary);font-weight:700;">PILLAR 4 · SCALING LAWS</div>
    <div style="font-weight:700;margin:0.2rem 0;">从 Chinchilla 20× 到 183× 过训练</div>
    <div style="font-size:0.84rem;color:var(--text-muted);">6ND 算力拆解、推理感知总成本优化与 384×H100 预算验算。</div>
  </div>
</div>

---

## 一、分词器（Tokenizer）的系统工程与量化评测

分词器决定了原始字节流如何映射到离散符号空间，它不仅决定语义表征粒度，更直接耦合了**有效上下文长度**、**KV Cache 显存占用**、**Embedding/LM Head 计算占比**以及**算术/代码归纳偏置**。设计或选型前必须先锁定三个边界条件：目标覆盖语种、核心专业领域（数学/代码）以及目标训练数据配比。<d-footnote>延伸参考：Hugging Face《LLM Evaluation Guidebook》的 <a href="https://github.com/huggingface/evaluation-guidebook/blob/main/contents/general-knowledge/tokenization.md" target="_blank">Tokenization 章节</a>，以及 Andrej Karpathy 的 <a href="https://www.youtube.com/watch?v=zduSFxRajkE" target="_blank">《Let's Build the GPT Tokenizer》</a>。</d-footnote>

### 1.1 词表规模 $V$ 的三角权衡与硬件 128 对齐

词表大小 $V$ 与模型隐藏维度 $h$ 共同决定了输入 Embedding 矩阵 $W_{\text{in}} \in \mathbb{R}^{V \times h}$ 与输出投影头 $W_{\text{out}} \in \mathbb{R}^{h \times V}$ 的参数量与算力开销。Dagan 等（2024）的系统研究表明，增大 $V$ 带来的序列压缩收益呈指数衰减，因此在系统层面构成三方权衡：

| 维度 | 增大词表 $V$ 的收益 | 增大词表 $V$ 的代价 | 工程决策阈值 |
| --- | --- | --- | --- |
| **参数占比** | 无直接收益 | Untied 占 $2Vh$，Tied 占 $Vh$；小模型占比极高 | 英文模型 ~50k；多语言小模型 ~128k + Tied；大模型可至 256k |
| **前向/推理算力** | 序列长度 $L$ 缩短，Attention $O(L^2)$ 与 FFN $O(L)$ 计算量同步下降 | 末层 LM Head 矩阵乘 $B L \times h \times V$ 与 Softmax 归约开销线性上升 | 大模型单 Token FFN 开销远大于 LM Head，更受益于大词表 |
| **显存与 KV Cache** | 相同文本对应更少 Token，线性压缩 KV Cache 与激活显存 | 权重静态显存增加 $2Vh$（FP16 占 $4Vh$ 字节）；Cross-Entropy Logits 张量 $[B, L, V]$ 膨胀 | 长上下文 + 大 Batch 场景下，KV Cache 节省占主导 |
| **GPU 吞吐对齐** | — | 非对齐维度导致 Tensor Core GEMM 出现尾波（Wave Quantization）与非合并访存 | **强制将 $V$ 向上补齐至 128 的整数倍**（如 `50,304`、`128,256`） |

<div markdown="1" class="announce">

**硬件微架构注记：为什么词表必须是 128 的倍数？**

在 NVIDIA Hopper/Ampere GPU 上，cuBLAS/CUTLASS 的 Tensor Core GEMM Kernel（例如 FP16/BF16 的 `mma.sync` 指令）以 128-bit（8 个 BF16 元素）向量化加载全局显存，并按 64/128/256 的 CTA Tile 切分输出维度 $N = V$。若 $V = 50{,}000$（仅能被 16 整除，不能被 64 或 128 整除），矩阵乘将退化到慢速边界处理路径（Predicate Masking）并引发额外的 L2/HBM 缓存行跨界访存。将 $V$ 填充 304 个哑 Token 至 `50,304`（$393 \times 128$），参数仅增 0.6%，即可避免 GEMM 性能断崖（详见 Horace He 的<a href="https://www.thonking.ai/p/what-shapes-do-matrix-multiplications" target="_blank">矩阵形状与 GPU 性能分析</a>）。

</div>

### 1.2 BPE/SentencePiece 覆盖度与跨语言压缩差距

字节对编码（BPE，Sennrich 等，2016）依然是现代 LLM 的主流基线，WordPiece/SentencePiece 次之（直接操作字节流的 Tokenizer-free 架构仍处于研究探索期）。若复用纯英文分词器去处理多语言语料，未登录字符会回退到 UTF-8 字节级拆解（Byte Fallback），造成灾难性的 Token 膨胀。下图直观对比了 GPT-2（50k 纯英文 BPE）与 Gemma 3（262k 多语言 SentencePiece）在英文与阿拉伯文上的切分结果：

{% embed embeds/e27_tokenization-comparison.html 450 图 3-1：GPT-2 纯英文 BPE 与 Gemma 3 多语言 SentencePiece 在英文与阿拉伯文上的切分对比 %}

可以看到，GPT-2 在阿拉伯文上将短短一句切成了上百个字节碎片——这意味着相同的语义在注意力层将消耗数十倍的 $O(L^2)$ 算力与 KV Cache，且模型几乎丧失跨词边界的上下文视野。

### 1.3 量化评测：Fertility、PCW 与数字切分归纳偏置

工程上不能凭直觉肉眼抽查分词器，FineWeb2 确立了两项标准量化指标：

1. **繁殖率（Fertility）**：$\text{Fertility} = \frac{N_{\text{tokens}}}{N_{\text{words}}}$，即平均每个词对应的 Token 数（越低压缩率越高）。
2. **续词比例（Proportion of Continued Words, PCW）**：$\text{PCW} = \frac{|\{w : \text{len}(\text{tok}(w)) \ge 2\}|}{N_{\text{words}}}$，即被切分为 2 个及以上 Token 的词占比（越低越少碎片化）。

为何跨语言评测要基于“词（Word）”而非“字节（Byte）”或“字符（Char）”？因为不同文字的 UTF-8 编码宽度不同（汉字 3 字节 vs. 拉丁字母 1–2 字节），而字符粒度的信息密度跨语种差异悬殊（中文双字词 vs. 德语长复合词）。借助 spaCy/Stanza/DataTrove 的语种词级切分器，才能建立公平的跨语言标尺。核心评测函数如下：

```python
import numpy as np

def compute_tokenizer_metrics(tokenizer, word_tokenizer, text):
    """
    计算分词器的 Fertility（繁殖率）与 PCW（续词比例）。
    """
    words = word_tokenizer.word_tokenize(text)
    tokens = tokenizer.batch_encode_plus(words, add_special_tokens=False)
    tokens_per_word = np.array(list(map(len, tokens["input_ids"])))

    fertility = np.mean(tokens_per_word).item()
    proportion_continued_words = (tokens_per_word >= 2).sum() / len(tokens_per_word)
    return fertility, proportion_continued_words
```

在多语言维基百科（每语种流式采样 100 篇）上运行 FineWeb2 评测套件，可得到 Llama 3、Gemma 3、Mistral Small 与 Qwen3 四款主流分词器的量化分布：

{% embed embeds/e28_tokenizer-comparison.html 450 图 3-2：Llama 3、Gemma 3、Mistral Small 与 Qwen3 分词器在多语言维基百科上的 Fertility 与续词比例（PCW）对比 %}

| 分词器 | 词表规模 $V$ | 优势语种（最低 Fertility） | 相对弱项 | 适用场景判断 |
| --- | --- | --- | --- | --- |
| **Gemma 3** | ~262k | 英（1.41）、法（1.56）、西（1.59）、意（1.70） | 词表极大，小模型 Embedding 过重 | 7B+ 广泛多语言模型 |
| **Llama 3** | ~128k | 欧系六语与代码综合均衡（英 1.48，葡 1.87 领先） | 阿拉伯语（2.35）偏高 | **SmolLM3 3B 最终选型**（128k 完美平衡小模型参数与六语效率） |
| **Qwen3** | ~152k | 中文（1.45，PCW 0.307）断层领先 | 英、法、西略逊于 Llama 3 | 中英双语及亚洲语种优先模型 |
| **Mistral (S)** | ~131k | 阿拉伯语（2.15，PCW 0.660）最佳 | 英（1.59）、中（1.78）落后 | 阿拉伯语/中东语系侧重场景 |

<div markdown="1" class="takeaway">

**数学与代码领域的特殊规则：数字切分（Number Tokenization）**

高压缩率并非在所有领域都是绝对最优解。对于算术推理，现代分词器普遍强制**单数字切分**（如 PaLM、DeepSeek-V2 将 `"123"` 拆成 `["1","2","3"]`）或**限定三位以内数字块**（如 Llama 3 将 1–999 编为独立 Token）。若允许 BPE 自由合并任意长数字（如 `"342792"`），模型将被迫以查表记忆的方式处理海量稀疏数字组合，无法习得十进制逐位进位与对齐运算规则（延伸阅读：<a href="https://huggingface.co/spaces/huggingface/number-tokenization-blog" target="_blank">《From Digits to Decisions》</a>）。

</div>

**复用 vs. 自训练的鸡生蛋解法**：若目标语种与主流分词器高度重合，优先复用经实战检验的现成分词器；若涉及低资源语种或特殊数据分布，则需在与**最终配比一致的语料**上重训分词器。针对“没有分词器怎么跑数据配比消融”的鸡生蛋困境，工程标准流是：先用初始分词器完成数据配比消融 → 按最终配比重新训练分词器 → 小规模复验下游指标与 Fertility 确有增益后再启动主训练。

---

## 二、Embedding 绑定、权重衰减与 SmolLM3 3B 架构定型

### 2.1 Tied vs. Untied Embeddings 的参数与梯度动力学

对于中小规模模型，大词表（$V = 128{,}256$）下的 Embedding 矩阵占用极高。以隐藏维度 $h = 2{,}048$ 的 3B 模型为例：

$$
\text{Params}_{\text{emb, untied}} = 2 \times V \times h = 2 \times 128{,}256 \times 2{,}048 \approx 525.3\text{M} \quad (\approx 17.5\%\text{ 总参数量})
$$

$$
\text{Params}_{\text{emb, tied}} = V \times h = 128{,}256 \times 2{,}048 \approx 262.7\text{M} \quad (\approx 8.8\%\text{ 总参数量})
$$

采用 **Tied Embeddings（输入输出权重共享 $W_{\text{out}} = W_{\text{in}}^\top$）** 直接省出超过 **262M 参数配额**，这些参数可以全部重新分配给深层 Transformer Block（Attention + SwiGLU FFN），显著提升单位参数的表征深度。

但 Tied Embeddings 会引入独特的梯度耦合与范数问题：
- **输入侧稀疏梯度 vs. 输出侧密集梯度**：在输入查表层，一个 Batch 内只有出现过的 Token 对应的行会收到非零梯度；但在输出 LM Head 的 Cross-Entropy 反向传播中，由于 Softmax 分母遍历整个词表，**词表中全部 $V$ 行在每一步都会收到负向推离梯度**（未作为目标的 Token 权重向量被持续推离当前隐状态）。
- **移除 Embedding Weight Decay（OLMo 2 技巧）**：若对 Embedding 施加标准 Weight Decay（如 `0.1`），低频 Token 的向量范数会被持续压缩，与高频 Token 的范数拉大鸿沟，进而导致 Softmax Logits 尺度失衡与训练发散。SmolLM3 消融证实，**将 Embedding 层的 Weight Decay 置为 0** 在无损下游性能的同时，显著降低了 Embedding 范数波动，增强了长程训练稳定性。

### 2.2 SmolLM3 3B 的增量消融链与端侧 Dense 决策

SmolLM3 锚定 **3B 参数**以兼顾手机端部署与强推理/多语言/长上下文能力。之所以坚持 **Dense Transformer** 而非 MoE，除了当时 Nanotron 尚未支持 MoE 之外，核心硬件制约在于**端侧推理是典型的显存容量与带宽受限（Memory-Bound）场景**：稀疏 MoE 虽减少了 FLOPs，但端侧解码仍需将全部专家权重常驻手机 RAM，总内存占用反而远超同激活参数量的稠密模型。

SmolLM3 的最终架构并非一次性堆砌，而是以 SmolLM2 1.7B 为底、以 Qwen2.5-3B 布局在 100B Token 上建立 3B 基线，严格按照**“成熟特性先行 → 前沿改动后置”**的顺序执行增量消融验证：

```text
[3B Baseline (100B tok)]
   ├──► 1. Llama 3.2 Tokenizer (V = 128k，六语 Fertility 与参数占比最优解)
   ├──► 2. Tied Embeddings (节省 ~262M 参数给主干网络)
   ├──► 3. GQA (4 KV Groups，3B×100B 复验追平 MHA，KV Cache 压缩至 1/4)
   ├──► 4. Intra-Document Attention Masking (阻断跨文档注意力，提升长序列吞吐与稳定性)
   ├──► 5. Hybrid NoPE/RoPE (每 4 层 1 层 NoPE，提升长上下文外推且不损短文本)
   ├──► 6. Remove Weight Decay on Embeddings (降低 Embedding 范数，防发散)
   └──► 7. Deep Layout Choice (Qwen2.5-3B vs Llama 3.2-3B vs Falcon3-H1-3B 同 Loss 下选更深网络，押注 Petty et al. 2024 组合泛化红利)
```

<div markdown="1" class="algorithm">

**架构交战法则（工程纪律清单）**

1. **部署目标反推架构**：端侧内存受限选 Dense + GQA + Tied Embeddings；云端高吞吐集群才重点考量 MoE / MLA。
2. **务实与创新平衡**：果断拥抱经大规模验证的刚性收益（GQA、Doc Masking、Hybrid NoPE），克制追逐边缘收益论文。
3. **增量受控消融 + 目标规模复验**：每次只改一个变量，验证通过后合入新基线；小规模结论存在尺度漂移，有条件必须在目标参数量级复验。

</div>

---

## 三、优化器深度剖析：AdamW 显存账本与 Muon 二阶几何

在当前 LLM 预训练格局中，除 Kimi K2、GLM-4.5 等少数前沿模型启用了 **Muon** 外，绝大多数模型仍固守 **AdamW**。这背后并非简单的路径依赖，而是**规模化风险与公平对比成本极高**——正如斯坦福 Marin 团队（Wen 等，2025）指出的，大量声称超越 AdamW 的论文实则是在对比未充分调优的弱 AdamW 基线；更换优化器意味着必须重新支付昂贵的多维超参数网格搜索成本。

### 3.1 混合精度训练的优化器显存账本

对于总参数量为 $\Phi$ 的模型，在主流 BF16 混合精度训练（配合 FP32 Master Weights 防止小梯度更新在 BF16 7-bit 尾数下舍入消失）中，不同优化器的每参数静态显存开销如下：

| 显存组成部分 | 数据精度 | AdamW 占用（Bytes/Param） | Muon（2D 权重）占用（Bytes/Param） | 说明 |
| --- | --- | --- | --- | --- |
| 模型前向权重 | BF16 | $2\Phi$ | $2\Phi$ | 前向/反向矩阵乘输入 |
| 反向梯度缓冲区 | BF16 / FP32 | $2\Phi$（或 $4\Phi$） | $2\Phi$（或 $4\Phi$） | 梯度累积通常在 FP32 中执行 |
| Master Weights | FP32 | $4\Phi$ | $4\Phi$ | 维护高精度权重更新 |
| 一阶动量 $m_t$ / $B_t$ | FP32 | $4\Phi$ | $4\Phi$（可降至 BF16 $2\Phi$） | 历史梯度指数移动平均 |
| 二阶矩估计 $v_t$ | FP32 | $4\Phi$ | **$0$** | Muon 无逐元素二阶矩缓存 |
| **静态状态总计** | — | **$16\Phi$**（FP32 梯度时 $18\Phi$） | **$12\Phi$**（BF16 动量时可低至 $10\Phi$） | 3B 模型 AdamW 静态状态约 **48 GB** |

在分布式数据并行（DP 规模为 $N_d$）下，借助 ZeRO 分片：
- **ZeRO-1（仅切分优化器状态）**：单卡显存降至 $2\Phi + 2\Phi + \frac{12\Phi}{N_d}$（AdamW）；
- **ZeRO-2（切分优化器 + 梯度）**：单卡显存降至 $2\Phi + \frac{14\Phi}{N_d}$；
- **ZeRO-3 / FSDP（全切分）**：单卡静态显存降至 $\frac{16\Phi}{N_d}$。

### 3.2 AdamW：为何必须解耦权重衰减（Decoupled Weight Decay）？

回顾经典“铁三角”配置：$\beta_1 = 0.9$，$\beta_2 = 0.95$，Grad Norm Clipping $= 1.0$，Weight Decay $\lambda = 0.1$（Llama 3 405B 降至 $0.01$）。Llama 1/2/3 与 DeepSeek-V1/V2/V3 几乎原封不动沿用了这组超参。

为什么不能直接在损失函数上加 L2 正则项 $\frac{\lambda}{2}\|\theta\|^2$ 来使用标准 Adam？我们来做一步精确推导：
- 若采用 **L2 正则化的 Adam**，正则项梯度 $\lambda \theta_{t-1}$ 会混入一阶梯度 $g_t^{\text{reg}} = g_t + \lambda \theta_{t-1}$，进而同时进入二阶矩分母 $\sqrt{\hat{v}_t}$：
  $$
  \Delta \theta_t^{\text{Adam+L2}} = -\eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} - \eta \frac{\lambda}{\sqrt{\hat{v}_t} + \epsilon} \theta_{t-1}
  $$
  可见**历史梯度越大的参数（$\hat{v}_t$ 越大），其实际承受的权重衰减系数 $\frac{\lambda}{\sqrt{\hat{v}_t}}$ 反而越小**，正则化强度被自适应分母严重扭曲！
- **AdamW** 将衰减项彻底移出自适应分母之外：
  $$
  \theta_t = (1 - \eta \lambda)\theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
  $$
  所有参数在每一步承受完全一致的相对衰减率 $\eta\lambda$，使权重衰减回归纯粹的指数移动平均几何解释。

### 3.3 Muon：矩阵极分解与 Newton-Schulz 二阶预处理

AdamW 将参数展平为一维向量，仅用对角阵 $\mathrm{diag}(\hat{v}_t)^{-1/2}$ 做坐标轴对齐的预处理；而 **Muon** 将每个 2D 权重层（Attention QKV/O 投影、FFN 投影矩阵）视作完整线性算子，在矩阵空间执行正交化更新：

$$
\begin{aligned}
G_t &= \nabla_{\theta}\mathcal{L}_t(\theta_{t-1}) \\
B_t &= \mu\, B_{t-1} + G_t \\
O_t &= \mathrm{NewtonSchulz5}(B_t) \ \approx\ U V^\top \quad \text{if } B_t = U\Sigma V^\top \text{ (SVD)} \\
\theta_t &= \theta_{t-1} - \eta\, O_t
\end{aligned}
$$

为什么没有显式计算 Hessian 矩阵的 Muon 却被归类为**二阶方法**？关键就在矩阵极分解 $O_t = U V^\top = B_t (B_t^\top B_t)^{-1/2}$：
1. **隐式二阶预处理**：$(B_t^\top B_t)^{-1/2}$ 相当于对梯度动量矩阵做白化（Whitening），类似于无历史累积的矩阵级 Shampoo 预处理器，直接对齐矩阵的行/列子空间几何结构。
2. **5 步 Newton-Schulz 快速近似（避免 GPU 上极慢的 SVD）**：精确 SVD 在 GPU 上无法充分利用 Tensor Core，Muon 先对动量归一化 $X_0 = B_t / \|B_t\|_F$（使所有奇异值落入 $(0, 1]$），然后仅迭代 5 次奇数次矩阵多项式：
   $$
   X_{k+1} = a X_k + b (X_k X_k^\top) X_k + c (X_k X_k^\top)^2 X_k
   $$
   选取优化系数（如 Keller Jordan 推荐的 $a=3.4445,\ b=-4.7750,\ c=2.0315$），可在 BF16 下用纯 GEMM 算子在 5 步内把 $(0,1]$ 内所有非零奇异值迅速压扁至接近 $1$，直接输出近似正交阵 $UV^\top$。<d-footnote>深度推导参阅 <a href="https://kellerjordan.github.io/posts/muon/" target="_blank">Keller Jordan 的 Muon 博客</a>、<a href="https://jeremybernste.in/writing/deriving-muon" target="_blank">Jeremy Bernstein 的推导</a> 与 <a href="https://www.youtube.com/watch?v=bO5nvE289ec" target="_blank">Jia-Bin Huang 的视频讲解</a>。</d-footnote>
3. **各向同性步长（Isotropic Steps）与大 Batch 容忍度**：丢弃奇异值 $\Sigma$ 强迫更新在所有有效特征方向上等步长推进——原本因奇异值极小而被“锁死”的低方差特征方向得以充分探索，同时极大缓解了大 Batch Size 下主导奇异方向过拟合导致的梯度退化问题。

{% details 自测思考题：为什么 Muon 不能直接用于 Embedding 层与 LayerNorm？ %}
**解答思路**：
1. **LayerNorm / RMSNorm 的权重是一维向量**（shape `[h]`），不存在二维行/列子空间矩阵结构，无法对其做非平凡正交化；
2. **Embedding / LM Head 的矩阵梯度具有极端稀疏性与各向异性**（每个 Batch 中只有部分高频 Token 收到强梯度，大量低频 Token 梯度接近 0），若对其做强制正交化（将极小奇异值强行放大至 1），会把数值噪声剧烈放大并摧毁低频 Token 表征。因此生产实践中（如 Kimi K2、GLM-4.5），通常对所有隐藏层 2D 权重矩阵使用 Muon，而对 Embedding、LM Head 和 1D 归一化参数混合使用 AdamW。
{% enddetails %}

---

## 四、学习率调度（WSD vs. Cosine）与退火动力学

学习率控制每步参数更新步幅：过小则收敛停滞、烧光算力；过大则跨越极小值甚至发散。现代 LLM 通常采用固定步数 Warmup（如 2,000 步；极短消融取总步数 1%–5%），核心差异在于 Warmup 之后的衰减形态。

### 4.1 交互实验室：WSD 三阶段 Token 与步数预算计算器

拖动下方滑块，实时探索总训练量 $D$、WSD 退火占比以及全局 Batch Size 如何共同决定 Stable 阶段 Token、高质量退火（Decay）阶段 Token、总优化器步数以及 3B 模型的过训练倍率：

<div data-widget="smol-wsd-calc"></div>

### 4.2 超越余弦衰减：WSD 与 DeepSeek 多阶段调度

传统**余弦衰减（Cosine Decay，Loshchilov & Hutter，2017）**要求在开训第 0 步就硬编码总训练步数 $T_{\max}$：一旦中途增配算力想延长训练，或希望在同一条主线上采样不同 Token 量级的缩放律点，余弦曲线便无能为力（当年 Kaplan 等（2020）正是因为用固定周期的余弦调度跑不同 Token 量实验，才严重低估了数据规模的重要性，直到 Chinchilla 才修正）。

**Warmup–Stable–Decay（WSD，Hu 等，2024）**与 **Multi-Step（DeepSeek LLM，2024）**打破了这一枷锁：在 80%–90% 的主训练期间维持恒定高学习率 $\eta_{\max}$，仅在末尾 10%–20% 的冷却窗口集中衰减。

{% embed embeds/e29_d3-line-chart.html 450 图 3-3：Cosine、WSD 与 Multi-Step 三种主流学习率调度曲线对比 %}

而在 DeepSeek 系列模型演进中，团队还进一步微调了阶段切分：DeepSeek LLM 采用 `80/10/10` 两级台阶；DeepSeek-V2 改为 `60/30/10` 给首段衰减留足消化期；DeepSeek-V3 则采用“前 67% 恒定 → 67%–97% 余弦衰减 → 短暂低平台恒定 → 末尾骤降”的混合曲线（注意 V2/V3 报告均未给出该改动的受控消融，工程起步推荐从简洁的 WSD 或 Multi-Step 着手）。

{% embed embeds/e30_d3-line-chart.html 450 图 3-4：DeepSeek LLM、DeepSeek-V2 与 DeepSeek-V3 学习率调度曲线演进 %}

### 4.3 WSD 退火动力学与消融实测

在 SmolLM 团队的受控消融中，对比了标准 Cosine 与两种冷却占比的 WSD（10% 退火 vs. 20% 退火）：

{% embed embeds/e31_d3-line-chart.html 450 图 3-5：Cosine 与 WSD（10% / 20% 退火）训练 Loss 曲线对比 %}

{% embed embeds/e32_d3-six-line-charts.html 560 图 3-6：Cosine 与 WSD（10% / 20% 退火）六项核心下游基准评测曲线对比 %}

<div markdown="1" class="takeaway">

**深度机理：为什么 WSD 稳定期 Loss 明显落后于 Cosine，却在最后 10% 窗口呈近似线性暴跌并稳稳追平？**

从高维 Loss Landscape 的**“狭长河谷（River-Valley）”几何模型**（Wen 等，2024）可以精准解释这一现象：
1. **稳定期（High LR $\eta_{\max}$）**：LLM 的损失地形如同一条沿“河流方向（低曲率、小特征值）”绵延、但在“两岸峭壁方向（高曲率、大特征值）”极其陡峭的峡谷。维持恒定高学习率 $\eta_{\max}$，使参数在低曲率河流方向保持极高的全局推进速度，但同时必然在陡峭峭壁之间剧烈来回反弹——这种高频振荡贡献了很高的瞬时超额损失 $\Delta \mathcal{L}_{\text{osc}} \propto \eta_{\max} \cdot \mathrm{tr}(H_{\perp})$，导致稳定期观测到的 Loss 与 HellaSwag 分数显著落后于已经开始降 LR 的 Cosine。
2. **退火期（Decay Phase, $\eta \to 0$）**：一旦进入最后 10%–20% 退火窗口，学习率迅速压低，峭壁方向的振荡能量瞬间被阻尼耗散，权重几乎垂直沉降到河床最深处——因此表观上表现为 Loss 呈近似直线陡降，在终点完全追平甚至反超 Cosine！
3. **实战铁律**：正因存在 $\Delta \mathcal{L}_{\text{osc}}$ 振荡偏差，**绝对不可直接拿 WSD 稳定期的中间 Checkpoint 去和 Cosine 模型比分数**；必须从该 Checkpoint 分叉执行一段短退火（Branch Cooldown）后再评测！

</div>

### 4.4 峰值学习率扫描（LR Sweep）与稳定性边界

最优学习率同时受模型规模与训练时长制约。在进入缩放律预测之前，先用低成本短程 Sweep 迅速划定安全边界至关重要。下图展示了 1B 消融模型（45B Token）在 `1e-4`、`5e-4`、`5e-3`、`5e-2` 四个量级下的表现：

{% embed embeds/e33_d3-line-chart.html 450 图 3-7：1B 消融模型（45B Token）四档学习率扫描的训练 Loss 曲线 %}

{% embed embeds/e34_d3-six-line-charts.html 560 图 3-8：1B 消融模型四档学习率扫描的六项下游基准曲线 %}

- `5e-2`：越过最大曲率稳定边界（$\eta > 2/\lambda_{\max}$），开局即发散报废；
- `1e-4`：过于保守，相同 Token 下有效优化位移不足，收敛明显落后；
- `5e-4` 与 `5e-3`：落入宽阔的优良收敛区间。

放大至 SmolLM3 的 **3B × 100B Token（AdamW + WSD）** 消融时，团队发现 `2e-4` 显著优于 `1e-4`，而 `3e-4` 仅带来微弱边际收益却大幅抬升超长 11T 训练的发散风险，最终果断定格在 **`2e-4`**。

---

## 五、批大小（Batch Size）、梯度噪声尺度与临界批大小

批大小 $B$ 连接着分布式集群的**系统吞吐率**（Hardware Efficiency）与优化过程的**样本利用率**（Data Efficiency）。

### 5.1 临界批大小 $B_{\text{crit}}$ 与梯度噪声尺度推导

McCandlish 等（2018）从二阶泰勒展开出发，严格刻画了小批量随机梯度下降在单步更新中的期望损失下降量。设单样本梯度 $\tilde{g}^{(i)}$ 满足期望 $\mathbb{E}[\tilde{g}^{(i)}] = g$、协方差 $\mathrm{Cov}(\tilde{g}^{(i)}) = \Sigma$，则批大小为 $B$ 的平均梯度满足：

$$
\tilde{g}_B = \frac{1}{B}\sum_{i=1}^B \tilde{g}^{(i)}, \qquad \mathbb{E}[\tilde{g}_B] = g, \qquad \mathrm{Cov}(\tilde{g}_B) = \frac{\Sigma}{B}
$$

将损失函数在当前权重处做二阶展开（Hessian 为 $H$），单步更新 $\Delta w = -\eta \tilde{g}_B$ 的期望损失下降为：

$$
\mathbb{E}[\Delta \mathcal{L}] \approx -\eta \|g\|^2 + \frac{1}{2}\eta^2 \left( g^\top H g + \frac{\mathrm{tr}(H\Sigma)}{B} \right)
$$

对步长 $\eta$ 求导并令其为零，可得当前批大小 $B$ 下的最优学习率与最大单步损失下降量：

$$
\eta_{\text{opt}}(B) = \frac{\eta_{\max}}{1 + B_{\text{noise}}/B}, \qquad \text{其中梯度噪声尺度 } B_{\text{noise}} \triangleq \frac{\mathrm{tr}(H\Sigma)}{g^\top H g} \approx B_{\text{simple}} = \frac{\mathrm{tr}(\Sigma)}{\|g\|^2}
$$

由此直接推导出抵达同一目标 Loss 所需**总优化步数 $S$** 与**总消耗数据量 $E = B \cdot S$** 之间的双曲帕累托前沿：

$$
\left(\frac{S}{S_{\min}} - 1\right)\left(\frac{E}{E_{\min}} - 1\right) = 1, \qquad \text{且 } S = S_{\min}\left(1 + \frac{B_{\text{noise}}}{B}\right), \quad E = E_{\min}\left(1 + \frac{B}{B_{\text{noise}}}\right)
$$

- **低批量区（$B \ll B_{\text{noise}}$）**：$E \approx E_{\min}$，增大 $B$ 几乎不浪费任何 Token，同时步数 $S$ 成比例缩减、集群吞吐飙升；
- **临界点（$B = B_{\text{crit}} \approx B_{\text{noise}}$）**：步数与数据量同时落在理想极限的 $2\times$ 拐点；
- **过批量区（$B \gg B_{\text{noise}}$）**：步数趋近 $S_{\min}$ 不再显著减少，但消耗的总 Token 数 $E$ 线性暴涨——虽然多堆卡可能缩短一点墙钟时间，却造成巨额算力与金钱浪费。

### 5.2 平方根学习率缩放律与在线分叉校验

考察单步参数更新的方差 $\mathrm{Var}(\Delta w) \propto \eta^2 \frac{\Sigma}{B}$。为了在放大批大小 $k$ 倍时维持更新噪声方差恒定，学习率应遵循**平方根缩放法则（Square Root LR Scaling）**：

$$
B \;\rightarrow\; k B \quad\Longrightarrow\quad \eta \;\rightarrow\; \sqrt{k}\,\eta
$$

（注：关于 SGD/AdamW/Muon 不同梯度范数假设下为何分别呈现线性缩放与平方根缩放的严谨证明，可参阅苏剑林<a href="https://kexue.fm/archives/11260" target="_blank">《科学空间》专题推导</a>。）

然而实战中，AdamW 的 $\beta_1, \beta_2$ 动量平滑时间尺度会与 $B$ 耦合，且直接估算的 $B_{\text{simple}}$ 既含噪又往往低估真实临界批大小。Merrill 等（2025）给出了极具工程实用性的**短暂分叉验证法**：
1. 保持原批大小基线继续运行；
2. 分叉出一条新分支，增大批大小、按 $\sqrt{k}$ 重缩放学习率、**重置优化器状态并重新短 Warmup**；
3. 在预设观察窗口内对比两条分支在相同 Token 下的 Loss 曲线——仅当二者在容差内完全重合时，才正式切换至大 Batch Size。

### 5.3 临界批大小的动态演化与 Batch Size Warmup

观察 $B_{\text{simple}} = \frac{\mathrm{tr}(\Sigma)}{\|g\|^2}$ 可以发现一个关键推论：**临界批大小并不是常量，而是随训练推进持续增大的**。
- **训练初期**：模型距离最优解极远，真实梯度方向明确且幅值巨大（$\|g\|^2$ 极大），因此 $B_{\text{simple}}$ 很小，初期强行开大 Batch 会浪费数据；
- **训练中后期**：模型逐步逼近谷底，确定性梯度 $\|g\|^2$ 显著衰减，随机采样噪声占比上升，$B_{\text{simple}}$ 大幅扩张，此时大 Batch 才释放高数据效率。

这正是现代超大规模训练引入 **Batch Size Warmup** 的第一性原理：
- **DeepSeek-V3**：前 ~469B Token 采用 `12.6M` 全局批大小，随后爬升至 `62.9M` 直至终局；
- **MiniMax-01**：以 Loss 作为 $B_{\text{crit}}$ 的代理指标，末期将批大小拉升至惊人的 `128M` Token，且**刻意不调高学习率**——根据 $\eta / \sqrt{B}$ 的等效信噪比，不提 LR 的加倍 Batch 直接起到了等效学习率衰减的作用！

---

## 六、超参数缩放律与模型/数据缩放律（Chinchilla vs. Over-training）

### 6.1 计算预算 $C \approx 6ND$ 的精确矩阵乘拆解

为什么 Transformer 预训练每参数每 Token 的标准算力估算是 **6 FLOPs**？以单个线性投影层 $Y = X W$（参数量 $P = d_{\text{in}} \cdot d_{\text{out}}$，处理 $T$ 个 Token）为例：
- **前向传播（Forward）**：$Y = X W$ 包含 $T \cdot d_{\text{in}} \cdot d_{\text{out}}$ 次乘加（MAC），即 **$2 P T$ FLOPs**；
- **反向传播——激活梯度（Backward wrt $X$）**：$\nabla_X = \nabla_Y W^\top$，同样消耗 **$2 P T$ FLOPs**；
- **反向传播——权重梯度（Backward wrt $W$）**：$\nabla_W = X^\top \nabla_Y$，同样消耗 **$2 P T$ FLOPs**；
- **合计**：$(2 + 2 + 2) P T = 6 P T$。对全网非 Embedding 参数（及主干投影）求和，即得经典近似 **$C \approx 6 N D$**。（注：当序列长度 $L$ 极大如 32k/64k、或引入 MoE 稀疏激活与激活重计算 Recompute 时，需将 Attention 二次项 $12 n_{\text{layer}} h L D$ 及重计算前向开销额外计入，精确实现参见 Megatron-LM 的 [`num_floating_point_operations`](https://github.com/NVIDIA/Megatron-LM/blob/f34fa11af6f5dc65f5342f2a785c3227446cebfd/megatron/training/training.py#L158)。）

### 6.2 DeepSeek LLM 超参数缩放律与宽阔“甜点区”

利用 WSD 的可延展性，跨越 $10^{17}$ 至 $2\times 10^{19}$ FLOPs 多个算力档位扫描 $(\eta, B)$，筛选出落在各档最佳验证 Loss $0.25\%$ 容差内的所有近最优配置，在对数-对数坐标下即可拟合出清晰的幂律直线（下图为 DeepSeek LLM 实测结果）：

![DeepSeek LLM 超参数缩放律拟合结果：最优批大小与最优学习率随计算预算 C（FLOPs）变化的对数-对数幂律曲线](/assets/images/image_2471384e-bcac-8059-84a4-d4ce5ae3847c.png)

两大核心工程启示：
1. **演进方向**：随着总算力 $C$ 提升，最优学习率 $\eta_{\text{opt}}(C)$ 单调下降（需要更稳健的精细步长），最优批大小 $B_{\text{opt}}(C)$ 单调上升（需要更高信噪比的梯度估计）。
2. **宽阔甜点区（Broad Sweet Spot）**：在给定 $C$ 下，验证 Loss 关于超参数是一片平缓的宽盆地而非尖锐针尖——这意味着你无需执着于把 LR 调到小数点后三位，只需落入甜点区，并可在 $B_{\text{opt}}$ 与 $B_{\text{crit}}$ 之间向集群吞吐最优值微调（例如 SmolLM3 在 2M–4M 间实测性能持平，故直接取吞吐最高的 **`2.36M` Token**）。

### 6.3 SmolLM3 的优化器定型与工程纪律

在 1B × 100B Token 消融中，精调后的 Muon 与 AdEMAMix 确实在最终 Loss 上胜过 AdamW，但 Muon 对学习率高度敏感；放大到 3B 时，Muon 与 AdEMAMix 均出现了更频繁的发散（可能与后期才定位到的并行 Bug 有关，见[《预训练马拉松》](../training-marathon/)）。最终 SmolLM3 选择了极致稳健的组合：**AdamW（$\beta_1=0.9, \beta_2=0.95, \lambda=0.1, \text{clip}=1.0$）+ WSD（10% 退火）+ 峰值 LR `2e-4` + 全局 Batch Size `2.36M`**。

<div markdown="1" class="algorithm">

**超参调优交战法则：完成胜于完美（Done is better than perfect）**

- **ROI 最高的是数据策展，而非抠小数点级的优化器调参**：花数周死磕新优化器换取 0.5% Loss 收益，远不如将同等算力投入高质量数据配比。
- **性能持平时，无条件向灵活性与稳定性倾斜**：WSD 与成熟 AdamW 的工程容错率，在长达数周的百卡训练中价值连城。
- **为探索期设立硬性截止日期**：永远还有下一个新论文可以消融，但停留在实验表上的“完美架构”永远赢不了真正训完上线的模型。

</div>

![“再多做一次消融不会有事的！（剧透：出大事了。）”——源自 sea_snell 的经典梗图](/assets/images/Capture_decran_2025-10-27_a_22_10_05_2991384e-bcac-802a-a6e6-dab0f9f410ec.png)

<d-footnote>梗图出处：<a href="https://x.com/sea_snell/status/1905163154596012238" target="_blank">sea_snell on X</a>。</d-footnote>

### 6.4 Kaplan vs. Chinchilla 数学推导与推理感知过训练（Over-training）

步入算力受限纪元后，核心战略问题是给定预算 $C = 6ND$ 下如何切分参数量 $N$ 与数据量 $D$。Chinchilla（Hoffmann 等，2022）用可约与不可约熵分解建模预训练交叉熵损失：

$$
L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}
$$

其中 $E \approx 1.69$ 为自然语言的不可约熵下界，实证拟合指数 $\alpha \approx 0.34,\ \beta \approx 0.28$（非常接近对称）。利用拉格朗日乘数法在 $6ND = C$ 约束下求极小值：

$$
\mathcal{J}(N, D, \mu) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta} + \mu (6ND - C)
$$

分别对 $N$ 与 $D$ 求偏导置零可得 $\alpha A N^{-\alpha} = \beta B D^{-\beta}$，联立 $D = C/(6N)$ 即解出**训练计算最优缩放律**：

$$
N_{\text{opt}}(C) \propto C^a, \qquad D_{\text{opt}}(C) \propto C^b, \qquad a = \frac{\beta}{\alpha + \beta} \approx 0.45\text{–}0.50, \quad b = \frac{\alpha}{\alpha + \beta} \approx 0.50\text{–}0.55
$$

- **Kaplan 等（2020）的偏差**：因固定余弦调度周期导致低估数据回报，得出偏斜的 $a \approx 0.73,\ b \approx 0.27$，催生了 175B 参数仅训 300B Token（$D/N \approx 1.7$）的 GPT-3；
- **Chinchilla（2022）修正**：$N$ 与 $D$ 应近似等比例放大，最优 Token/参数比约为 **$D/N \approx 20$**（175B 模型本应训练 3.7T Token）。

#### 为何现代小模型全面“违背”Chinchilla，疯狂过训练？

Chinchilla 只最小化了**一次性训练算力** $C_{\text{train}} = 6ND$，完全忽略了模型上线后长达数年的**海量推理总算力**！设模型全生命周期累计生成推理 Token 数为 $D_{\text{inf}}$（推理每 Token 消耗约 $2N$ FLOPs），则全生命周期总算力成本为（Sardana 等，2025）：

$$
C_{\text{total}}(N, D) = C_{\text{train}} + C_{\text{infer}} \approx 6 N D + 2 N D_{\text{inf}} = 2 N (3D + D_{\text{inf}})
$$

对于面向全球开发者开源下载的 3B 模型，$D_{\text{inf}}$ 往往达到数百 T 甚至 P 级 Token（$D_{\text{inf}} \gg 3D$）。此时固定目标性能 $L(N, D) = L^*$ 最小化 $C_{\text{total}}$，最优策略必然大幅压缩参数量 $N$、并将 $D$ 推高至 Chinchilla 最优值的数十乃至数百倍：

| 模型 | 参数量 $N$ | 实际训练量 $D$ | Chinchilla 最优量（$20N$） | 实际 Token/参数比 | 过训练倍率（vs. Chinchilla） |
| --- | --- | --- | --- | --- | --- |
| GPT-3（Kaplan 路线） | 175B | 0.3T | 3.5T | 1.7 | 0.086×（严重欠训练） |
| Chinchilla（训练最优） | 70B | 1.4T | 1.4T | 20 | 1.0× |
| **SmolLM3** | **3B** | **11T** | **0.06T** | **3,667** | **~183×** |
| Qwen3 小模型系列 | ~4B | 36T | 0.08T | 9,000 | ~450× |

{% details 算力账本验算：384 张 H100 × 1 个月 × ~30% MFU 真的刚好够训 3B × 11T Token 吗？ %}
我们来做一笔硬核集群算力反推：
1. **纯 $6ND$ 理论算力需求**：
   $$
   C_{\text{base}} = 6 \times (3 \times 10^9) \times (11 \times 10^{12}) = 1.98 \times 10^{23}\text{ FLOPs}
   $$
   （若按实际参数量 ~3.08B 并计入长上下文 Attention 二次项与后段 64k 退火，总有效算力约 $2.1\text{–}2.3 \times 10^{23}\text{ FLOPs}$。）
2. **384×H100 集群有效吞吐**：
   单张 H100 SXM BF16 Tensor Core 稠密峰值为 $989\text{ TFLOPS} = 9.89 \times 10^{14}\text{ FLOPs/s}$。在 30% MFU 下，384 张卡的聚合有效算力为：
   $$
   P_{\text{eff}} = 384 \times 9.89 \times 10^{14} \times 0.30 \approx 1.139 \times 10^{17}\text{ FLOPs/s}
   $$
3. **纯计算挂钟时长**：
   $$
   T_{\text{compute}} = \frac{1.98 \times 10^{23}}{1.139 \times 10^{17}} \approx 1.738 \times 10^6\text{ s} \approx 20.1\text{ 天}
   $$
   加上实际 3.08B 参数、长上下文阶段 MFU 下降、周期性 Checkpoint 落盘与节点硬件故障重启损耗（约 20%–35% 运维裕量），总耗时恰好落在 **25–30 天（约 1 个月）**——每一笔硬件账都严丝合缝！
{% enddetails %}

<div markdown="1" class="takeaway">

**过训练并非没有下限：临界模型规模（Critical Model Size）**

尽管生产级小模型普遍极致过训练，缩放律依然拥有不可替代的两大实战价值：（1）为小规模消融提供高效的 Chinchilla 最优配比基线；（2）预警 Harm de Vries 在 [《Go Smol or Go Home》](https://www.harmdevries.com/post/model-size-vs-compute-overhead/) 中指出的**临界模型规模下界**——观察 $L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$，即便将 $D \to \infty$ 使数据项清零，损失仍被容量瓶颈 $E + A/N^\alpha$ 死死锁住。若目标性能要求 $L^* < E + A/N^\alpha$，再怎么堆数据也永远无法跨过那堵容量之墙——这正是 SmolLM3 将规模从 1.7B 抬升至 3B 以解锁复杂推理与多语言能力的根本原因。

</div>

至此，模型架构、分词器、优化器、学习率/批大小调度与 3B×11T 规模预算已全部锁死。下一章，我们将进入决定模型能力上限的最大杠杆——**预训练数据策展的艺术**。
