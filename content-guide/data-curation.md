如果说前两章解决的是“模型如何高效计算与收敛”（Architecture & Optimization），那么本章解决的是决定模型能力天花板的另一半根基——**参数容量如何在多领域数据分布上实现帕累托最优分配**。对于 3B 参数、11T tokens（超过 Chinchilla 最优比例约 $183\times$ 的重度过训练区间）的 SmolLM3 而言，数据配比、去重与质量分级以及三阶段退火课程，直接决定了模型最终是“全能紧凑基座”还是“偏科昂贵实验”。

## 1. 数据策展的底层约束：能力竞争与重复衰减律

在固定算力预算 $C \approx 6ND$ 与固定总 Token 预算 $D$ 下，多领域数据配比本质上是一个定义在概率单纯形（Simplex）上的优化问题：

$$
\mathbf{w}(t) = \bigl(w_{\text{en}}(t),\, w_{\text{multi}}(t),\, w_{\text{code}}(t),\, w_{\text{math}}(t)\bigr), \qquad \sum_{k} w_k(t) = 1,\quad w_k(t) \ge 0
$$

工程上之所以不存在“无脑拉高高质量子集占比”的银弹，源于两条硬性的系统与统计规律：

### 1.1 单纯形零和挤压与容量干涉（Domain Interference）

在总步数固定时，将任一领域的采样权重 $w_k$ 调高 $\Delta w$，就必然强制压低其余领域的绝对暴露 Token 数 $\Delta D_{-k} = -\Delta w \cdot D$。尤其在 3B 这类紧凑参数规模下，前馈网络（FFN）键值记忆容量与注意力头分工存在硬上限，高熵领域（如多语种词形、代码语法）与英文世界知识之间存在显著的**参数竞争**。

### 1.2 数据受限缩放律（Data-Constrained Scaling Laws）与 Epoch 上限

为什么不能把 5.1T 网页语料暴力过滤到只剩 Top 5%（约 250B tokens），然后在 11T 预算上重复训练 44 轮？Muennighoff 等人（2025）提出的**数据受限缩放律**给出了定量解释：当唯一 Token 池大小为 $U_D$、实际训练消耗总量为 $D$、重复次数 $R_D = \frac{D}{U_D} - 1$ 时，模型实际获得的**有效唯一数据量** $D_{\text{eff}}$ 呈指数衰减饱和：

$$
D_{\text{eff}} = U_D + U_D \cdot R_D^* \left(1 - e^{-R_D / R_D^*}\right), \qquad R_D^* \approx 15.09
$$

在实证上，**前约 4 个 Epoch** 内重复数据的边际收益仍接近全新数据，但超过 4–5 个 Epoch 后，验证集 Loss 改善急剧放缓，过拟合风险与记忆化（Memorization）显著上升。

<div markdown="1" class="callout takeaway">

**用 Epoch 预算公式直接反推 SmolLM3 Stage 1 配比硬上限**

将上述约束直接代入 SmolLM3 第一阶段（$D_1 \approx 8\text{T}\text{–}9\text{T}$ tokens）的真实语料池体量，立刻就能看懂作者为何定出 3% 数学与 12% 多语言：

- **数学语料硬上限**：Stage 1 可用通用数学池（FineMath3+ + InfiWebMath3+）总计仅 $U_{\text{math}} = 54\text{B}$ tokens。若按 $w_{\text{math}} = 3\%$ 计，8T–9T 阶段消耗的数学 Token 为 $240\text{B}\text{–}270\text{B}$，对应重复轮数：
  $$E_{\text{math}} = \frac{w_{\text{math}} \cdot D_1}{U_{\text{math}}} = \frac{0.03 \times 9\text{T}}{54\text{B}} = 5.0\ \text{epochs}$$
  任何高于 3% 的占比都会直接击穿 5-epoch 红线，导致梯度在重复样本上空转。
- **多语言语料硬上限**：5 大目标欧语（FineWeb2-HQ）总量仅 $U_{\text{multi}} = 628\text{B}$ tokens（不足英文 5.1T 语料池的 $1/8$）。按 $w_{\text{multi}} = 12\%$ 计，8T 阶段消耗约 $960\text{B}$ tokens（约 $1.53$ epochs）；若强行拉高至 25%–30%，不仅会直接挤占英文基准表现，还会将多语言重复轮数推高至 3–4 epochs 以上。

</div>

---

## 2. 去重与质量过滤工程流水线：为何“分级保留”优于“一刀切丢弃”

虽然 SmolLM3 主要复用开源社区已构建的高质量语料体系（FineWeb-Edu、DCLM、FineWeb2-HQ、StarCoder2Data / Stack-Edu、FineMath / InfiWebMath），但理解这些数据集背后的**清洗与分级漏斗**，是设计多阶段课程的前提。

现代大规模预训练数据管线（如 FineWeb / FineMath / Stack-Edu 流水线）通常采用五级处理架构：

| 流水线阶段 | 核心算子与工程实现 | 解决的数据缺陷 | 对下游训练的影响 |
| :--- | :--- | :--- | :--- |
| **1. URL 与文本提取** | 域名黑名单过滤 + Trafilatura / Resiliparse 正文抽取 | 剔除成人/垃圾站点、HTML 导航栏、模板噪声 | 降低无效 Token 比例，提升有效上下文密度 |
| **2. 语种识别（LID）** | FastText LID（如 GlotLID）按文档置信度分桶 | 防止跨语种脏数据混入，精准分离主力语种与长尾语种 | 避免模型推理中途出现无故切换语种的“语种漂移” |
| **3. 多级去重（Deduplication）** | **URL 精确去重** + **段落/文档级 Exact Hash** + **MinHash LSH 模糊去重**（通常 5-gram，Jaccard 阈值 $0.7\text{–}0.8$） | 消除网页镜像、模板化 SEO、代码 Fork 克隆与新闻转载 | 减少隐式过拟合，显著提升单位 FLOPs 的泛化收益与验证集 Loss 下降斜率 |
| **4. 启发式规则过滤** | C4 / Gopher / FineWeb 规则（行尾标点比、重复 n-gram 比、平均词长、代码行长与字母占比） | 拦截机器生成垃圾文本、乱码、超长自动生成数据文件 | 消除异常梯度尖峰（Loss Spike）诱因 |
| **5. 模型打分与质量分级** | 轻量分类器（FastText / RoBERTa 蒸馏自 LLM 标注）：如 **FineWeb-Edu (0–5 分)**、**FineMath (3+ vs 4+)**、**Stack-Edu**、**FineWeb2-HQ** | 按教育价值、推理步骤完整度与逻辑密度将文档分层 | **关键工程原则**：不把 3 分数据全部销毁，而是拆成“大池（3+）打底 + 精池（4+/HQ/Edu）退火” |

<div markdown="1" class="announce">

**核心系统洞察：过滤阈值与 Token 预算的耦合关系**

质量过滤越激进，单位 Token 的信息密度越高，但可用唯一 Token 池 $U_D$ 会呈指数级萎缩。在 11T 规模下，**单阈值静态过滤必然陷入两难**：阈值过松则模型被低质噪声稀释；阈值过严则触发 Muennighoff 重复衰减。多阶段训练（Stage 1 吃大容量中高质量池 → Stage 2/3 切换小容量极高质量池）本质上是在**时间轴上解耦了“数据体量”与“数据质量”的矛盾**。

</div>

---

## 3. 消融实验方法论：From-Scratch vs. Annealing 退火探针

数据配比的消融不能照搬架构消融中“先用极小代理模型跑通再放大”的做法。**参数容量决定了模型吸收异构分布的能力边界**：例如 300M 模型加入 12% 多语言或 10% 代码后可能立刻出现英文崩塌，但 3B 模型完全能够无损承载。因此，SmolLM3 坚持**直接在目标 3B 规模上运行数据消融**，并结合两种互补范式：

1. **从零开始消融（From-Scratch Ablation，50B–100B tokens）**：用于敲定 Stage 1 基础大盘（英文 FineWeb-Edu/DCLM 比例、多语言占比、代码与数学基线占比），验证模型在随机初始化起跑阶段的稳健性。
2. **退火消融（Annealing Ablation，从主训 7T Checkpoint 分叉跑 50B tokens）**：专门用于低成本筛选 Stage 2 / Stage 3 的新增高质数据集（如 MegaMath、Stack-Edu、OpenMathReasoning），直接观测候选数据在“高成熟度权重 + 学习率衰减”区间内的边际拉升能力。

{% embed embeds/e35_ablation-study.html 450 从零开始的消融实验（左）与基于中间 Checkpoint 的退火消融实验对比主预训练曲线（右） %}

### 3.1 解剖“40% 基线 + 60% 候选数据”退火探针协议

在评估一个新候选数据集（如 MegaMath）是否值得进入 Stage 2/3 时，SmolLM3 从约 7T tokens（Stage 1 后期）的主训 Checkpoint 分叉，运行仅 50B tokens 的短程退火实验，配比固定为：

- **40% Stage 1 基线配比**（严格保持 75% 英文 / 12% 多语言 / 10% 代码 / 3% 数学的锚点分布）
- **60% 目标候选数据集**（单一变量放大测试）

<div markdown="1" class="algorithm">

**为什么是 40 / 60，而不是 90 / 10 或 0 / 100？**

- **为何不选 90% 基线 + 10% 候选？** 在仅 50B tokens 的短窗口内，10% 权重意味着候选数据只占 5B tokens（仅约 2,100 个全局步），对下游 Benchmark 的拉升容易被评测方差淹没，**信噪比（SNR）过低**。
- **为何不选 0% 基线 + 100% 候选？** 纯领域数据退火会触发剧烈的分布偏移与**灾难性遗忘（Catastrophic Forgetting）**，导致英文通用指标与多语言指标断崖式下跌，无法判断候选数据集的真实净增益。
- **40/60 探针协议的精妙之处**：用 60%（30B tokens）的高占比把候选数据的正向信号或毒性副作用迅速放大，同时用 40% 原分布作为正则化锚点稳住通用基准。一旦探针确认某数据集净增益显著，再在真实 Stage 2/3 中将其按合理比例（如 5%–15%）正式合入大盘。

</div>

### 3.2 WSD 调度与退火预算的工程协同

退火消融之所以能低成本落地，高度依赖上一章选定的 **WSD（Warmup-Stable-Decay）学习率调度**：在 Stable 平台期（恒定学习率 $\eta_{\max}$），任意中间 Checkpoint（如 7T）都处于尚未退火的高可塑性状态，可以随时分叉出多个平行分支执行 50B 线性/余弦 Decay 探针，而无需重跑前 7T 算力。你可以在下方交互面板中直观调节总训练量 $D$ 与 Decay 退火占比，测算 Stable/Decay 阶段 Token 分配与 3B 过训练倍率：

<div class="interactive-lab" data-widget="smol-wsd-calc"></div>

### 3.3 为什么自动化配比方法（DoReMi / RHO-LOSS / RegMix）未替代人工消融？

| 方法 | 核心机制 | 理论优势 | 在 10T+ 工业实战中的局限（SmolLM3 实测反馈） |
| :--- | :--- | :--- | :--- |
| **DoReMi** | 用小代理模型通过 Group DRO 最小化相对于参考模型的超额验证 Loss（Excess Loss）来学习领域权重 | 理论上减少人工网格搜索，自动向“难学但可学”的领域倾斜 | 实测倾向收敛到与**数据集自然体量一致的分布**（数据越大权重越高），且代理模型规模偏小会导致跨规模迁移偏差 |
| **RHO-LOSS** | 计算单样本“当前训练 Loss − 留出集不可约 Loss（Irreducible Loss）”，在线筛选高信息增益样本 | 样本级细粒度动态课程，理论上过滤噪声与已学会样本 | 大规模分布式流水线中维持额外参考模型前向推理开销高；同样倾向跟随原始体量分布，收益未超过人工配比 |
| **RegMix** | 在小模型上跑大量随机配比，拟合正则化回归模型预测多指标性能并外推最优权重 | 将组合优化转化为可解释的代理回归问题 | 依赖小规模代理到目标规模的单调外推假设；对后期退火课程（多阶段动态切换）建模能力有限 |
| **目标规模人工消融 + 退火探针** | 3B 原规模 50B/100B 扫描定 Stage 1 + 7T 分叉 40/60 退火探针定 Stage 2/3 | **零规模迁移误差**，直接以真实下游基准（含多语言/数学/代码）为目标函数 | 仍是 SmolLM3、Llama 3、OLMo 2、Qwen3 等 SOTA 模型的主流落地范式 |

---

## 4. SmolLM3 四大领域配比决策复盘

SmolLM3 站在 SmolLM2（1.7B）的验证基石之上，通过 3B 规模系统消融敲定了四大领域的数据构成与 Stage 1 基准配比（**75% 英文网页 / 12% 多语言网页 / 10% 代码 / 3% 数学**）：

| 领域 | Stage 1 基准占比 | 核心语料池与体量 | 关键消融发现与工程权衡 |
| :--- | :---: | :--- | :--- |
| **英文网页（English Web）** | **75%** | FineWeb-Edu + DCLM（合计 **5.1T** tokens）；辅以 pes2o、Wikipedia/Wikibooks、StackExchange | 在 3B/100B 上扫描 FineWeb-Edu / DCLM 五组比例（20/80、40/60、50/50、60/40、80/20）：FineWeb-Edu 拉升教育/STEM，DCLM 拉升常识推理，**50/50 与 60/40 并列最优**，Stage 1 选定 **50/50**；百科/论文/问答语料虽对基准无直接加分，但保留以提升知识与风格多样性 |
| **多语言网页（Multilingual）** | **12%**（约占网页总池 14%） | **5 大主力欧语**（法/西/德/意/葡）来自 FineWeb2-HQ，共 **628B** tokens；另有 **10 种长尾语种**（中/阿/俄等）来自 FineWeb2 | 3B 消融表明 12% 恰好在不拖累英文评测前提下显著拉升多语言能力；10 种小比例语种并非冲刺 SOTA，而是为社区**继续预训练（Continual Pretraining）**保留词表与表征“火种”；同时受 628B 语料池上限约束，避免多语言过度重复 |
| **代码（Code）** | **10%** | The Stack v2（16 语种，按 StarCoder2Data 过滤）+ GitHub PRs + Jupyter/Kaggle Notebooks + GitHub Issues + Stack Exchange | 复现 Aryabumi et al. 推荐的 **25% 代码**时，3B 模型在 **HellaSwag、ARC-C、MMLU 上出现显著退化**；降至 **10%** 后虽未相对 0% 代码提升英文基准，但保住了核心编程能力；**Stack-Edu** 刻意雪藏至 Stage 2/3 退火释放 |
| **数学（Math）** | **3%** | Stage 1：**FineMath3+ / InfiWebMath3+** 对半分（总池仅 **54B** tokens）；后期引入 FineMath4+、InfiWebMath4+、MegaMath、OpenMathInstruct、OpenMathReasoning | 严守 Epoch 红线（54B 池在 8T–9T Stage 1 中占 3% 已接近 5 epochs）；把 4+ 精选集与合成/竞赛推理数据留到后期集中拉升推理上限 |

---

## 5. SmolLM3 11T Token 三阶段数据配比与退火课程全景表

综合本章的方法论与下一章（Part 5 预训练马拉松）全量 11.1T（标称 11T）预训练的实际执行曲线，SmolLM3 采用典型的**三阶段递进式退火课程（3-Stage Curriculum）**，全程在 4k 上下文长度下完成主预训练（随后再进入长上下文扩展阶段）：

> **口径说明**：本章第 4 节消融基准中 Stage 1 写作 75% 英文 + 12% 多语言（合计 87% 网页）/ 10% 代码 / 3% 数学；在实际全量 11T 预训练执行配置（详见 Part 5 三阶段演进曲线）中，Stage 1 最终微调为 **85% 网页 / 12% 代码 / 3% 数学**，并按 8T → 2T → 1.1T 三段平滑跃迁。下表完整汇总了三个阶段的 Token 预算、配比演进与核心数据源变化：

| 维度 | Stage 1：基础预训练（Base Training） | Stage 2：高质数据注入（High-Quality Injection） | Stage 3：LR Decay 推理与问答退火 |
| :--- | :--- | :--- | :--- |
| **Token 预算（累计）** | **8.0T tokens**（0 → 8T） | **2.0T tokens**（8T → 10T） | **1.1T tokens**（10T → 11.1T） |
| **上下文长度** | 4k tokens | 4k tokens | 4k tokens（之后另接长上下文扩展） |
| **学习率阶段（WSD）** | Warmup + Stable（恒定峰值 LR） | Stable（保持高学习率吸收高质分布） | **Decay（学习率线性/退火衰减至极小值）** |
| **网页占比（英文+多语）** | **85%**（消融基准 75% 英 + 12% 多语） | **75%**（↓10 pct，为代码与数学腾出带宽） | **63%**（↓12 pct，进一步压缩通用网页） |
| **代码占比** | **12%**（消融基准 10%） | **15%**（↑3 pct，引入教育过滤代码） | **24%**（↑9 pct，翻倍强化代码与代码推理） |
| **数学占比** | **3%**（严守 54B 语料 ~5 epochs 上限） | **10%**（↑7 pct，大幅拉升 STEM 密度） | **13%**（↑3 pct，冲刺高阶数学推理） |
| **网页核心数据源** | FineWeb-Edu / DCLM (50/50)、FineWeb2-HQ (5 欧语 628B)、FineWeb2 (10 长尾语)、pes2o、Wiki、StackExchange | 维持高质网页基盘，适度下调权重以防覆盖高质 STEM 梯度 | 保留核心网页底座，防止退火期发生通用语言能力与世界知识遗忘 |
| **代码核心数据源** | StarCoder2Data (The Stack v2 16 语种)、GitHub PRs、Jupyter/Kaggle Notebooks、GitHub Issues、StackExchange | **新增引入 Stack-Edu**（教育质量过滤代码子集） | 进一步上采样 **Stack-Edu**，**新增 OpenCodeReasoning** 等代码推理语料 |
| **数学核心数据源** | FineMath3+、InfiWebMath3+（50/50 对分，54B 池） | **切换/上采样 FineMath4+、InfiWebMath4+**，**新增 MegaMath**（含 Qwen Q&A、合成改写、图文/代码交错块） | 继续上采样高质数学集，**新增 OpenMathInstruct、OpenMathReasoning**（Q&A 样本以换行符拼接） |
| **阶段核心工程目标** | 建立稳健的语言表征、世界知识与多语言底座，最大化大池唯一 Token 覆盖 | 在学习率尚高时重塑推理表征空间，注入高密度教育级代码与高阶数学语料 | 利用退火末期的强近因效应，将模型最终权重收敛至强推理、强代码、高问答可用性的局部极小值 |

<div markdown="1" class="callout takeaway">

**Mid-Training 与 Annealing 阶段高质数据上采样（Upsampling）的四条实战铁律**

1. **利用训练末期的近因效应（Recency Bias）放大稀有数据价值**：Chen et al. (2025) 证明下游能力对训练末期所见分布高度敏感。将 100B 级高质数学/代码推理数据均匀摊入 11T 全程会被稀释到不足 1%，几乎无感；但集中投放在最后 1.1T–3.1T 的 Stage 2/3，既能把占比抬升至 10%–24%，又能把有效 Epoch 控制在安全区。
2. **计划性课程（Planned Curriculum）与反应式干预（Reactive Intervention）双轮驱动**：Stage 2 引入 Stack-Edu / FineMath4+ 与 Stage 3 引入 Reasoning/Q&A 属于事前规划；而训练中持续盯盘中间 Checkpoint 的分领域 Benchmark（如发现数学提前进入平台期），及时触发针对性补数据或权重回调，才是长跑不翻车的保障。
3. **退火期绝不能彻底抛弃通用网页底座**：即便在最激进的 Stage 3，SmolLM3 依然保留了 **63% 网页数据**，避免因为数学与代码推理语料格式过于规整（Q&A 模板化）而破坏基座模型的自由文本续写能力与多语言泛化，防止给后续 SFT/RL 埋下“风格过窄”的隐患。
4. **任何进入 Stage 2/3 的新数据源，必须先过 40/60 退火探针验收**：不要迷信论文里的高分数据集——不同 Tokenizer、不同底座 Checkpoint 对同一份合成数据的化学反应差异极大，用 50B tokens（仅占 11T 总预算的 $0.45\%$）跑一次 7T 分叉退火消融，是性价比最高的保险单。

</div>

---

## 6. 深度推导与工程自测

{% details 推导展开：用 Data-Constrained Scaling Laws 量化对比“全程均匀投放”vs“退火集中投放” %}

**问题设定**：假设你手头有一份极其优质的 50B-token 高阶数学语料（记为 $\mathcal{M}_{\text{HQ}}$），总预训练预算为 $D = 11\text{T}$ tokens，其中退火阶段（Stage 3）为 $D_3 = 1.1\text{T}$ tokens。比较两种策略的 Epoch 消耗与有效数据利用率：

1. **策略 A（全程静态高占比 10%）**：
   - 全程投放总量 $D_{\mathcal{M}} = 0.10 \times 11\text{T} = 1.1\text{T}$ tokens。
   - 重复次数 $R_D = \frac{1.1\text{T}}{50\text{B}} - 1 = 21$（总计 **22 epochs**）。
   - 代入 Muennighoff 有效数据公式（$R_D^* \approx 15.09$）：
     $$D_{\text{eff}} = 50\text{B} \cdot \left[1 + 15.09\left(1 - e^{-21/15.09}\right)\right] \approx 50\text{B} \times 12.34 \approx 617\text{B}$$
   - 看似拿到 617B 有效量，但其中 $1.1\text{T} - 617\text{B} \approx 483\text{B}$ tokens（近 44% 算力）完全消耗在深度饱和的重复梯度上，且全程挤占了 10% 的通用网页预算，导致早期世界知识学不充分。

2. **策略 B（Stage 1 留空或用大池 3% 打底，Stage 3 集中以 13% 投放 $\mathcal{M}_{\text{HQ}}$）**：
   - Stage 3 投放总量 $D_{\mathcal{M}} = 0.13 \times 1.1\text{T} = 143\text{B}$ tokens。
   - 重复轮数仅 $\frac{143\text{B}}{50\text{B}} = 2.86\ \text{epochs}$（$R_D = 1.86$），**完全落在 4-epoch 黄金无损区内**！
   - 有效数据利用率：
     $$\frac{D_{\text{eff}}}{D_{\mathcal{M}}} = \frac{50\text{B}\left[1 + 15.09(1 - e^{-1.86/15.09})\right]}{143\text{B}} \approx \frac{137.4\text{B}}{143\text{B}} \approx 96.1\%$$
   - 同时因为恰好落在 LR Decay 窗口，模型权重最终停驻在高质数学流形附近，以 **13% 的算力投入**换取了比全程静态混合更强的下游数学推理得分。

{% enddetails %}

{% details 自测思考题 1：为何 Aryabumi et al. 推荐的 25% 代码在 SmolLM3 (3B) 上反噬英文基准，而在更大模型上却可行？ %}

**参考解析**：

1. **参数容量与知识存储的帕累托边界**：3B 模型（去除 Embedding 后非嵌入参数约 2.6B）在 HellaSwag、ARC-C、MMLU 等知识密集型与常识推理基准上高度受限于 FFN 层的事实存储容量。在固定 Token 预算（如 100B 消融窗口）下，将代码从 10% 提到 25% 意味着英文网页被迫削减 15 个百分点（约少看 20% 的英文语料），在 3B 规模下代码带来的逻辑迁移增益无法抵消英文知识暴露量减少带来的直接损失。
2. **规模效应（Capacity Scaling）**：对于 30B–70B+ 的大模型，其单步对英文事实的吸收效率远高于 3B 模型，且冗余参数空间足以同时维持英文世界知识与代码结构化表征而不发生严重干涉，因此能够消化更高比例的代码语料。
3. **工程启示**：绝不能直接把 70B 论文里的最优数据配比原封不动套用到 1B–3B 小模型上，必须在**目标参数量级**上重跑消融。

{% enddetails %}

{% details 自测思考题 2：如果要基于 SmolLM3-3B 做垂直领域（如金融/中文）退火增强，该如何设计 50B 退火消融实验？ %}

**参考解析**：

可严格复用 SmolLM3 的退火探针协议：

1. **Checkpoint 选择**：选取 WSD Stable 阶段后期（未开始 LR Decay 前）的基座 Checkpoint，保留最大权重可塑性。
2. **数据配方构造**：采用 **40% 原始基线数据（英文/多语/代码/数学原配比）+ 60% 目标垂直领域高质量语料**，运行 50B tokens（若领域数据池仅 10B tokens，需注意 60% 即 30B 已达 3 epochs，接近上限，可酌情缩短至 20B–30B 探针或调整为 60/40 防止过拟合）。
3. **学习率调度**：从 Stable 峰值学习率执行线性或余弦退火衰减至峰值 0%–10%（与正式 Stage 3 一致）。
4. **双轨防回归评测（Guardrail Eval）**：不仅看垂直领域测试集（如金融问答/中文 CMMLU、C-Eval）的净增幅，必须同步监控原基座的英文（MMLU、ARC-C、HellaSwag）、代码（HumanEval/MBPP）与数学（GSM8K/MATH）是否出现超过噪声线的性能回退，确认无“毒数据”后再按较低正式比例合入全量退火阶段。

{% enddetails %}
