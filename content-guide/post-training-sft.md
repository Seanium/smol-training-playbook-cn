<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. 后训练指南针与评测方差</div>
    <p>拆解 Why/What/How 决策框架、5 层评测矩阵，并从统计学推导 <code>avg@k</code> 如何将 AIME25 (M=30) 的采样标准误差压缩 8 倍。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">2. 混合推理模板与多轮状态机</div>
    <p>解析 <code>/think</code> 与 <code>/no_think</code> 协议设计、历史思维链截断权衡、<code>custom_instructions</code> 隐蔽 Bug 复盘与 IFThink 多轮合成。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">3. Loss Masking 与 Packing 动力学</div>
    <p>推导 Assistant-Only 损失掩码的梯度归一化陷阱、BFD 打包 3–5× 吞吐与块对角 Varlen 掩码防污染，以及步数坍缩效应。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. 超参扫描与中期训练数值排障</div>
    <p>量化 LR / Epoch 敏感度、三阶段推理中期训练 3× 增益，并用 IEEE BF16 尾数精度揭示 Accelerate DP Loss 异常的底层根因。</p>
  </div>
</div>

> **本节系统定位**：预训练将知识压缩进模型权重，而后训练（SFT → Mid-Training → PO → RL）决定模型在真实推理与工具调用工作流中的可控性（Steerability）与能力上限。正如 Lewis Tunstall 戏言“预训练结束一天内就能出 SFT 基线”，实战中的魔鬼恰恰藏在**评测噪声、对话模板状态机、Packing 步数坍缩与混合精度数值下溢**这些工程细节里。

{% embed embeds/e43_post-training-adventure.html 450 选择你的后训练冒险路径（交互式流程图） %}

## 一、后训练指南针：从“预测文本”到混合推理引擎

### 1.1 Why → What → How 战略决策树

在投入 GPU 算力启动后训练之前，工程团队必须先穿透三层决策门控：

1. **Why（立项合理性校验）**：区分研究驱动（探索 RL 边界）、生产驱动（大模型蒸馏降延迟）与战略开源（填补生态空白）。动手前必须通过三项硬门槛检查：**开源 Hub 现成模型是否已够用** → **是否持有高信噪比领域数据** → **是否具备可量化的成功指标**。
2. **What（能力目标拆解）**：明确优先级——指令严格遵循、多角色可控切换、数学/代码/Agent 深度推理，或多语言一致性。
3. **How（配方组合）**：统筹监督微调（SFT）、偏好优化（PO）、强化学习（RL）、数据策展与分层评测五大模块。

针对 **SmolLM3-3B**，团队的落地定位极为清晰：打造在 3B 规模上与 Qwen3-1.7B / 4B 并肩帕累托前沿的**完全开源混合推理模型（Hybrid Reasoning Model）**——通过系统提示词中的 `/think` 与 `/no_think` 轻量指令动态切换“深度分步推理”与“低延迟直接作答”，并确保**多语言推理、工具调用与长上下文能力**同步在线。

### 1.2 预训练消融 vs. 后训练消融的工程范式差异

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>预训练小规模消融（Pretraining Ablation）</h4>

    - **缩减维度**：同时缩小模型参数量（如 1B/3B 替代 70B）与数据量（如 30B–100B tokens）。
    - **假设前提**：架构与数据配比的排序在不同模型规模间具有较强单调可迁移性（Scaling Laws）。
  </div>
  <div markdown="1" class="compare-card">
    <h4>后训练小规模消融（Post-Training Ablation）</h4>

    - **缩减维度**：缩小数据集规模、采用**更简单的算法**（先 SFT 再 PO/RL），但**几乎从不更换更小的基座模型**。
    - **原因**：后训练行为对具体基座的预训练分布极度敏感，且单次 3B SFT 基线在 8×H100 上仅需 30–90 分钟，可直接针对目标基座快速迭代。
    - **唯一例外**：使用 Hub 现成开源基座时，需对不同候选基座做横向消融（同等参数量下 1T vs. 10T 预训练基座差异悬殊）。
  </div>
</div>

## 二、评测先行（Evaluation-First）与小样本方差的统计学机制

### 2.1 五层评测体系与 SmolLM3 核心基准矩阵

打造实用型助手（能处理歧义指令、分步规划、写代码、调用工具；3B 可胜任，1B 以下通常陡降<d-footnote>超小模型能否借助工具调用突破参数容量瓶颈仍是前沿方向，参见 [LiquidAI LFM2-1.2B-Tool](https://huggingface.co/LiquidAI/LFM2-1.2B-Tool)。</d-footnote>），需要沿用“单调性、低噪声、高于随机基线、排序一致”原则搭建五层评测防线（详见 [LLM Evaluation Guidebook](https://github.com/huggingface/evaluation-guidebook/blob/main/yearly_dives/2025-evaluations-for-useful-models.md)）：

| 评测层级 | 核心目标 | 代表基准与工程取舍 |
| --- | --- | --- |
| **1. 基础能力评测** | 测量单项硬核技能 | 科学知识：**GPQA Diamond**（小模型未饱和且快于 MMLU；SimpleQA 对小模型过难）；数学：**AIME25** / [MathArena](https://matharena.ai/)（MATH-500 对推理模型已饱和）；代码：**LiveCodeBench**（竞赛 Python，能迁移至通用编码；SWE-bench Verified 对 3B 过难）；多语言：**Global MMLU** + **MGSM** |
| **2. 综合任务评测** | 贴近上线真实工作流 | 长上下文：**RULER** / HELMET / OpenAI MRCR & GraphWalks（NIAH 过于浅层，参见[长上下文评测局限分析](https://nrehiew.github.io/blog/long_context/)）；指令遵循：**IFEval** / **IFBench**（缓解刷榜过拟合 Benchmaxxing<d-footnote>Benchmaxxing 指针对少数公开榜单过拟合刷分，导致真实任务表现受损。</d-footnote>）/ Multi-IF / MultiChallenge；对齐：**MixEval**（与 LMArena Elo 相关性最高）/ AlpacaEval / ArenaHard；工具调用：**BFCL v3** / **TAU-Bench** |
| **3. 防过拟合评测** | 检测泛化鲁棒性 | **GSMPlus**（对 GSM8k 施加扰动检验是否死记硬背） |
| **4. 内部定制评测** | 覆盖产品/特性盲区 | SmolLM3 自建多轮推理切换版 Multi-IF（**ThinkFollow**）；产品评测方法参见 [Hamel Husain 指南](https://hamel.dev/blog/posts/evals/) |
| **5. 体感评测与竞技场** | 捕捉定量指标盲区 | **Vibe Testing**（直接对话排障，发现系统提示词被全删的致命 Bug）；LMArena 众包偏好易受谄媚/华丽文风干扰，仅作低信噪比辅助参考 |

SmolLM3 最终采用的 9 项核心评测矩阵如下（同时并行监控预训练基准以防基础能力退化）：

| 评测基准 | 能力类别 | 题目数 $M$ | 评测指标 | 采样次数 $k$ | 最坏情况标准误差上界 $\mathrm{SE}_{\max}$ |
| --- | --- | --- | --- | --- | --- |
| AIME25 | 竞赛数学 | 30 | `avg@64` | 64 | $\approx 1.14\%$ |
| LiveCodeBench v4 (v5) | 竞赛编程 | 100 (268) | `avg@16` | 16 | $\approx 1.25\%$ (v4) / $0.76\%$ (v5) |
| GPQA Diamond | 研究生科学推理 | 198 | `avg@8` | 8 | $\approx 1.26\%$ |
| IFEval | 指令遵循 | 541 | Accuracy | 1 | $\approx 2.15\%$ |
| MixEval Hard | 偏好对齐 | 1,000 | Accuracy | 1 | $\approx 1.58\%$ |
| BFCL v3 | 工具调用 | 4,441 | Mixed | 1 | $\approx 0.75\%$ |
| Global MMLU (lite) | 多语言问答 | 590,000 (6,400) | Accuracy | 1 | $\approx 0.63\%$ (lite) |
| GSMPlus (mini) | 推理鲁棒性 | 10,000 (2,400) | Accuracy | 1 | $\approx 1.02\%$ (mini) |
| RULER | 长上下文检索 | 6,500 | Accuracy | 1 | $\approx 0.62\%$ |

<figure class="book-figure">
<iframe src="https://huggingface.co/datasets/HuggingFaceTB/post-training-benchmarks-viewer/embed/viewer/aime25/test" style="width:100%;height:560px;border:0;border-radius:6px;background:#fff;" loading="lazy"></iframe>
<figcaption>Hugging Face 交互式数据集浏览器：直接检查 SmolLM3 后训练核心评测基准的原始样题</figcaption>
</figure>

### 2.2 数学深度解析：小样本评测方差与 `avg@k` 降噪机理

为什么 AIME25 必须跑 `avg@64`、LiveCodeBench 跑 `avg@16`、GPQA 跑 `avg@8`，而 4,000 题以上的 BFCL/RULER 跑单次即可？用二项分布方差即可一眼看穿：

<div markdown="1" class="formula-card">
<div class="box-label">数学推导 · 评测估计量方差与采样倍数 $k$ 的定量关系</div>

设某基准包含 $M$ 道独立题目，待测模型（在给定温度 $T$ 与核采样策略下）解出第 $i$ 题的真实概率为 $p_i \in [0, 1]$。对每道题独立采样 $k$ 次，记第 $i$ 题第 $j$ 次采样的正确指示变量为 $X_{i,j} \sim \mathrm{Bernoulli}(p_i)$，则 `avg@k` 估计量定义为：

$$\hat{\mu}_k = \frac{1}{M}\sum_{i=1}^{M}\left(\frac{1}{k}\sum_{j=1}^{k} X_{i,j}\right)$$

其期望为无偏估计 $\mathbb{E}[\hat{\mu}_k] = \frac{1}{M}\sum_{i=1}^M p_i = \mu$。由于各题及各次采样条件独立，单次评测运行的**采样方差（Sampling Variance）**严格满足：

$$\mathrm{Var}(\hat{\mu}_k) = \frac{1}{M^2}\sum_{i=1}^{M}\frac{p_i(1-p_i)}{k} \le \frac{1}{M^2}\sum_{i=1}^{M}\frac{1}{4k} = \frac{1}{4Mk}$$

由此可得最坏情况（当 $p_i = 0.5$ 时）的标准误差上界：

$$\mathrm{SE}(\hat{\mu}_k) = \sqrt{\mathrm{Var}(\hat{\mu}_k)} \le \frac{1}{2\sqrt{Mk}}$$

**代入 AIME25（$M=30$）的实战对比**：
- **若采用单次采样（$k=1$）**：$\mathrm{SE}_{\max} = \frac{1}{2\sqrt{30}} \approx 9.13\%$，95% 置信区间宽度高达 $\pm 17.9\%$！此时两个检查点之间哪怕相差 8 个百分点，也完全可能只是随机采样波动。
- **采用 `avg@64`（$k=64$）**：采样标准误差缩小 $\sqrt{64} = 8$ 倍，降至 $\mathrm{SE}_{\max} = \frac{1}{2\sqrt{30 \times 64}} \approx 1.14\%$（95% 置信区间约 $\pm 2.2\%$），从而使 3–5 分的真实算法增益具备统计显著性！
- 注意对比 **为什么消融选 `avg@k` 而非 `pass@k`**：`pass@k` $= 1 - (1-p_i)^k$ 衡量的是“$k$ 次里至少蒙对一次”的探索上界，但对单次采样分布头部概率不敏感且在高 $k$ 下容易趋近饱和；`avg@k` 则是期望单次准确率的低方差无偏估计，与用户单次调用体验严格对齐。
</div>

{% details 自测推导：为什么 SmolLM3 为 AIME25 (M=30)、LiveCodeBench v4 (M=100)、GPQA (M=198) 分别设置了 k=64、16、8？ %}
计算三者的**有效采样总次数乘积 $M \times k$**：
- **AIME25**：$M \times k = 30 \times 64 = 1,920 \implies \mathrm{SE}_{\max} \approx 1.14\%$
- **LiveCodeBench v4**：$M \times k = 100 \times 16 = 1,600 \implies \mathrm{SE}_{\max} \approx 1.25\%$
- **GPQA Diamond**：$M \times k = 198 \times 8 = 1,584 \implies \mathrm{SE}_{\max} \approx 1.26\%$

你会发现一个极度优雅的工程规律：**SmolLM3 团队将所有小题目集的有效样本量 $M \cdot k$ 统一校准在 $1,600 \sim 2,000$ 区间**，使所有核心推理基准的采样标准误差一致收敛在 **$\sim 1.1\% - 1.3\%$** 的可比精度量级，同时避免在题目数较大的数据集上白费采样算力！
{% enddetails %}

<div markdown="1" class="algorithm">
<div class="box-label">⚠️ 评测工程九条铁律 & 去污染红线</div>

1. **评测优先级最高**：SmolLM3 的惨痛教训是 RULER 直到发布前几天才上线；务必在预训练收尾前就与预训练团队对齐并配齐全部评测脚本。
2. **强制去污染（Decontamination）**：尤其在使用合成数据时，务必用 $n$-gram 匹配脚本（如 [Open-R1 `decontaminate.py`](https://github.com/huggingface/open-r1/blob/main/scripts/decontaminate.py)）剔除与基准重合的样本；警惕基座模型自带污染（例如 2025 年前发布的多数模型在 AIME25 上远逊于 AIME24）。
3. **验证/测试隔离**：如 Tulu 3 框架所倡导，消融期高频观测的榜单视为 Validation，保留 Held-Out 测试集用于终版报告。
4. **研发期用小子集提速**：用 LiveCodeBench v4（耗时减半且高度相关 v5）或 [tinyBenchmarks](https://arxiv.org/abs/2402.14992) 提速迭代。
5. **剥离思维链再打分**：推理模型送入评估器前必须剔除 `<think>...</think>`，否则会触发假阳性，或在 IFEval 长度约束（如“50 词以内的诗”）上被错误扣分。
6. **锁定 LLM Judge 版本**：固定裁判模型及精确版本号，优先使用开源权重 Judge 防止商业 API 退役导致历史对比失效。
7. **小题目集（$M < 2000$）强制 `avg@k`** 压低方差；同时保留自有业务“体感测试题”。
8. **新评测上线先复现公开成绩**：用若干已知模型验证误差在可接受范围内，杜绝后期大面积返工重评。
9. **遇疑必看原始输入输出**：永远第一时间 inspect 真实送入模型的 Prompt 与完整生成文本。
</div>

## 三、后训练框架生态与“为什么管线始于 SFT”

### 3.1 主流开源后训练框架能力矩阵

自研单文件玩具脚本虽有助于学习，但面对 RL 算法里极易出错的归一化/KL 细节（参见 [RLHF 37 个实现细节](https://arxiv.org/abs/2403.17031)）以及从 1B 扩展到 100B+ 参数的分布式需求，**选定成熟框架 + 维护内部 Fork 快速试错再 Upstream** 才是现代后训练团队的最优工程实践：

| 框架 | SFT | PO | RL | 多模态 | FullFT | LoRA | 分布式 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**TRL**](https://github.com/huggingface/trl)（SmolLM3 选用） | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| [**Axolotl**](https://github.com/axolotl-ai-cloud/axolotl) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| [**OpenInstruct**](https://github.com/allenai/open-instruct) | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ |
| [**Unsloth**](https://github.com/unslothai/unsloth) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| [**vERL**](https://github.com/volcengine/verl) | ✅ | ❌ | ✅ | ✅ | ✅ | ✅ | ✅ |
| [**Prime RL**](https://github.com/PrimeIntellect-ai/prime-rl) | ✅ | ❌ | ✅ | ❌ | ✅ | ✅ | ✅ |
| [**PipelineRL**](https://github.com/ServiceNow/PipelineRL) | ❌ | ❌ | ✅ | ❌ | ✅ | ✅ | ✅ |
| [**ART**](https://github.com/OpenPipe/ART/tree/main) | ❌ | ❌ | ✅ | ❌ | ❌ | ✅ | ❌ |
| [**TorchForge**](https://github.com/meta-pytorch/torchforge) | ✅ | ❌ | ✅ | ❌ | ✅ | ❌ | ✅ |
| [**NemoRL**](https://github.com/NVIDIA-NeMo/RL) | ✅ | ✅ | ✅ | ❌ | ✅ | ❌ | ✅ |
| [**OpenRLHF**](https://github.com/OpenRLHF/OpenRLHF) | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ |

### 3.2 为什么几乎所有后训练管线都始于 SFT？

尽管 DeepSeek-R1 引爆了开源界关于 RL 能否激发新能力的激辩（[Chu et al., 2025](https://huggingface.co/papers/2501.17161)；[Yue et al., 2025](https://huggingface.co/papers/2504.13837)），但从优化动力学看，SFT 依然是不可绕过的第一站：
- **算力成本低**：无需在线 rollout 生成与多模型协同推理，算力与时间仅为 RL 的极小零头；
- **梯度方差低、收敛极稳**：规避 RL 对奖励塑形（Reward Shaping）和超参数的极端敏感性；
- **为 PO/RL 铺设有效支撑集（Support）**：原始基座模型对目标对话协议和推理格式的生成概率极低，直接跑在线 RL 会因采样全错（零奖励信号）导致策略梯度消失；先用 SFT 拉升基础能力，后续 DPO/APO/GRPO 的边际收益才会大幅放大。
- **前沿特例（DeepSeek-R1-Zero）**：仅当处于最前沿、无更强教师模型可蒸馏且人工标注无法胜任超长推理时，才直接从基座启动纯 RL 以自主发现推理模式。

### 3.3 挑选基座模型的三维工程标准

1. **参数规模与部署预算匹配**：大模型仍具备更优样本效率与泛化能力，可在 [Hugging Face Hub](https://huggingface.co/models?pipeline_tag=text-generation&num_parameters=min%3A0%2Cmax%3A32B&sort=trending) 按模态与规模筛选。
2. **Dense vs. MoE 架构权衡**：MoE 单 Token 激活算力低、适合大吞吐推理部署，但在后训练微调阶段易出现路由器（Router）负载漂移与专家过拟合；小参数量级下 **Dense 架构训练更稳、综合表现往往更强**。
3. **社区微调口碑**：优先考察该基座是否已孵化出大批高口碑衍生模型（结合 r/LocalLLaMA、Artificial Analysis、LMArena 交叉观察，警惕厂商针对榜单的刷榜行为）。实战中 **Qwen、Mistral、DeepSeek** 基座最为友好，其中 Qwen3 覆盖 0.6B–235B 全谱系，极利于跨规模迁移配方。

![在 Hugging Face Hub 按任务模态与参数规模筛选候选基座模型](/assets/images/Screenshot_2025-10-24_at_09_37_24_2961384e-bcac-8055-9e8e-ffbd3a1aa368.png)

## 四、混合推理 Chat Template、数据配比与多轮状态机

### 4.1 对话模板（Chat Template）协议矩阵与推理引擎耦合

设计或挑选对话模板时必须提前锁定四个系统约束：**System Role 自定义支持**、**结构化工具调用协议**、**`<think>...</think>` 推理隔离与多轮历史策略**、以及**与 vLLM / SGLang 专用解析器的原生兼容性**<d-footnote>参见 vLLM [推理](https://docs.vllm.ai/en/v0.10.1.1/features/reasoning_outputs.html)/[工具](https://docs.vllm.ai/en/v0.10.1.1/features/tool_calling.html)解析器与 SGLang [推理](https://docs.sglang.io/advanced_features/separate_reasoning.html)/[工具](https://docs.sglang.io/advanced_features/tool_parser.html)解析器；Transformers 近期也推出了[统一响应解析器](https://huggingface.co/docs/transformers/main/en/chat_response_parsing)。</d-footnote>：

| 对话模板 | 自定义 System | 工具调用 | 推理模式 | 推理引擎兼容 | 工程特征 |
| --- | --- | --- | --- | --- | --- |
| ChatML | ✅ | ✅ | ❌ | ✅ | 简洁通用，适合作为中期训练及常规 SFT 默认起点 |
| Qwen3 | ✅ | ✅ | <u>✅</u> | ✅ | 混合推理模板，多轮默认丢弃历史 `<think>` |
| DeepSeek-R1 | ❌ | ❌ | ✅ | ✅ | 自动以 `<think>` 预填充推理前缀 |
| Llama 3 | ✅ | ✅ | ❌ | ✅ | 内置 Python 解释器等工具规范 |
| Gemma 3 | ✅ | ❌ | ❌ | ❌ | System 指令拼接在首轮 User 消息中 |
| Command A Reasoning | ✅ | ✅ | ✅ | ❌ | 单模型绑定多套模板 |
| gpt-oss | ✅ | ✅ | ✅ | ✅ | 基于 [Harmony 响应格式](https://cookbook.openai.com/articles/openai-harmony)，功能完备但偏复杂 |

**关键分歧：多轮历史思考 Token 保留还是丢弃？** Qwen3 与 OpenAI 推理模型在多轮对话中仅保留最后一轮的推理链、丢弃历史轮次思考内容（见下图）。这在**在线推理阶段**可大幅节省 KV Cache 与上下文窗口，但在**SFT 训练阶段**会导致后轮回复缺失前轮推理状态的条件依赖。因此 SmolLM3 自研模板选择：**训练时跨轮保留思考 Token**，同时支持结构化/可覆写系统提示词、原生 Python Code Agents（`smolagents`）以及系统消息级 `/think` & `/no_think` 开关。

<figure class="book-figure">
<svg viewBox="0 0 820 230" width="100%" style="max-width:820px;display:block;margin:0 auto;font-family:system-ui,-apple-system,sans-serif;" role="img" aria-label="多轮对话历史思考内容丢弃示意图">
  <defs>
    <marker id="arr-turn-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/>
    </marker>
  </defs>
  <rect x="14" y="18" width="145" height="190" rx="10" fill="none" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4 3"/>
  <text x="86" y="40" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">第 1 轮（Turn 1）</text>
  <rect x="30" y="56" width="113" height="44" rx="7" fill="#dcfce7" stroke="#22c55e" stroke-width="1.8"/>
  <text x="86" y="83" text-anchor="middle" font-size="12" font-weight="700" fill="#166534">INPUT（输入）</text>
  <rect x="30" y="128" width="113" height="44" rx="7" fill="#dbeafe" stroke="#3b82f6" stroke-width="1.8"/>
  <text x="86" y="155" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">OUTPUT（输出）</text>
  <text x="86" y="192" text-anchor="middle" font-size="10.5" fill="#64748b">（历史推理已丢弃）</text>

  <rect x="200" y="18" width="145" height="190" rx="10" fill="none" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4 3"/>
  <text x="272" y="40" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">第 2 轮（Turn 2）</text>
  <rect x="216" y="56" width="113" height="44" rx="7" fill="#dcfce7" stroke="#22c55e" stroke-width="1.8"/>
  <text x="272" y="83" text-anchor="middle" font-size="12" font-weight="700" fill="#166534">INPUT（输入）</text>
  <rect x="216" y="128" width="113" height="44" rx="7" fill="#dbeafe" stroke="#3b82f6" stroke-width="1.8"/>
  <text x="272" y="155" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">OUTPUT（输出）</text>
  <text x="272" y="192" text-anchor="middle" font-size="10.5" fill="#64748b">（历史推理已丢弃）</text>

  <rect x="386" y="18" width="420" height="190" rx="10" fill="none" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4 3"/>
  <text x="596" y="40" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">第 3 轮（当前轮次 · Turn 3）</text>
  <rect x="402" y="56" width="96" height="44" rx="7" fill="#dcfce7" stroke="#22c55e" stroke-width="1.8"/>
  <text x="450" y="83" text-anchor="middle" font-size="12" font-weight="700" fill="#166534">INPUT</text>
  <rect x="402" y="128" width="96" height="44" rx="7" fill="#f1f5f9" stroke="#64748b" stroke-width="1.5"/>
  <text x="450" y="148" text-anchor="middle" font-size="11.5" font-weight="700" fill="#334155">REASONING</text>
  <text x="450" y="163" text-anchor="middle" font-size="10" fill="#64748b">&lt;think&gt;...&lt;/think&gt;</text>
  <rect x="526" y="128" width="102" height="44" rx="7" fill="#dbeafe" stroke="#3b82f6" stroke-width="1.8"/>
  <text x="577" y="155" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">OUTPUT</text>
  <rect x="682" y="128" width="110" height="44" rx="7" fill="#fee2e2" stroke="#ef4444" stroke-width="2.2"/>
  <text x="737" y="148" text-anchor="middle" font-size="11" font-weight="700" fill="#991b1b">TRUNCATED</text>
  <text x="737" y="163" text-anchor="middle" font-size="10.5" font-weight="600" fill="#991b1b">上下文截断</text>

  <line x1="143" y1="78" x2="213" y2="78" stroke="#64748b" stroke-width="1.8" marker-end="url(#arr-turn-g)"/>
  <line x1="143" y1="150" x2="213" y2="90" stroke="#64748b" stroke-width="1.5" marker-end="url(#arr-turn-g)"/>
  <line x1="329" y1="78" x2="399" y2="78" stroke="#64748b" stroke-width="1.8" marker-end="url(#arr-turn-g)"/>
  <line x1="329" y1="150" x2="399" y2="90" stroke="#64748b" stroke-width="1.5" marker-end="url(#arr-turn-g)"/>
  <line x1="450" y1="100" x2="450" y2="124" stroke="#64748b" stroke-width="1.8" marker-end="url(#arr-turn-g)"/>
  <line x1="498" y1="150" x2="522" y2="150" stroke="#64748b" stroke-width="1.8" marker-end="url(#arr-turn-g)"/>
  <line x1="628" y1="150" x2="678" y2="150" stroke="#ef4444" stroke-width="1.8" stroke-dasharray="4 2" marker-end="url(#arr-turn-g)"/>
  <text x="655" y="120" text-anchor="middle" font-size="10" font-weight="700" fill="#dc2626">✂️ 窗口上限</text>
</svg>
<figcaption>Qwen3 与 OpenAI 推理模型的多轮推理上下文截断机制 vs. SmolLM3 训练期保留策略</figcaption>
</figure>

<figure class="book-figure">
<iframe src="https://huggingfacejs-chat-template-playground.hf.space?modelId=HuggingFaceTB%2FSmolLM3-3B&example=hello-world" style="width:100%;height:650px;border:0;border-radius:6px;background:#fff;" loading="lazy"></iframe>
<figcaption>实时调试 SmolLM3 Chat Template：修改 JSON 中的 <code>enable_thinking</code> 或附加 <code>/no_think</code> 观察渲染输出</figcaption>
</figure>

### 4.2 基线数据集配比：Token 权重与跨模式成对构造

挑选初版基线数据需看重真实对话质量（如 OpenHermes-2.5 与自建 [Everyday Conversations](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k)），而非盲信纯理科榜单数据集（例如初代 SmolLM 用 WebInstructFull 导致“How are you?”回复数学公式）。参照 Llama 3 技术报告的细粒度统计规范，SmolLM3 混合推理基线配比如下：

<span id="sft-datasets"></span>

| 数据集 | 模式 | 样本数 | 样本占比 (%) | Token 数 (M) | Token 占比 (%) | 平均总 Token | 上下文均值 | 回复均值 | 轮次均值 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Everyday Conversations | `/no_think` | 2,260 | 2.3 | 0.6 | 0.8 | 260.2 | 222.3 | 94.0 | 7.8 |
| SystemChats 30k | `/no_think` | 33,997 | 35.2 | 21.5 | 28.2 | 631.9 | 422.8 | 267.7 | 6.3 |
| Tulu 3 SFT Personas IF | `/no_think` | 29,970 | 31.0 | 13.3 | 17.5 | 444.5 | 119.8 | 380.7 | 2 |
| Everyday Conversations (Qwen3-32B) | `/think` | 2,057 | 2.1 | 3.1 | 4.1 | 1,522.4 | 376.8 | 1,385.6 | 4 |
| SystemChats 30k (Qwen3-32B) | `/think` | 27,436 | 28.4 | 29.4 | 38.6 | 1,070.8 | 84.6 | 1,042.7 | 2 |
| s1k-1.1 | `/think` | 835 | 0.9 | 8.2 | 10.8 | 8,859.3 | 370.9 | 9,728.5 | 2 |
| **合计（Total）** | - | **96,555** | **100.0** | **76.1** | **100.0** | **2,131.5** | **266.2** | **2,149.9** | **4.0** |

<div markdown="1" class="intuition-box">
<div class="box-label">数据配比的两条硬核工程法则</div>

1. **按 Token 预算而非样本条数配比**：`s1k-1.1` 仅占 0.9% 的样本数，却因平均回复长达 9,728.5 Token 而占据了 **10.8%** 的总 Token 量（高达 **12× 长度杠杆**）。若按样本数盲配，长思维链子集会迅速垄断梯度更新。
2. **混合推理需要平行成对数据（Paired Data）**：对同一批对话（如 Everyday Conversations 与 SystemChats 30k）同时构造 `/no_think` 与 `/think` 两个版本，才能让模型清晰分离模式控制信号与内容语义。
</div>

### 4.3 Baby Baselines 实测、“裂脑效应”与两起关键排障

在 8×H100 上以标准基线配置（FullFT、`LR=1e-5`、有效 `Batch Size=128`、1 Epoch、无 Packing、Instruct 截断 8,192 / 其余 32,768，单次 30–90 分钟；大规模场景可结合 LoRA、FSDP2/ZeRO-3、Context Parallelism 与 FlashAttention/Liger Kernels 降显存）分别训练 **Instruct**、**Thinking** 与 **Hybrid** 三个基线：

{% embed embeds/e44_d3-sft-baby-baseline.html 450 早期基线实验：Instruct、Thinking 与 Hybrid 数据配比在各基准及推理模式下的表现对比 %}

实验发现混合推理模型存在**“裂脑效应（Split Brain）”**：一种模式的数据配比对另一模式的分数几乎零干扰，但在 LiveCodeBench v4 与 IFEval 上 Hybrid 带来了跨模式协同增益。

**排障案例 1：Vibe Testing 揪出 `custom_instructions: None` 静默灾难**
自动评测一切正常，但人工让模型扮演海盗时完全失效：

![通过人工体感测试（Vibe Testing）发现角色指令失效的调试对话截图](/assets/images/Screenshot_2025-09-26_at_22_36_40_27a1384e-bcac-8063-94e0-f1c689e7d9b9.png)

根因在于预处理脚本将全部训练样本的 `chat_template_kwargs["custom_instructions"]` 误设为了 `None`——导致所有 SystemChats 角色设定样本在渲染时退回默认提示词 `"You are a helpful AI assistant named SmolLM..."`，模型被迫学会“在无系统指令下中途随机切换人设”。修复该 Bug 虽未改变公开榜单分数，却彻底恢复了系统指令可控性。

**排障案例 2：单轮推理无法外推至多轮（ThinkFollow → IFThink）**
基于 Multi-IF 随机插入 `/think` 与 `/no_think` 构造内部评测 **ThinkFollow** 后，基线在首轮之后的模式切换几乎彻底崩盘：

{% embed embeds/e45_d3-sft-think-follow-0.html 450 ThinkFollow 多轮推理切换评测（加入 IFThink 之前）：基线模型在首轮之后几乎完全失效 %}

团队以 Tulu 3 IF 单轮指令为种子，用 Qwen3-32B 扩展多轮可验证约束及逐轮思维链，构建 **IFThink** 数据集（见下流程图）并并入基线，一举拉升多轮切换准确率：

<figure class="book-figure">
<svg viewBox="0 0 760 360" width="100%" style="max-width:760px;display:block;margin:0 auto;font-family:system-ui,-apple-system,sans-serif;" role="img" aria-label="IFThink 多轮推理合成数据构建流程图">
  <defs>
    <marker id="arr-if-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/>
    </marker>
  </defs>
  <rect x="275" y="14" width="210" height="42" rx="8" fill="#ffe4dc" stroke="#f97316" stroke-width="1.8"/>
  <text x="380" y="40" text-anchor="middle" font-size="13" font-weight="700" fill="#9a3412">Tulu 3 IF 数据集</text>
  <rect x="75" y="88" width="180" height="42" rx="8" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.5"/>
  <text x="165" y="114" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e293b">单轮初始提示词</text>
  <rect x="445" y="88" width="210" height="42" rx="8" fill="#ffe4dc" stroke="#f97316" stroke-width="1.8"/>
  <text x="550" y="114" text-anchor="middle" font-size="12.5" font-weight="700" fill="#9a3412">可验证指令约束类型集合</text>
  <rect x="425" y="156" width="250" height="42" rx="8" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.5"/>
  <text x="550" y="182" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b">用 Qwen3-32B 扩展后续轮次指令</text>

  <rect x="40" y="216" width="680" height="62" rx="10" fill="none" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4 3"/>
  <text x="56" y="232" font-size="11" font-weight="700" fill="#64748b">多轮提示词序列（Multi-turn prompts）</text>
  <rect x="75" y="238" width="175" height="32" rx="6" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.4"/>
  <text x="162" y="259" text-anchor="middle" font-size="12" font-weight="600" fill="#1e40af">第 1 轮提示（Turn 1）</text>
  <rect x="292" y="238" width="175" height="32" rx="6" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.4"/>
  <text x="380" y="259" text-anchor="middle" font-size="12" font-weight="600" fill="#1e40af">第 2 轮提示（Turn 2）</text>
  <rect x="510" y="238" width="175" height="32" rx="6" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.4"/>
  <text x="597" y="259" text-anchor="middle" font-size="12" font-weight="600" fill="#1e40af">第 3 轮提示（Turn 3）</text>

  <rect x="115" y="302" width="315" height="42" rx="8" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.5"/>
  <text x="272" y="328" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e293b">用 Qwen3-32B 逐轮生成推理轨迹</text>
  <rect x="505" y="302" width="180" height="42" rx="8" fill="#d1fae5" stroke="#10b981" stroke-width="2"/>
  <text x="595" y="328" text-anchor="middle" font-size="13.5" font-weight="700" fill="#065f46">IFThink 数据集</text>

  <path d="M 330 56 L 165 86" fill="none" stroke="#64748b" stroke-width="1.6" marker-end="url(#arr-if-g)"/>
  <path d="M 430 56 L 550 86" fill="none" stroke="#64748b" stroke-width="1.6" marker-end="url(#arr-if-g)"/>
  <line x1="550" y1="130" x2="550" y2="153" stroke="#64748b" stroke-width="1.6" marker-end="url(#arr-if-g)"/>
  <line x1="165" y1="130" x2="165" y2="235" stroke="#64748b" stroke-width="1.6" marker-end="url(#arr-if-g)"/>
  <path d="M 510 198 L 385 235" fill="none" stroke="#64748b" stroke-width="1.6" marker-end="url(#arr-if-g)"/>
  <path d="M 580 198 L 597 235" fill="none" stroke="#64748b" stroke-width="1.6" marker-end="url(#arr-if-g)"/>
  <path d="M 162 270 L 220 299" fill="none" stroke="#64748b" stroke-width="1.6" marker-end="url(#arr-if-g)"/>
  <path d="M 380 270 L 290 299" fill="none" stroke="#64748b" stroke-width="1.6" marker-end="url(#arr-if-g)"/>
  <path d="M 597 270 L 365 299" fill="none" stroke="#64748b" stroke-width="1.6" marker-end="url(#arr-if-g)"/>
  <line x1="430" y1="323" x2="501" y2="323" stroke="#10b981" stroke-width="2" marker-end="url(#arr-if-g)"/>
</svg>
<figcaption>IFThink 多轮指令与推理轨迹合成管线</figcaption>
</figure>

{% embed embeds/e46_d3-sft-think-follow-1.html 450 ThinkFollow 多轮推理切换评测（加入 IFThink 之后）：多轮 /think 与 /no_think 切换准确率大幅跃升 %}

## 五、SFT Token 损失掩码：梯度信噪比与分布式归一化陷阱

在多轮对话 SFT 中，仅对助手回复 Token 计算损失（Assistant-Only Loss Masking）能防止模型浪费参数容量去拟合用户提问的分布。在 TRL 中，只需在 Jinja 模板内使用 `{% generation %} ... {% endgeneration %}` 包裹助手轮次，并通过 `apply_chat_template(..., return_assistant_tokens_mask=True)` 自动生成二值掩码 `assistant_masks`（用户 Token 为 `0`，助手 Token 为 `1`）：

{% embed embeds/e47_input-labels-training.html 450 用户轮次掩码示意图：仅对助手回复 Token 计算交叉熵损失 %}

```jinja
{%- for message in messages -%}
  {%- if message.role == "user" -%}
    {{ "<|im_start|>" + message.role + "\n" + message.content + "<|im_end|>\n" }}
  {%- elif message.role == "assistant" -%}
{% generation %}
{{ "<|im_start|>assistant" + "\n" + message.content + "<|im_end|>\n" }}
{% endgeneration %}
  {%- endif %}
{%- endfor %}
```

<div markdown="1" class="formula-card">
<div class="box-label">数学推导 · Assistant-Only SFT 损失函数与梯度累积归一化陷阱</div>

给定一条含 $T$ 个 Token 的多轮序列 $x = (x_1, \dots, x_T)$ 及二值掩码 $m_t \in \{0, 1\}$（在 PyTorch `CrossEntropyLoss(ignore_index=-100)` 中将 $m_t=0$ 位置的 label 置为 `-100`），单序列的掩码负对数似然（NLL）损失为：

$$\mathcal{L}_{\text{seq}}(\theta) = -\frac{1}{\sum_{t=1}^{T} m_t}\sum_{t=1}^{T} m_t \log P_\theta(x_t \mid x_{<t})$$

**关键系统工程陷阱（Gradient Accumulation / DP 梯度偏差）**：
假设一个全局 Batch 由 $G$ 个 micro-batch 组成，第 $g$ 个 micro-batch 含 $N_g = \sum_{t} m_{g,t}$ 个有效助手 Token。在混合推理语料中，$N_g$ 的跨度高达两个数量级（如 Everyday Conversations 平均回复仅 $94$ Token，而 s1k-1.1 高达 $9,728$ Token）。

- **错误实现（Mean of Means）**：每个 micro-batch 先除以各自的 $N_g$，再跨 $G$ 个累积步或 $R$ 个 DP Rank 简单取平均：
  $$\nabla_\theta \mathcal{L}_{\text{biased}} = -\frac{1}{G}\sum_{g=1}^{G} \frac{1}{N_g}\sum_{t: m_{g,t}=1} \nabla_\theta \log P_\theta(x_{g,t}\mid x_{g,<t})$$
  此时短回复中每个 Token 获得的梯度权重是长 CoT 中单个 Token 的 **$\sim 100\times$**！导致模型严重偏向短样本、梯度方差剧增。
- **正确实现（Global Active Token Normalization）**：跨所有累积步与 DP Rank 汇总有效 Token 总数 $N_{\text{global}} = \sum_{g=1}^{G} N_g$，统一按总有效 Token 归一化：
  $$\nabla_\theta \mathcal{L}_{\text{exact}} = -\frac{1}{N_{\text{global}}}\sum_{g=1}^{G}\sum_{t: m_{g,t}=1} \nabla_\theta \log P_\theta(x_{g,t}\mid x_{g,<t})$$

在 SmolLM3 消融中，开启用户掩码在 **IFEval** 上收益最明显：从信息论角度看，它消除了模型复读用户约束指令的隐式激励，将全部 KL 散度优化预算集中于策略条件分布 $P_\theta(y \mid x_{\text{sys}}, x_{\text{user}})$。
</div>

{% embed embeds/e48_d3-sft-mask-turns.html 450 用户轮次掩码（Assistant-Only Loss Masking）在各评测基准及推理模式上的消融对比 %}

{% details 推导自测：为什么必须把结束符 `<|im_end|>` 包含在 `generation` 掩码块内，而不能只包裹正文？ %}
如果将 `<|im_end|>` 排除在损失掩码之外（$m_{\text{eos}} = 0$），模型在训练期间永远不会收到关于“何时输出停止符”的监督梯度！推理时模型就会失去终止感，陷入无限续写、甚至自行虚构下一轮 `<|im_start|>user` 对话的严重退化。同理，当助手回复以 `<think>...</think>` 开头时，必须完整覆盖 `<think>` 标签与闭合 `</think>` 标签，模型才能学会精准控制思考长度并切换至最终回答。
{% enddetails %}

## 六、序列打包（Sequence Packing）：吞吐加速、跨样本污染与步数坍缩数学

变长 SFT 数据不经打包直接按 `max_length` 填充，会造成惨重的算力空转。TRL 采用 **Best-Fit Decreasing (BFD)** 装箱算法（[论文](https://huggingface.co/papers/2404.10830)），将多条样本紧凑拼接进定长序列槽中，同时尽量避免文档被跨批截断：

{% embed embeds/e49_data-packing.html 450 序列打包（Best-Fit Decreasing Packing）对比常规填充（Padding）示意图 %}

<div markdown="1" class="formula-card">
<div class="box-label">数学推导 · Packing 吞吐加速比、跨样本注意力污染与步数坍缩（Step Collapse）</div>

**1. 有效 Token 利用率（Packing Efficiency）与吞吐增益**
设最大序列长度 $L_{\max}$，数据集样本均长 $\bar{l}$。不打包时，若直接静态 Padding 至 $L_{\max}$，有效算力占比仅为：

$$\eta_{\text{pad}} = \frac{\bar{l}}{L_{\max}}$$

代入 SmolLM3 基线表数据（$\bar{l} = 2,131.5$，$L_{\max} = 32,768$），不打包时 $\eta_{\text{pad}} \approx 6.5\%$——超过 **93%** 的矩阵乘加（GEMM）算力都白白消耗在了无意义的 `<pad>` Token 上！启用 BFD Packing 后，有效利用率跃升至 $\eta_{\text{pack}} \approx 95\%\text{–}99\%$。计入长序列注意力 $O(L^2)$ 二次项与 FlashAttention Varlen 内核开销后，SmolLM3 实测端到端获得 **3–5× 训练吞吐加速**，单步有效 Token 数最高提升 **33×**。

**2. 跨样本注意力污染（Cross-Sample Attention Contamination）与 Varlen 块对角掩码**
假设序列 $A$（长度 $L_A$）与序列 $B$（长度 $L_B$）被拼接为 $[x^A; x^B]$：
- **朴素拼接的污染缺陷**：若沿用标准下三角因果掩码与连续位置编码，则序列 $B$ 的第 $t$ 个 Token 会同时 Attend 到整个序列 $A$，使优化目标从 $P_\theta(x_t^B \mid x_{<t}^B)$ 畸变为 $P_\theta(x_t^B \mid x^A, x_{<t}^B)$，且 $B$ 的 RoPE 位置索引被迫从 $L_A$ 偏移而非从 $0$ 开始。
- **零污染系统解法**：向 FlashAttention2/3 的 `flash_attn_varlen_func` 传入累计序列边界数组 `cu_seqlens = [0, L_A, L_A + L_B, ...]`，在 SRAM 分块计算阶段隐式施加**块对角因果掩码（Block-Diagonal Causal Mask）**并按样本重置 `position_ids` 归零——既零跨样本污染，又避免在 HBM 中物化 $O(L_{\max}^2)$ 的 2D 注意力掩码张量！

**3. 步数坍缩方程（Step Collapse）——为何 Packing 后大 Batch 会掉点？**
固定数据集总有效 Token 数 $D_{\text{tok}}$、每轮训练 $E$ 个 Epoch、每步序列条数为 $B_{\text{seq}}$，则总梯度更新步数为：

$$S_{\text{steps}} = \frac{E \cdot D_{\text{tok}}}{B_{\text{seq}} \cdot L_{\max} \cdot \eta}$$

当 $\eta$ 从 $\eta_{\text{pad}} \approx 0.03\text{–}0.065$ 猛增至 $\eta_{\text{pack}} \approx 0.96$ 时，若**保持 `B_seq = 128` 不变**，单 Epoch 的优化器更新步数 $S_{\text{steps}}$ 会暴跌 **15–33 倍**！在 76.1M Token 的小基线数据集上，每步处理高达 $128 \times 32768 \times 0.96 \approx 4.03\text{M}$ Token，整个 Epoch 仅更新不到 **19 步**——模型严重欠拟合，这正是下图中 `BS=128` 时 Packing 在 IFEval 上大幅掉点、且 `BS > 32` 均分下滑的底层数学原因！
</div>

下面四张交互实验图完整印证了上述动力学规律（注：图 e50 中 `BS > 32` 后耗时曲线走平，因为 32 是单节点无需梯度累积的最大微批上限）：

{% embed embeds/e50_d3-sft-packing-runtime.html 450 Packing 与非 Packing 在基线数据集单 Epoch 训练耗时对比（随有效 Batch Size 变化） %}

{% embed embeds/e51_d3-sft-packing-tokens.html 450 Packing 与非 Packing 模式下每个优化步的平均有效（非填充）Token 数对比 %}

{% embed embeds/e52_d3-sft-packing-vs-no-packing.html 450 有效 Batch Size = 128 时 Packing 与非 Packing 在各基准评测上的分数对比 %}

{% embed embeds/e53_d3-sft-packing-vs-bs.html 450 启用 Packing 时不同有效 Batch Size 对平均基准表现的影响 %}

<div markdown="1" class="takeaway">
**Packing 工程选型守则**：
- **大规模 SFT（数亿至数十亿 Token）**：必开 Packing，同时按**全局每步 Token 数（Global Token Batch Size）**而非样本条数来设定 `batch_size`（例如将 `B_seq` 调小至 8–32 以维持足够更新步数），并确保底层开启 FlashAttention Varlen 块对角掩码。
- **小规模精调（如几万条人工精标数据）**：关闭 Packing 或显著减小有效 Batch Size，避免“步数坍缩”导致模型欠拟合。
</div>

{% details 自测计算：在 76.1M Token 基线数据集、L_max=32768、Packing 效率 η=0.95 下，BS=128 vs. BS=16 单 Epoch 分别更新多少步？ %}
- 当 $B_{\text{seq}} = 128$：每步有效 Token $\approx 128 \times 32768 \times 0.95 \approx 3.98\text{M}$，单 Epoch 总步数 $S = 76.1 / 3.98 \approx \mathbf{19}$ 步（连 AdamW 的二阶矩平滑和 Warmup 都刚过就训练结束了！）。
- 当 $B_{\text{seq}} = 16$：每步有效 Token $\approx 0.50\text{M}$，单 Epoch 总步数 $S = 76.1 / 0.50 \approx \mathbf{153}$ 步；若进一步扩展至 5 Epochs 则达 $\sim 765$ 步，优化充分度完全不同。
{% enddetails %}

## 七、学习率、训练轮数与优化器消融规律

### 7.1 学习率扫描：防止表征漂移与高难推理崩塌

与预训练相比，SFT 最优学习率通常低 **1 个数量级以上**：预训练基座已处于损失曲面的低谷区域，过大的步长会破坏底层知识表征（灾难性遗忘）。因为后训练成本低，可以直接在真实任务上沿对数网格 `[1e-6, 3e-6, 1e-5, 3e-5, 1e-4]` 做全量扫描；开启 Packing 时因单步梯度方差更小但步长冲击更集中，通常略微保守调低 LR 更稳妥：

{% embed embeds/e54_d3-sft-lr-scan.html 450 SFT 学习率扫描消融（1e-6 至 1e-4）对综合及单项推理基准的影响 %}

**核心洞察**：切勿只盯综合均分！拆开单项看，当学习率大于 `1e-5` 时，**AIME25 等高难推理指标呈断崖式下跌**；`3e-6` 与 `1e-5` 落在稳健最优带内。

### 7.2 Epoch 扩展与优化器一致性

消融期采用 **1 Epoch** 极速筛配方，定型后扩展至 **5 Epochs** 释放充分收敛收益：在扩展思考模式下，LiveCodeBench v4 在 5 Epochs 后相对单 Epoch 几乎**翻倍**：

{% embed embeds/e55_d3-sft-epoch-scan.html 450 SFT 训练轮数（1 至 5 Epochs）扩展扫描对各基准表现的影响 %}

在优化器选择上，**AdamW** 仍是后训练默认标准；但 Kimi [Moonlight](https://arxiv.org/abs/2502.16982) 的前沿实验提示：**若预训练采用了 Muon 等新型优化器，后训练沿用同一优化器能保持曲率预处理几何结构一致，取得更优表现**。

## 八、推理中期训练（Mid-Training）突破上限与 BF16 数值故障深度复盘

### 8.1 三阶段训练管线与蒸馏中期训练红利

当 SFT 数据调优触及天花板，或基座模型本身缺乏核心推理分布时，应当引入源自 ULMFiT、在 FAIR Code World Model 与 Phi-4-Mini-Reasoning 中大放异彩的**三阶段管线（通用预训练 → 领域中期训练 → 后训练）**：

{% embed embeds/e56_training-pipeline.html 450 现代 LLM 三阶段训练管线：通用预训练 → 中期训练（Mid-Training）→ 后训练 %}

参考 **Phi-4-Mini-Reasoning** 利用 DeepSeek-R1 蒸馏语料做中期训练的逐级跃升：

| 训练阶段 | AIME24 | MATH-500 | GPQA Diamond | 关键机制 |
| --- | --- | --- | --- | --- |
| **Phi-4-Mini 基座** | 10.0 | 71.8 | 36.9 | 通用预训练分布 |
| + 蒸馏中期训练 | 30.0 (+20.0) | 82.9 (+11.1) | 42.6 (+5.7) | **一次性奠定推理先验分布** |
| + 蒸馏微调（SFT） | 43.3 | 89.3 | 48.3 | 精细化任务与格式对齐 |
| + Rollout DPO | 50.0 | 93.6 | 49.0 | 离线偏好对比精修 |
| + RL（终版） | **57.5** | **94.6** | **52.0** | 在线策略探索突破上限 |

SmolLM3 据此设计了中期训练与 SFT 的数据源分层策略：

| 蒸馏推理数据源 | 教师模型 | 规模 | SmolLM3 分配阶段 | 工程设计意图 |
| --- | --- | --- | --- | --- |
| [**Llama-Nemotron-Post-Training**](https://huggingface.co/datasets/nvidia/Llama-Nemotron-Post-Training-Dataset)（R1 子集） | DeepSeek-R1 | 3.64M 样本 / 18.7B tokens | **Mid-Training** | 海量高密度推理先验注入 |
| [**OpenThoughts3-1.2M**](https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M) | QwQ-32B | 1.2M 样本 / 16.5B tokens | **Mid-Training** | 顶尖质量多领域推理补充 |
| [**Mixture of Thoughts**](https://huggingface.co/datasets/open-r1/Mixture-of-Thoughts) | DeepSeek-R1 | 350k 样本 | **留作最终 SFT** | 避免中期训练与终版 SFT 重复消费 |

> **关键模板防固化技巧**：中期训练（8 节点、5 Epochs、`LR=2e-5`、有效 `BS=128`）刻意采用通用的 **ChatML** 模板，防止在引入完整混合推理配方前就把 SmolLM3 专属模板过早“烧录”固化。

### 8.2 基础设施排障复盘：GPU 掉卡与 BF16 主权重下溢数学解析

中期训练长跑中遭遇了双连击故障——先是老旧节点 GPU 过热降频并频繁“掉卡（Falling off the bus）”，迫使作业反复拉起重启（每次变色即一次重启）：

![老旧集群 GPU 降频与硬件故障导致的频繁重启训练日志（每次颜色变化代表一次重启）](/assets/images/GtU8DnoWsAAruEG_28e1384e-bcac-8051-8122-ed6cacf8f632.png)

团队一度怀疑 DeepSpeed 压榨过猛，遂切向 Accelerate 普通 DataParallel——结果 Loss 曲线瞬间剧烈偏离正常收敛轨迹：

![从 DeepSpeed 切换至存在 BF16 主权重 Bug 的 Accelerate DataParallel 后训练 Loss 曲线出现剧烈偏差](/assets/images/Screenshot_2025-10-01_at_11_31_19_28e1384e-bcac-8005-8c5e-f0af3bf70372.png)

<div markdown="1" class="formula-card">
<div class="box-label">数值分析 · 为什么纯 BF16 更新（缺少 FP32 Master Weights）必然导致 Loss 畸变？</div>

Accelerate DataParallel 的 Bug 使权重与梯度直接以原生 **BF16** 存储并执行优化器更新。考察 IEEE 754 BF16 浮点格式（1 bit 符号 + 8 bit 指数 + **仅 7 bit 尾数**）：

- **机器精度（Unit Roundoff）**：$\epsilon_{\text{bf16}} = 2^{-7} \approx 7.81 \times 10^{-3}$，相邻可表示浮点数间距的一半（舍入阈值）为 $\frac{1}{2}\epsilon_{\text{bf16}}|w| \approx 3.91 \times 10^{-3}|w|$。
- **代入 SmolLM3 中期训练步长**：学习率 $\eta = 2 \times 10^{-5}$，在 AdamW 归一化更新方向 $|u_t| \sim O(1)$、权重典型量级 $|w| \sim 0.1 \text{–} 1.0$ 下，单步参数更新量：
  $$|\Delta w| = \eta |u_t| \approx 2 \times 10^{-5} \ll 3.91 \times 10^{-3} \cdot |w|$$
- **数值吞噬（Swamping / Underflow）**：当 $|\Delta w|$ 比相邻 BF16 刻度间距小两个数量级时，浮点加法 $\mathrm{fl}_{\text{bf16}}(w - \Delta w)$ 会直接舍入回原始 $w$，绝大多数微小梯度更新被**彻底归零吞噬**！唯有极少数异常大梯度才能跳过量化台阶，造成锯齿状参数跳跃与 Loss 剧烈偏离。
- **工业界标准解法**：DeepSpeed ZeRO / FSDP2 / Megatron / Nanotron 均强制在 **FP32**（23 bit 尾数，$\epsilon_{\text{fp32}} = 2^{-23} \approx 1.19 \times 10^{-7}$）中维护 **Master Weights** 与 AdamW 一二阶矩状态，仅在 Forward/Backward Tensor Core GEMM 前向下转型为 BF16。
</div>

团队最终切回 DeepSpeed（复盘认为对长周期任务直接用历经 11T 实战的 Nanotron 吞吐会更优），配合**高频远程 Checkpoint 推送 + 自动重启容错**跑完全程。

### 8.3 中期训练消融结论与决策红线

{% embed embeds/e57_d3-sft-mid-train.html 450 不同推理蒸馏语料（Llama-Nemotron、OpenThoughts3 及其混合）中期训练评测对比 %}

{% embed embeds/e58_d3-sft-base-vs-mid.html 450 从预训练基座 vs. 推理中期训练检查点出发执行相同 SFT 基线配比的效果对比 %}

<div markdown="1" class="takeaway">
**中期训练实战收益与边界总结**：
- **语料融合最优**：Llama-Nemotron 强于 OpenThoughts3，**两者混合效果最佳**。
- **跨模式震撼增益**：基于中期训练检查点执行相同 SFT 基线后，`/think` 模式下 AIME25 与 LiveCodeBench v4 几乎 **3× 跃升**，GPQA Diamond 暴涨 **+10 分**；甚至 `/no_think` 模式也在推理基准上获得了 **+4 至 +6 分**的溢出红利。
- **何时该做 vs. 何时跳过**：当基座缺乏某项底层核心技能（如长链条推理、小语种或代码世界模型）时，中期训练投入产出比极高；反之，若基座已具备核心能力、仅需调整回复风格或日常闲聊，则应跳过中期训练，将算力直接投入下一章的**偏好优化（DPO/APO）与在线强化学习（GRPO）**。
</div>
