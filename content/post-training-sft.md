> “一旦预训练完成，我们应该一天之内就能跑出一个 SFT 基线。”
> ——Lewis Tunstall，乐观的 LLM 专家

{% embed embeds/e43_post-training-adventure.html 450 选择你的后训练冒险路径（交互式流程图） %}

预训练赋予了 SmolLM3 原始的基础能力，但还没等 GPU 冷却下来，我们就踏入了模型能力的下一个前沿领域：**后训练（Post-Training）**。后训练涵盖监督微调（Supervised Fine-Tuning, SFT）、强化学习（Reinforcement Learning, RL）、模型合并（Model Merging）等一系列方法——所有这些技术的核心目标，都是跨越“一个能预测下一个词的模型”与“一个人类真正能用得上的模型”之间的鸿沟。如果说预训练是通过暴力算力把海量知识灌进权重参数，那么后训练就是把这些原始潜能雕琢成可靠、可控的工具。同样地，光鲜亮丽的后训练论文从不会记录那些深夜惊魂：GPU 过热“熔毁”、极其挑剔的数据配比，以及一个看似微不足道的对话模板（Chat Template）改动如何在下游评测基准上引发连锁反应。在本章中，我们将完整呈现团队如何在混乱复杂的后训练实践中一步步推进，将 SmolLM3 从一个强大的基座模型打造成最先进的混合推理模型（Hybrid Reasoner）。

<div markdown="1" class="intuition-box">
<div class="box-label">什么是混合推理模型（Hybrid Reasoning Model）？</div>

混合推理模型能够在两种截然不同的模式下运行：一种用于输出简洁、直接的回答，另一种用于展开深入的逐步推理（Step-by-Step Reasoning）。通常，运行模式由用户在系统提示词（System Message）中指定。参考 Qwen3 的做法，我们通过轻量级指令来显式控制模式：`/think` 触发扩展推理，而 `/no_think` 强制输出简洁答案。通过这种方式，用户可以根据场景自主决定让模型优先追求深度还是速度。
</div>

## 后训练指南针：Why → What → How

与预训练一样，后训练同样需要一个清晰的指南针，才能避免陷入无休止的研究空转与工程浪费。我们可以从以下三个问题来构建框架：

1. **为什么要做后训练（Why）？** 我们在[预训练指南针](../index.html)中总结的三大训练动机同样适用于后训练。例如，你可能想探索强化学习能否在现有模型上激发新的推理能力（研究驱动），或者为了降低推理延迟需要将大模型蒸馏为小模型（生产驱动），抑或发现某个垂直场景尚无优秀的开源模型而准备填补空白（战略开源）。两者的区别在于，后训练是在已有能力的基础上进行塑形，而非从零构建。但在启动 GPU 之前，请先问自己三个问题：
   - **你真的需要做后训练吗？** 如今许多开源权重模型在广泛任务上已能与闭源模型分庭抗礼，部分模型经过量化后甚至只需极低算力即可在本地运行。如果你只需要一个通用助手，直接从 [Hugging Face Hub](https://huggingface.co/models) 挑选一个开箱即用的模型可能就已经足够。
   - **你是否拥有高质量的领域专属数据？** 当你的目标是通用模型表现不佳的特定任务或垂直领域时，后训练的价值才最大。借助恰当的数据，你可以针对最核心的应用场景调校出更精准的模型输出。
   - **你能否量化衡量成功？** 如果没有清晰的评测标准，你根本无从判断后训练究竟是否带来了正向收益。

2. **后训练要达成什么目标（What）？** 这完全取决于你的优先级。你想要的是：
   - 一个严格遵循指令、极少跑题的利落执行者？
   - 一个能按需切换语气与角色的多面手助手？
   - 一个能攻克数学、代码或智能体（Agentic）难题的推理引擎？
   - 还是一个能流畅进行多语言对话的模型？

3. **如何实现这些目标（How）？** 这正是后训练配方（Recipe）大显身手的地方。我们将系统覆盖以下核心环节：
   - **监督微调（SFT）**：为模型注入核心基础能力；
   - **偏好优化（Preference Optimization, PO）**：直接从人类或 AI 的偏好反馈中学习；
   - **强化学习（RL）**：突破监督数据上限，进一步打磨可靠性与推理深度；
   - **数据策展（Data Curation）**：在数据多样性与高质量之间找到最佳平衡点；
   - **评测体系（Evaluation）**：持续追踪进展，并在早期及时捕获能力退化。

这个指南针能让混乱的后训练工程始终脚踏实地：*Why* 指明大方向，*What* 锚定优先级，*How* 则将愿景转化为可落地的训练闭环。

下面我们来看看 SmolLM3 是如何回答这三个问题的：

- **Why？** 对我们而言，“为什么”非常明确：我们刚刚训好了一个基座模型，必须在正式发布前完成高质量的后训练。与此同时，像 Qwen3 这样的混合推理模型正迅速流行，但展示如何训练混合推理模型的完全开源配方却凤毛麟角。SmolLM3 让我们有机会一举两得：既打造出一个面向真实场景的实用模型，又贡献一套完全开放的训练配方，在 3B 规模上与 Qwen3 的 1.7B 和 4B 模型并肩站在帕累托前沿（Pareto Front）。
- **What？** 我们立志训练一个契合 SmolLM3 自身优势的混合推理模型——核心在于确保推理质量在英语之外的多种语言上同样稳健。此外，由于真实世界的 AI 应用越来越依赖工具调用（Tool Calling）与长上下文工作流，这两项能力也成为我们后训练配方的硬性指标。
- **How？** 这正是本章及下一章其余部分要为你揭晓的全部内容！

正如预训练一样，后训练同样从最基础的评测和基线起步——因为每一个大模型都始于一次小规模消融实验。但两者在“如何做消融”上存在一个关键差异：在预训练中，“小规模”通常意味着更小的模型和更小的数据集；而在后训练中，“小规模”意味着**更小的数据集**和**更简单的算法**。我们几乎从不更换更小的基座模型来做后训练消融，因为后训练的行为对具体基座模型高度敏感，而且单次后训练实验本身足够短，完全可以直接在目标基座模型上快速迭代。<d-footnote>这条规则的主要例外在于：当你直接选用 Hugging Face Hub 上现成的基座模型时，对不同候选基座模型本身做消融是有意义的——因为哪怕参数量相同，用 1T Token 预训练出的模型与用 10T Token 预训练出的模型之间也存在天壤之别。</d-footnote>

现在，让我们从许多模型训练者拖到项目后期才想起、却至关重要的主题开始：**评测（Evals）**。

## 万事之先：评测先行于一切

与预训练相同，后训练的第一步就是确定一套恰当的评测集。由于当今绝大多数 LLM 最终都会被当作助手使用，我们发现把目标定为打造一个“真正好用”的模型，远比盲目追逐像 [ARC-AGI](https://arcprize.org/arc-agi) 这类抽象的“通用智能”榜单更有意义。那么，一个好用的助手至少需要具备哪些能力？至少应当能够：

- 妥善处理存在歧义的指令；
- 能够分步骤进行规划；
- 编写高质量代码；
- 在恰当的时机调用外部工具。

这些行为背后依赖的是推理能力、长上下文处理以及数学、代码和工具使用技能的综合协同。参数量小至 3B 甚至更小的模型依然可以胜任助手角色，不过通常一旦低于 1B，综合表现便会断崖式下跌。<d-footnote>一个有趣且仍待探索的开放性问题是：极小规模的模型能否通过工具调用来弥补自身参数容量的局限，从而成为切实可用的助手？关于这一方向的近期探索，可以参考 [LiquidAI 的 LFM2-1.2B-Tool](https://huggingface.co/LiquidAI/LFM2-1.2B-Tool) 系列模型。</d-footnote>

在 Hugging Face，我们采用一套分层评测体系，呼应了我们在[小规模消融实验章节](../small-ablations/)中详述的预训练评测四大原则：单调性（Monotonicity）、低噪声（Low Noise）、高于随机水平的有效信号（Above-Random Signal）以及排序一致性（Ranking Consistency）。

<div markdown="1" class="intuition-box">
<div class="box-label">保持你的评测集与时俱进</div>

随着模型能力不断跃升，值得关注的评测榜单也在持续演进。此处列举的评测基准反映了我们在 2025 年中期的关注重点。如需更全面地了解后训练评测体系，请参阅 [LLM Evaluation Guidebook（2025 实用模型评测指南）](https://github.com/huggingface/evaluation-guidebook/blob/main/yearly_dives/2025-evaluations-for-useful-models.md)。
</div>

评测后训练模型的方法多种多样，我们可以将其归纳为以下五大类别：

1. **基础能力评测（Capability Evals）**：这类评测聚焦于模型的核心单项技能：
   - **科学知识**：我们目前采用 GPQA Diamond 作为科学知识的主评测基准。该数据集由研究生难度的多项选择题构成。对于小模型而言，它远未饱和，比 MMLU 及其衍生榜单提供更清晰的区分信号，同时运行速度也快得多。另一个测试事实性的好工具是 SimpleQA（[论文](https://huggingface.co/papers/2411.04368)），不过受限于知识容量，小模型在该基准上往往举步维艰。
   - **数学能力**：如今衡量数学推理的主流基准是最新一届的 AIME（目前为 2025 年版）。MATH-500（[论文](https://arxiv.org/abs/2305.20050)）对小模型来说仍是不错的冒烟测试（Sanity Test），但对于推理模型而言已基本饱和。如需更全面的数学评测集，推荐使用 [MathArena](https://matharena.ai/) 提供的榜单。
   - **代码能力**：我们使用最新版本的 [LiveCodeBench](https://livecodebench.github.io/leaderboard.html) 追踪编程能力。虽然它主要面向竞赛编程题（且局限于 Python），但我们发现 LiveCodeBench 分数的提升确实能有效转化为更强的通用编程能力。[SWE-bench Verified](https://openai.com/index/introducing-swe-bench-verified/) 是更贴近真实工程的高阶代码基准，但对小模型而言难度过高，因此通常不纳入常规消融评测。
   - **多语言能力**：遗憾的是，测试模型多语言能力的优质选项并不多。我们目前主要依赖 Global MMLU（[论文](https://arxiv.org/abs/2412.03304)）覆盖目标核心语种，并搭配 MGSM（[论文](https://arxiv.org/abs/2210.03057)）检验多语言数学推理能力。

2. **综合任务评测（Integrated Task Evals）**：这类评测直接检验接近最终交付形态的综合能力：
   - **长上下文应用**：最常见的长上下文检索测试是“大海捞针（Needle in a Haystack, NIAH）”（[项目](https://github.com/gkamradt/LLMTest_NeedleInAHaystack)），即将一条随机事实（“针”）塞进长文档（“草堆”）中要求模型找回。然而 NIAH 过于浅层，难以区分真正的长上下文理解能力，因此社区推出了更全面的 RULER（[论文](https://arxiv.org/abs/2404.06654)）和 HELMET（[论文](https://arxiv.org/abs/2410.02694)）。近期 OpenAI 还发布了 [MRCR](https://huggingface.co/datasets/openai/mrcr) 和 [GraphWalks](https://huggingface.co/datasets/openai/graphwalks)，进一步拔高了长上下文评测的难度。<d-footnote>关于长上下文评测的局限性以及如何设计贴近真实场景的长上下文评测，推荐阅读这篇精彩的[专题博客](https://nrehiew.github.io/blog/long_context/)。</d-footnote>
   - **指令遵循（Instruction Following）**：IFEval（[论文](https://arxiv.org/abs/2311.07911)）是目前最流行的指令遵循评测集，通过自动脚本检验“可验证约束指令”。Ai2 推出的 IFBench（[论文](https://arxiv.org/abs/2507.02833)）在 IFEval 基础上扩展了更丰富的约束类型，有效缓解了近期模型发布中出现的刷榜（Benchmaxxing）现象<d-footnote>Benchmaxxing（刷榜过拟合）指刻意针对少数公开基准进行定向训练以刷出高分，却以牺牲真实世界任务表现为代价的做法。</d-footnote>。对于多轮对话中的指令遵循，我们推荐使用 Multi-IF（[论文](https://arxiv.org/abs/2410.15553)）或 MultiChallenge（[论文](https://arxiv.org/abs/2501.17399)）。
   - **人类偏好对齐（Alignment）**：衡量模型与用户意图的契合度，通常需要依靠人工标注或公开竞技场如 [LMArena](https://lmarena.ai/)，因为自由生成质量、回复风格和整体实用性很难用传统自动指标定量衡量。但由于人工评测成本极其高昂，社区普遍转向使用 LLM 作为人类偏好的裁判代理（LLM-as-a-Judge）。此类最具代表性的基准包括 AlpacaEval（[论文](https://arxiv.org/abs/2404.04475)）、ArenaHard（[论文](https://arxiv.org/abs/2406.11939)）以及 MixEval（[论文](https://arxiv.org/abs/2406.06565)），其中 MixEval 与 LMArena 人类 Elo 评分的相关性最高。
   - **工具调用（Tool Calling）**：[Berkeley Function Calling Leaderboard (BFCL)](https://gorilla.cs.berkeley.edu/leaderboard.html) 提供了全面的工具调用测试，不过也经常很快趋于饱和。TAU-Bench（[论文](https://arxiv.org/abs/2506.07982)）在模拟客服环境中测试模型使用工具解决用户实际问题的能力，目前也已成为广受认可的主流汇报指标。

3. **防过拟合评测（Overfitting Prevention Evals）**：为了检验模型是否对特定技能产生过拟合，我们在评测集中加入了鲁棒性与泛化能力测试，例如 GSMPlus（[论文](https://arxiv.org/abs/2402.19255)），它通过对 GSM8k（[论文](https://arxiv.org/abs/2110.14168)）原题施加多种扰动来考察模型是否依然能解决同等难度的问题。

4. **内部定制评测（Internal Evals）**：尽管公开基准能在模型研发期间提供有效信号，但它们绝无法替代针对特定能力自建的内部评测集，也无法替代领域专家的直接交互测试。例如在 SmolLM3 中，我们需要评估模型是否具备多轮推理切换能力，于是专门基于 Multi-IF 实现了一套内部变体来量化衡量。<d-footnote>如果你正在构建面向真实业务的 AI 产品，自建内部评测集尤为关键。具体方法论强烈推荐阅读 Hamel Husain 的精彩博文：[Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/)。</d-footnote>

5. **体感评测与竞技场（Vibe Evals & Arenas）**：同样重要的是，我们发现对中间检查点进行“体感测试（Vibe Testing）”（即亲自与模型多轮对话）是暴露微妙行为怪癖的必备手段——这些缺陷往往完全不会体现在自动评测分数中。正如后文所述，正是体感测试帮我们揪出了数据处理代码里把所有系统提示词删个精光的严重 Bug！人工偏好评测也可以规模化运行（例如广受欢迎的 LMArena），但众包人工评测往往比较脆弱（容易偏爱阿谀奉承和华丽辞藻而非真正实用），因此应当将其视为低信噪比辅助反馈。

<div markdown="1" class="algorithm">
<div class="box-label">⚠️ 务必对训练数据进行去污染（Decontaminate Your Training Data）</div>

依赖公开基准的一大风险在于模型极易对其产生过拟合——尤其是在使用合成数据生成与目标评测集相似的提示词和回复时。因此，在开始训练前，务必针对用来指导研发的所有评测集对训练语料执行去污染。你可以借助 [Open-R1 的 `decontaminate.py`](https://github.com/huggingface/open-r1/blob/main/scripts/decontaminate.py) 等基于 $n$-gram 匹配的脚本来完成这一步。
</div>

针对 SmolLM3，我们的目标是打造一个既能可靠遵循指令、又擅长数学与代码推理的混合推理模型，同时完整保留基座模型的多语言与长上下文检索优势。基于这一目标，我们最终敲定了如下评测矩阵：

| 评测基准（Benchmark） | 能力类别 | 题目数量 | 评测指标 |
| --- | --- | --- | --- |
| AIME25 | 竞赛级数学 | 30 | `avg@64` |
| LiveCodeBench v4（最终发布用 v5） | 竞赛级编程 | 100（268） | `avg@16` |
| GPQA Diamond | 研究生级科学推理 | 198 | `avg@8` |
| IFEval | 指令遵循 | 541 | Accuracy |
| MixEval Hard | 偏好对齐 | 1,000 | Accuracy |
| BFCL v3 | 工具调用 | 4,441 | Mixed |
| Global MMLU（验证阶段用 lite） | 多语言问答 | 590,000（6,400） | Accuracy |
| GSMPlus（验证阶段用 mini） | 推理鲁棒性 | 10,000（2,400） | Accuracy |
| RULER | 长上下文检索与理解 | 6,500 | Accuracy |

让我们通过下面的交互式数据集浏览器查看几道具体样题，直观感受这些评测集究竟在考察什么：

<figure class="book-figure">
<iframe src="https://huggingface.co/datasets/HuggingFaceTB/post-training-benchmarks-viewer/embed/viewer/aime25/test" style="width:100%;height:560px;border:0;border-radius:6px;background:#fff;" loading="lazy"></iframe>
<figcaption>Hugging Face 交互式数据集浏览器：预览 SmolLM3 后训练核心评测基准样题（可切换不同子集查看）</figcaption>
</figure>

你也可以直接前往[完整版交互浏览器](https://huggingface.co/datasets/HuggingFaceTB/post-training-benchmarks-viewer/embed/viewer)浏览各个基准中的题目类型。可以看到，这种跨领域的多样性确保我们在整个消融迭代过程中能够全方位监控模型的各项能力维度。

针对我们所处的 3B 模型规模，这套评测集的运行速度甚至快于训练本身，能够为我们提供切实可执行的反馈信号，让我们确信每一次分数跃升都源于真实能力提升而非采样噪声。与此同时，我们也持续追踪预训练阶段的核心基准（完整列表见[小规模消融实验章节](../small-ablations/)），以确保后训练不会导致基座模型原有能力发生明显退化。

<div markdown="1" class="algorithm">
<div class="box-label">⚠️ 评测建设优先级高于一切</div>

上面流畅的叙述听起来仿佛我们团队一开始就坐下来达成共识、配齐所有评测脚本后才按下训练启动键。但现实远比这混乱：面对紧迫的发布截止日期，我们在上述许多评测脚本尚未就绪时就匆忙启动了训练（例如 RULER 直到模型正式发布前几天才上线 🙈）。事后复盘，这是一个严重失误；我们本应早在基座模型预训练结束之前，就与预训练团队充分对齐哪些核心评测必须在后训练中持续保驾护航，并优先完成评测基础设施开发。换句话说：**评测体系建设，永远优先级最高！**
</div>

### 评测实战交战规则（Rules of Engagement）

在评测过数千个模型检查点之后，我们把血泪换来的核心经验凝练为以下九条准则：

- **研发期善用小子集提速**：例如 LiveCodeBench v4 与 v5 高度相关，但评测耗时直接减半。此外，也可以采用 tinyBenchmarks（[论文](https://arxiv.org/abs/2402.14992)）这类方法，自动筛选出能高保真还原全量基准分数的最小题目子集。
- **推理模型评分前必须剥离思维链（CoT）**：在进入自动打分器之前，务必将 `<think>...</think>` 思考过程从模型输出中剔除。这既能避免假阳性误判，也直接关系到 IFEval 这类基准的准确性——否则像“写一首 50 词以内的诗”这类字数约束会因计入思考过程而被直接判错。
- **固定 LLM Judge 的模型与具体版本**：如果评测依赖 LLM 裁判，务必锁死裁判模型及其精确版本号，以确保不同时间点的实验结果具有严格可比性。更理想的做法是使用开源权重模型作为裁判，避免商业 API 供应商下线旧版本导致历史实验无法复现。
- **警惕基座模型自带的数据污染**：例如，绝大多数在 AIME 2025 之前发布的模型在 AIME 2025 上的分数都显著低于 AIME 2024，这强烈暗示此前榜单存在某种程度的刷榜污染。
- **区分验证集（Validation）与测试集（Test）**：只要条件允许，请将消融实验期间频繁参考的评测集视为“验证集”，并单独保留一批从未参与调参决策的留出基准（Held-Out Benchmarks）用于最终发布报告——正如 Tulu 3 评测框架（[论文](https://arxiv.org/abs/2411.15124)）所倡导的那样。
- **始终保留一小套自有“体感测试题”**：针对你最在意的私有场景和业务任务准备小型人工核查题集，以防模型不知不觉对公开基准套件过拟合。
- **小题目集必须执行多次采样并汇报 `avg@k`**：对于题目数量较少（通常少于约 2,000 题）的评测集，务必对每道题独立采样 $k$ 次并汇报平均准确率 `avg@k`。这是压低采样方差、避免在研发中做出错误判断的关键手段。
- **新评测上线前必须先复现已知模型的公开分数**：每当实现一个新评测脚本时，先用几个已公开成绩的模型跑一遍，确认结果在合理误差范围内一致。如果跳过这一步，后续一旦发现评测脚本有 Bug，就不得不返工重评海量历史检查点，浪费惊人的时间与算力。
- **遇事不决，回到原始评测数据**：每当评测结果反常或令人困惑时，永远第一时间检查送入模型的原始 Prompt 与完整生成文本。

评测兵器既已备齐，接下来就该真正动手训练模型了！但在开训之前，我们需要先挑一套顺手的后训练框架。

## 后训练工具箱（Tools of the Trade）

每一套成熟的后训练配方背后，都站着一个支撑大规模实验迭代的框架与工具库生态。不同框架在支持的算法类型、微调范式以及分布式扩展能力上各有侧重。下表汇总了当前主流开源后训练框架的核心能力覆盖情况，涵盖监督微调（SFT）、偏好优化（PO）与强化学习（RL）：

| 框架（Framework） | SFT | PO | RL | 多模态（Multi-modal） | 全参微调（FullFT） | LoRA | 分布式训练 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**TRL**](https://github.com/huggingface/trl) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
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

上表中，*FullFT* 指**全参数微调（Full Fine-Tuning）**，训练过程中更新模型的全部权重参数；*LoRA* 指**低秩自适应（Low-Rank Adaptation）**，冻结基座模型参数，仅更新极少量低秩旁路矩阵；*Multi-modal* 表示是否支持文本之外的多模态（如图像）训练；*Distributed* 表示是否支持多卡分布式训练。

在 Hugging Face，我们亲自开发并维护 TRL，因此它自然成为我们的首选框架，也是 SmolLM3 后训练全流程所采用的底座。

<div markdown="1" class="intuition-box">
<div class="box-label">善用内部 Fork 加速框架迭代</div>

鉴于大模型后训练领域日新月异，我们发现基于 TRL 的内部 Fork 来运行实验非常高效：这让团队能够以极快速度实现新特性并立即投入消融，等验证成熟后再将代码上游合入（Upstream）主仓库。如果你熟悉所选框架的内部实现，采用类似的工作流能大幅提升研发迭代速度。
</div>

### 为什么一定要使用训练框架？

学术界和工程界总有一类研究者喜欢吐槽训练框架，主张一切都应该“从零手写”。这种观点暗含的潜台词是：只有亲手重实现每一个 RL 算法、手搓每一种分布式通信原语、从头拼装一次性评测脚本，才算获得了“真正”的理解。

但这种立场忽视了现代科研与生产环境的残酷现实。以强化学习为例，PPO 和 GRPO 这类算法的实现细节极易踩坑（[RLHF 37 个实现细节](https://arxiv.org/abs/2403.17031)），哪怕只是优势归一化（Advantage Normalization）或 KL 散度惩罚项里的一个细微笔误，就足以让你白白浪费数天的算力和精力。

同样地，写一个几百行的单文件脚本来验证某个算法固然诱人，但这个脚本能否平滑地从 1B 参数扩展到 100B+ 参数集群？

训练框架之所以存在，正是因为基础设施与标准算法已被充分理解，周而复始地重复造轮子是对宝贵研发时间的最大浪费。这并不是说底层动手没有价值：从零手写一遍 PPO 是一次极佳的学习锻炼，不借助框架写一个微型 Transformer 能让你彻底洞悉注意力机制的底层细节。但在绝大多数实战场景中，最明智的做法依然是选定一个趁手的成熟框架，并在此基础上针对需求深度定制改造。

吐槽完毕，现在让我们正式进入核心议题：绝大多数后训练究竟应该从哪里起跑？

## 为什么（几乎）所有后训练管线都始于 SFT

如果你最近常刷 X（原 Twitter），可能会觉得强化学习已经是后训练的唯一主角。几乎每天都有新缩写、新[算法魔改](https://x.com/agarwl_/status/1981518825007853891)以及围绕“RL 究竟能否激发出全新能力”的激烈争论（[Chu et al., 2025](https://huggingface.co/papers/2501.17161)；[Yue et al., 2025](https://huggingface.co/papers/2504.13837)）。<d-footnote>正如我们将在下一章看到的，RL 确实行之有效，但它伴随着不容忽视的工程权衡。</d-footnote>

当然，强化学习本身并非新鲜事物。OpenAI 等前沿实验室早在对齐早期模型时就深度依赖基于人类反馈的强化学习（RLHF，[博客](https://huggingface.co/blog/rlhf)），但直到 DeepSeek-R1（[论文](https://huggingface.co/papers/2501.12948)）横空出世，以 RL 为核心的后训练才真正引爆了开源社区。

然而，有一条铁律至今未变：**几乎所有行之有效的后训练管线，依然以监督微调（SFT）作为起点**。原因非常直白：

- **成本低廉**：相比 RL，SFT 所需的算力极其温和。无需点燃“硅片篝火”，只需 RL 耗时的一小部分，就能获得立竿见影的能力跃升。
- **训练稳定**：与对奖励函数设计和超参数极度敏感的 RL 不同，SFT 往往“开箱即用、稳健收敛”。
- **最佳基线**：一个扎实的 SFT 检查点通常就能拿下你预期的大部分收益，并且能让后续的 DPO、APO 或 RLHF 等高阶方法发挥出远更出色的效果。

在工程实践中，选择 SFT 作为第一步绝不仅仅因为它简单，而是因为它能稳定、可预测地拉升模型能力，是在尝试任何复杂算法前最具性价比的起手式。当你面对一个原始基座模型时尤其如此——除极少数特例外，未经 SFT 雕琢的基座模型往往过于粗糙，根本难以从高阶后训练方法中有效获益。

<div markdown="1" class="intuition-box">
<div class="box-label">那 DeepSeek-R1-Zero 呢？</div>

在最顶尖的前沿探索区，常规“先 SFT”的逻辑有时并不适用：那里没有更强的教师模型可供蒸馏，而针对长链条复杂推理的人工标注又噪声极大。正因如此，DeepSeek 在 R1-Zero 中跳过 SFT 直接从基座启动 RL，旨在**自主发现**那些标准监督信号无法传授的推理行为。

如果你正身处那样的前沿探索区，直接启动 RL 确实说得通——但如果你真的处在那个位置，你大概也不需要读这本手册了。
</div>

既然 SFT 是绝大多数管线的起点，接下来的问题便是：**我们应该拿什么模型来做微调？** 这始于挑选合适的基座模型。

### 选择基座模型

为后训练挑选基座模型时，以下三个务实维度最为关键：

- **模型规模（Model Size）**：尽管小模型近年来进步神速，但时至今日，更大的模型依然拥有更强的泛化能力，且往往只需更少的微调样本。请挑选与你最终部署场景算力预算相匹配的尺寸。你可以在 [Hugging Face Hub](https://huggingface.co/models?pipeline_tag=text-generation&num_parameters=min%3A0%2Cmax%3A32B&sort=trending) 上按任务模态与参数规模快速筛选候选基座。

![在 Hugging Face Hub 按任务模态与参数规模筛选候选基座模型](/assets/images/Screenshot_2025-10-24_at_09_37_24_2961384e-bcac-8055-9e8e-ffbd3a1aa368.png)

- **模型架构（MoE vs. Dense）**：混合专家（MoE）架构在每个 Token 仅激活部分参数，在单位算力下拥有更高的知识容量，非常适合大规模在线推理部署；但按我们的经验，MoE 模型微调起来棘手得多。相比之下，稠密（Dense）模型训练更简单稳定，且在较小参数量级上往往反而优于 MoE。
- **后训练社区口碑（Post-Training Track Record）**：公开基准分数固然有参考价值，但更有力的指标是：该基座模型是否已经在开源社区催生出一批广受好评的微调衍生模型？这直接反映了该基座是否“好训”。<d-footnote>[r/LocalLLaMA 社区](https://www.reddit.com/r/LocalLLaMA/) 是把握新模型真实口碑的绝佳窗口。[Artificial Analysis](https://artificialanalysis.ai) 与 [LMArena](https://lmarena.ai) 也提供独立第三方评测，不过需注意这些平台有时会被部分模型厂商[针对性刷榜](https://huggingface.co/papers/2504.20879)。</d-footnote>

结合我们的实战经验，Qwen、Mistral 和 DeepSeek 系列的基座模型对后训练最为友好；其中 Qwen 更是绝对的宠儿，因为其每一个代际都覆盖极宽的参数跨度（Qwen3 横跨 0.6B 至 235B！），这让跨尺寸扩展配方变得无比顺滑。

一旦选定了契合部署需求的基座模型，下一步就是建立一个简单、快速的 SFT 基线，借此探明它的核心潜能。

### 训练简单基线

一个优秀的 SFT 基线应当具备三大特质：**训练快**、**直击核心技能**、以及**当某项能力不足时易于增补数据扩展**。挑选首批基线数据集需要一定的“数据品位”以及对高质量开源语料的熟悉度。总体原则是：切忌盲目迷信学术榜单高分的公开数据集，而应优先选择已被证明能训出优秀对话模型的经典语料（例如 [OpenHermes-2.5](https://huggingface.co/datasets/teknium/OpenHermes-2.5)）。举个反例：在研发初代 SmolLM 时，我们最初选用 [WebInstructFull](https://huggingface.co/datasets/TIGER-Lab/WebInstructFull) 跑 SFT，这个数据集纸面指标非常亮眼；但在体感测试中我们发现它过于偏科理科——连问一句简单的“你好吗？（How are you?）”，模型都会一本正经地用数学公式来回复！<d-footnote>借助体感测试揪出训练数据里的诡异毛病，是贯穿本章的反复主题——千万不要低估“亲自和你的模型聊聊天”的威力！</d-footnote>

那次教训催生了我们自建的 [Everyday Conversations](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k) 数据集，事实证明它对赋予小模型自然的基础对话能力至关重要。

在 SmolLM3 项目中，我们的目标是训练一个混合推理模型，因此初期挑选了一小组精简数据集，定向覆盖推理、指令遵循与可控性（Steerability）。下表汇总了各子集的详细统计特征：<d-footnote>按样本数、Token 数、上下文长度、回复长度及对话轮次进行细粒度统计的做法，源自 Llama 3 技术报告（[论文](https://arxiv.org/abs/2407.21783)）。</d-footnote>

<span id="sft-datasets"></span>

| 数据集 | 推理模式 | 样本数 | 样本占比 (%) | Token 数 (M) | Token 占比 (%) | 平均每样本 Token | 平均上下文 Token | 平均回复 Token | 平均对话轮次 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Everyday Conversations | `/no_think` | 2,260 | 2.3 | 0.6 | 0.8 | 260.2 | 222.3 | 94.0 | 7.8 |
| SystemChats 30k | `/no_think` | 33,997 | 35.2 | 21.5 | 28.2 | 631.9 | 422.8 | 267.7 | 6.3 |
| Tulu 3 SFT Personas IF | `/no_think` | 29,970 | 31.0 | 13.3 | 17.5 | 444.5 | 119.8 | 380.7 | 2 |
| Everyday Conversations (Qwen3-32B) | `/think` | 2,057 | 2.1 | 3.1 | 4.1 | 1,522.4 | 376.8 | 1,385.6 | 4 |
| SystemChats 30k (Qwen3-32B) | `/think` | 27,436 | 28.4 | 29.4 | 38.6 | 1,070.8 | 84.6 | 1,042.7 | 2 |
| s1k-1.1 | `/think` | 835 | 0.9 | 8.2 | 10.8 | 8,859.3 | 370.9 | 9,728.5 | 2 |
| **合计（Total）** | - | **96,555** | **100.0** | **76.1** | **100.0** | **2,131.5** | **266.2** | **2,149.9** | **4.0** |

在 SmolLM3 的整个研发历程中我们深刻体会到：训练混合推理模型比普通 SFT 棘手得多，因为你不能把数据集简单混在一起，而是必须跨模式**成对构造（Pair）**数据。每一条样本都必须清晰标注模型此刻应当展开深度推理还是直接简洁作答，理想情况下还需要平行对照样本（例如同一批对话分别配以 `/no_think` 与 `/think` 版本的回复）来教会模型何时切换模式。上表还揭示了另一条关键经验：**数据配比必须以 Token 数量而非样本条数为基准进行平衡**——比如 `s1k-1.1` 仅占总样本数的约 0.9%，但由于每条样本包含极长的思维链回复（平均近万 Token），它实际占据了总 Token 量的 10.8%！

这套数据初步覆盖了我们最关心的核心能力，但也随之引入了一个新挑战：不同数据集需要根据是否开启扩展思考来采用不同的格式化方式。为了将它们统一起来，我们需要一个高度一致的对话模板（Chat Template）。

### 设计优秀的对话模板（Chat Template）

在选择或设计对话模板时，并不存在放之四海而皆准的万能方案。在实践中，我们总结出四个必须在动手前先想清楚的核心问题：

- **是否允许用户自定义系统角色（System Role）？** 如果希望用户能够自由设定系统提示词（如“扮演一名海盗”），模板就必须干净利落地支持自定义字段。
- **模型是否需要调用工具？** 如果模型需要调用外部 API，模板就必须定义好结构化的工具调用（Tool Call）与工具返回（Tool Response）协议格式。
- **它是否是推理模型？** 推理模型通常使用 `<think> ... </think>` 这类标记将模型的“内心思考”与最终答复隔离开。有些模型会在多轮对话的历史轮次中丢弃之前的思考 Token，对话模板必须准确实现这一逻辑。
- **它能否与主流推理引擎开箱兼容？** 像 vLLM 和 SGLang 这类推理引擎都内置了专用的推理内容与工具调用解析器（Parser）<d-footnote>vLLM 文档参见：[推理输出解析器](https://docs.vllm.ai/en/v0.10.1.1/features/reasoning_outputs.html) 与 [工具调用解析器](https://docs.vllm.ai/en/v0.10.1.1/features/tool_calling.html)；SGLang 文档参见：[推理分离解析器](https://docs.sglang.io/advanced_features/separate_reasoning.html) 与 [工具解析器](https://docs.sglang.io/advanced_features/tool_parser.html)。</d-footnote>。优先兼容这些现成解析器能为你省去日后无数麻烦，尤其是在要求严格结构化工具调用的复杂智能体基准测试中<d-footnote>Transformers 团队近期新增了用于提取工具调用和推理输出的[通用响应解析器](https://huggingface.co/docs/transformers/main/en/chat_response_parsing)。如果 vLLM 等引擎后续采纳这套统一标准，模板与推理引擎的兼容约束在未来可能会逐步淡化。</d-footnote>。

下表对比了几种主流对话模板在上述核心维度上的支持情况：

| 对话模板（Chat Template） | 自定义 System Role | 工具调用 | 推理模式 | 推理引擎兼容 | 备注 |
| --- | --- | --- | --- | --- | --- |
| ChatML | ✅ | ✅ | ❌ | ✅ | 简洁通用，适合绝大多数场景 |
| Qwen3 | ✅ | ✅ | <u>✅</u> | ✅ | 混合推理模板 |
| DeepSeek-R1 | ❌ | ❌ | ✅ | ✅ | 自动以 `<think>` 预填充推理内容 |
| Llama 3 | ✅ | ✅ | ❌ | ✅ | 内置 Python 代码解释器等工具约定 |
| Gemma 3 | ✅ | ❌ | ❌ | ❌ | 系统角色指令嵌入在首轮用户输入中 |
| Command A Reasoning | ✅ | ✅ | ✅ | ❌ | 单模型对应多套对话模板 |
| gpt-oss | ✅ | ✅ | ✅ | ✅ | 基于 [Harmony 响应格式](https://cookbook.openai.com/articles/openai-harmony)；复杂但极度灵活 |

在大多数项目中，ChatML 或 Qwen 系列对话模板都是极佳的起点。对于 SmolLM3，我们需要支持混合推理，而 Qwen3 是当时少数在我们关心的所有维度上都取得良好平衡的模板之一。不过它有一个让我们不太满意的特性：**在多轮对话中，除最后一轮之外，前面所有轮次的思考内容都会被丢弃**。如下图所示，这种设计与 [OpenAI 推理模型](https://platform.openai.com/docs/guides/reasoning/how-reasoning-works)的处理方式如出一辙：

<figure class="book-figure">
<svg viewBox="0 0 820 230" width="100%" style="max-width:820px;display:block;margin:0 auto;font-family:system-ui,-apple-system,sans-serif;" role="img" aria-label="多轮对话历史思考内容丢弃示意图">
  <defs>
    <marker id="arr-turn" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/>
    </marker>
  </defs>
  <!-- Turn 1 -->
  <rect x="14" y="18" width="145" height="190" rx="10" fill="none" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4 3"/>
  <text x="86" y="40" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">第 1 轮（Turn 1）</text>
  <rect x="30" y="56" width="113" height="44" rx="7" fill="#dcfce7" stroke="#22c55e" stroke-width="1.8"/>
  <text x="86" y="83" text-anchor="middle" font-size="12" font-weight="700" fill="#166534">INPUT（输入）</text>
  <rect x="30" y="128" width="113" height="44" rx="7" fill="#dbeafe" stroke="#3b82f6" stroke-width="1.8"/>
  <text x="86" y="155" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">OUTPUT（输出）</text>
  <text x="86" y="192" text-anchor="middle" font-size="10.5" fill="#64748b">（历史推理已丢弃）</text>

  <!-- Turn 2 -->
  <rect x="200" y="18" width="145" height="190" rx="10" fill="none" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4 3"/>
  <text x="272" y="40" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">第 2 轮（Turn 2）</text>
  <rect x="216" y="56" width="113" height="44" rx="7" fill="#dcfce7" stroke="#22c55e" stroke-width="1.8"/>
  <text x="272" y="83" text-anchor="middle" font-size="12" font-weight="700" fill="#166534">INPUT（输入）</text>
  <rect x="216" y="128" width="113" height="44" rx="7" fill="#dbeafe" stroke="#3b82f6" stroke-width="1.8"/>
  <text x="272" y="155" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">OUTPUT（输出）</text>
  <text x="272" y="192" text-anchor="middle" font-size="10.5" fill="#64748b">（历史推理已丢弃）</text>

  <!-- Turn 3 -->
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

  <!-- Arrows -->
  <line x1="143" y1="78" x2="213" y2="78" stroke="#64748b" stroke-width="1.8" marker-end="url(#arr-turn)"/>
  <line x1="143" y1="150" x2="213" y2="90" stroke="#64748b" stroke-width="1.5" marker-end="url(#arr-turn)"/>
  <line x1="329" y1="78" x2="399" y2="78" stroke="#64748b" stroke-width="1.8" marker-end="url(#arr-turn)"/>
  <line x1="329" y1="150" x2="399" y2="90" stroke="#64748b" stroke-width="1.5" marker-end="url(#arr-turn)"/>
  <line x1="450" y1="100" x2="450" y2="124" stroke="#64748b" stroke-width="1.8" marker-end="url(#arr-turn)"/>
  <line x1="498" y1="150" x2="522" y2="150" stroke="#64748b" stroke-width="1.8" marker-end="url(#arr-turn)"/>
  <line x1="628" y1="150" x2="678" y2="150" stroke="#ef4444" stroke-width="1.8" stroke-dasharray="4 2" marker-end="url(#arr-turn)"/>
  <text x="655" y="120" text-anchor="middle" font-size="10" font-weight="700" fill="#dc2626">✂️ 窗口上限</text>
</svg>
<figcaption>Qwen3 与 OpenAI 推理模型的多轮推理上下文管理：历史轮次仅保留输入与最终输出，当前轮次展开思维链，超出上下文窗口则截断</figcaption>
</figure>

尽管这种做法在**推理阶段**非常合理（避免超长历史思维链迅速撑爆上下文窗口），但我们认为在**训练阶段**保留所有历史轮次的思考 Token 至关重要，只有这样才能让模型建立正确的条件分布与多轮推理连贯性。

因此，我们决定亲手为 SmolLM3 定制一套专属对话模板，具备以下三项核心特性：

- **结构化系统提示词**：借鉴 [Llama 3](https://huggingface.co/spaces/huggingfacejs/chat-template-playground?modelId=meta-llama%2FLlama-3.1-8B-Instruct) 以及从主流闭源模型中[泄露整理出的系统提示词规范](https://github.com/elder-plinius/CL4R1T4S)，同时保留允许用户完全覆盖系统提示词的灵活性；
- **原生支持代码智能体（Code Agents）**：直接支持像 [smolagents 代码智能体](https://huggingface.co/learn/agents-course/en/unit2/smolagents/code_agents) 这样通过执行任意 Python 代码、而非仅限 JSON 工具调用来操作环境的工作流；
- **通过系统消息显式控制推理模式**：利用清晰的系统字段切换 `/think` 与 `/no_think`。

为了高效地迭代调试对话模板，我们使用了 Hugging Face 同事开发的 [Chat Template Playground](https://huggingface.co/spaces/huggingfacejs/chat-template-playground)。这个极其实用的工具能够实时预览消息渲染结果，快速排查格式边界问题。你可以直接在下方体验：

<figure class="book-figure">
<iframe src="https://huggingfacejs-chat-template-playground.hf.space?modelId=HuggingFaceTB%2FSmolLM3-3B&example=hello-world" style="width:100%;height:650px;border:0;border-radius:6px;background:#fff;" loading="lazy"></iframe>
<figcaption>交互式 SmolLM3 对话模板调试器（Chat Template Playground）</figcaption>
</figure>

你也可以打开[独立版调试页面](https://huggingfacejs-chat-template-playground.hf.space/)亲自尝试：从下拉菜单切换不同示例，观察该模板在多轮对话、推理模式以及工具调用下的渲染细节；你甚至可以直接修改 JSON 输入参数，例如设置 `enable_thinking: false` 或在系统消息中附加 `/no_think`，实时查看渲染变化。

敲定首批数据集与对话模板后，就可以正式启动基线训练了！

### 早期基线实验（Baby Baselines）

在一头扎进超参调优、压榨每一个百分点之前，我们首先需要建立一批“早期基线（Baby Baselines）”。这些基线的目的还不是冲击 SOTA，而是验证两件最基本的事：**对话模板是否按预期生效**，以及**初始超参数是否能保证训练稳定收敛**。只有打牢这块地基，后续密集调参和扩充数据配比才有意义。

搭建 SFT 基线时，主要需要考虑以下六个工程决策点：

- **全参微调还是参数高效微调（LoRA / QLoRA）？** 正如 Thinking Machines 在一篇精彩[博客文章](https://thinkingmachines.ai/blog/lora/)中详述的那样，在特定条件下（通常取决于数据集规模），LoRA 完全能够追平全参微调（FullFT）的效果。
- **需要哪种并行策略？** 对于小模型或使用 LoRA 微调的场景，普通数据并行（Data Parallelism）通常绰绰有余；对于更大规模的模型，则需要采用 [FSDP2](https://huggingface.co/docs/accelerate/en/concept_guides/fsdp1_vs_fsdp2) 或 [DeepSpeed ZeRO-3](https://huggingface.co/docs/accelerate/v0.11.0/en/deepspeed) 来切分模型权重与优化器状态；而面对超长上下文训练，还需启用[上下文并行（Context Parallelism）](https://huggingface.co/docs/trl/v0.23.0/en/reducing_memory_usage#context-parallelism)。
- **充分利用高性能融合算子**：只要硬件支持，务必启用 FlashAttention 与 Liger Kernel 等加速内核。许多预编译算子已直接托管在 [Hugging Face Hub](https://huggingface.co/models?other=kernel) 上，在 TRL 中只需传入一个[简单参数](https://huggingface.co/docs/trl/kernels_hub)即可启用，从而大幅削减显存占用。
- **屏蔽非助手 Token 损失**：[仅在助手回复 Token 上计算训练损失](https://huggingface.co/docs/trl/sft_trainer#train-on-assistant-messages-only)。正如后文所示，这可以通过在对话模板中用特殊的 `{% generation %}` 关键字包裹助手轮次来优雅实现。
- **精调学习率（Learning Rate）**：除了数据本身之外，学习率是决定模型最终表现“平平无奇”还是“惊艳出众”的最关键因素。
- **序列打包（Packing）并匹配最大序列长度**：[对训练样本进行序列打包](https://huggingface.co/docs/trl/v0.23.0/en/reducing_memory_usage#packing)，并根据数据的长度分布合理设定 `max_length`，可成倍提升训练吞吐。TRL 内置了一个便捷的[可视化辅助工具](https://huggingface.co/docs/trl/v0.23.0/en/reducing_memory_usage#how-to-choose-the-maxlength-value)来帮你选定最佳长度。

下面看看这些选择在 SmolLM3 上的实战表现。在首轮基线实验中，我们想做一个简洁的冒烟验证：**这套对话模板能否真正激发出混合推理能力？** 为此，我们基于前文[数据集统计表](#sft-datasets)对比了三组数据配比：

- **Instruct**：仅在非推理（`/no_think`）样本上训练；
- **Thinking**：仅在推理（`/think`）样本上训练；
- **Hybrid**：在全部混合样本上训练。

针对每一组配比，我们都在 [SmolLM3-3B-Base](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base) 上执行全参微调（FullFT）：学习率设为 `1e-5`，有效批次大小（Effective Batch Size）为 `128`，训练 1 个 Epoch。<d-footnote>我们发现，对于绝大多数模型与数据集而言，这组超参数（LR `1e-5`、有效 Batch Size `128`、1 Epoch）都是极为稳健的初始基线配置。</d-footnote>

由于这批初始数据集规模很小，我们在该阶段没有启用 Packing，仅将序列上限设为 Instruct 子集 8,192 Token、其余子集 32,768 Token。在单节点 8 张 H100 上，这批实验跑得飞快，视子集大小仅耗时 30–90 分钟。下图对比了三组配比在对应推理模式下的评测成绩：

{% embed embeds/e44_d3-sft-baby-baseline.html 450 早期基线实验：Instruct、Thinking 与 Hybrid 数据配比在各基准及推理模式下的表现对比 %}

实验结果很快揭示了一个有趣的现象：混合推理模型呈现出某种**“裂脑效应（Split Brain）”**——某一种推理模式的数据配比对另一种模式的表现几乎没有影响。从图中可以看到，Instruct、Thinking 与 Hybrid 三组模型在绝大多数基准上得分旗鼓相当，唯有 LiveCodeBench v4 和 IFEval 成为例外，混合数据在这两项任务上带来了整体增益。

### 对你的基线做体感测试（Vibe-Test Your Baselines）

虽然自动评测榜单看起来一切正常，但当我们亲自上手测试，试图让混合基线模型扮演不同角色（例如“像海盗一样说话”）时，它却彻底无视了我们写进系统消息里的任何设定。顺藤摸瓜深挖下去，我们终于在数据格式化环节揪出了元凶：

![通过人工体感测试（Vibe Testing）发现角色指令失效的调试对话截图](/assets/images/Screenshot_2025-09-26_at_22_36_40_27a1384e-bcac-8063-94e0-f1c689e7d9b9.png)

在设计对话模板时，我们专门暴露了一个 `custom_instructions` 参数来接收系统提示词。例如，正常情况下我们应该这样在对话中设定一个角色：

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM3-3B")

messages = [
    {
        "content": "I'm trying to set up my iPhone, can you help?",
        "role": "user",
    },
    {
        "content": "Of course, even as a vampire, technology can be a bit of a challenge sometimes [TRUNCATED]",
        "role": "assistant",
    },
]
chat_template_kwargs = {
    "custom_instructions": "You are a vampire technologist",
    "enable_thinking": False,
}
rendered_input = tok.apply_chat_template(
    messages, tokenize=False, **chat_template_kwargs
)
print(rendered_input)
## <|im_start|>system
### Metadata

## Knowledge Cutoff Date: June 2025
## Today Date: 28 October 2025
## Reasoning Mode: /no_think

### Custom Instructions

## You are a vampire technologist

## <|im_start|>user
## I'm trying to set up my iPhone, can you help?<|im_end|>
## <|im_start|>assistant
## <think>

## </think>
## Of course, even as a vampire, technology can be a bit of a challenge sometimes # [TRUNCATED]<|im_end|>
```

可问题在于，我们实际喂给训练脚本的数据样本长这样：

```python
{
    "messages": [
        {
            "content": "I'm trying to set up my iPhone, can you help?",
            "role": "user",
        },
        {
            "content": "Of course, even as a vampire, technology can be a bit of a challenge sometimes [TRUNCATED]",
            "role": "assistant",
        },
    ],
    "chat_template_kwargs": {
        "custom_instructions": None,
        "enable_thinking": False,
        "python_tools": None,
        "xml_tools": None,
    },
}
```

数据预处理代码中的一个 Bug 把所有样本的 `custom_instructions` 统统置为了 `None`——相当于把**每一条训练样本的系统提示词全都删光了** 🙈！于是这些角色扮演样本根本没带上设定好的角色说明，反而全部回退成了 SmolLM3 的默认系统提示词：

```python
chat_template_kwargs = {"custom_instructions": None, "enable_thinking": False}
rendered_input = tok.apply_chat_template(messages, tokenize=False, **chat_template_kwargs)
print(rendered_input)
## <|im_start|>system
#### Metadata

## Knowledge Cutoff Date: June 2025
## Today Date: 28 October 2025
## Reasoning Mode: /no_think

#### Custom Instructions

## You are a helpful AI assistant named SmolLM, trained by Hugging Face.

## <|im_start|>user
## I'm trying to set up my iPhone, can you help?<|im_end|>
## <|im_start|>assistant
## <think>

## </think>
## Of course, even as a vampire, technology can be a bit of a challenge sometimes [TRUNCATED]<|im_end|>
```

这对 SystemChats 子集造成了灾难性破坏——因为该子集的所有角色人设都依赖 `custom_instructions` 注入，结果模型学会了在毫无提示的情况下聊着聊着突然莫名其妙“串戏”切换角色。这为我们敲响了如下警钟：

<div markdown="1" class="takeaway">
**黄金法则**：即便所有自动评测分数看起来一片大好，也务必亲自对模型进行体感测试（Vibe Testing）。十有八九，你会借此揪出潜伏在训练数据管道里的隐蔽 Bug。
</div>

修复这个 Bug 后，公开评测榜单的分数没有任何变化，但我们终于可以确信：对话模板和数据格式化管线已经真正严丝合缝。

当基础配置趋于稳定、数据管线校验无误之后，下一步便是定向攻克具体的薄弱能力。

### 定向攻克特定能力

在早先研发 [Open-R1](https://github.com/huggingface/open-r1) 时，我们就曾注意到一个现象：如果仅用单轮推理数据微调基座模型，它无法自然泛化到多轮推理对话中。这并不意外——缺乏多轮样本时，测试场景完全落在了训练分布之外。

为了在 SmolLM3 中定量衡量这一能力，我们借鉴了 Qwen3 团队设计的内部评测 **ThinkFollow**：在多轮对话中随机插入 `/think` 或 `/no_think` 标签，检验模型能否始终如一地切换推理模式。在我们的实现中，我们取用 Multi-IF 的多轮提示词，并严格检查模型生成的 `<think>` 与 `</think>` 标签之间究竟是空块还是非空思考内容。不出所料，我们的混合基线模型在首轮之后几乎彻底丧失了正确开启推理模式的能力：

{% embed embeds/e45_d3-sft-think-follow-0.html 450 ThinkFollow 多轮推理切换评测（加入 IFThink 之前）：基线模型在首轮之后几乎完全失效 %}

为了补齐这块短板，我们构建了一个名为 **IFThink** 的全新数据集。沿用 Multi-IF 的构造思路，我们从 [Tulu 3 的指令遵循子集](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following) 中提取单轮指令，随后调用 Qwen3-32B 将其扩展为多轮对话，并同步生成可验证约束指令与完整推理轨迹。<d-footnote>我们曾考虑过额外过滤掉前后轮次可能互相冲突的约束指令，但初版数据的实测效果已经足够惊艳，因此省去了这一步骤。</d-footnote>

整个数据合成流程如下图所示：

<figure class="book-figure">
<svg viewBox="0 0 760 360" width="100%" style="max-width:760px;display:block;margin:0 auto;font-family:system-ui,-apple-system,sans-serif;" role="img" aria-label="IFThink 多轮推理合成数据构建流程图">
  <defs>
    <marker id="arr-if" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/>
    </marker>
  </defs>
  <!-- Top Input -->
  <rect x="275" y="14" width="210" height="42" rx="8" fill="#ffe4dc" stroke="#f97316" stroke-width="1.8"/>
  <text x="380" y="40" text-anchor="middle" font-size="13" font-weight="700" fill="#9a3412">Tulu 3 IF 数据集</text>

  <!-- Branch 1 & 2 -->
  <rect x="75" y="88" width="180" height="42" rx="8" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.5"/>
  <text x="165" y="114" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e293b">单轮初始提示词</text>

  <rect x="445" y="88" width="210" height="42" rx="8" fill="#ffe4dc" stroke="#f97316" stroke-width="1.8"/>
  <text x="550" y="114" text-anchor="middle" font-size="12.5" font-weight="700" fill="#9a3412">可验证指令约束类型集合</text>

  <rect x="425" y="156" width="250" height="42" rx="8" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.5"/>
  <text x="550" y="182" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b">用 Qwen3-32B 扩展后续轮次指令</text>

  <!-- Multi-turn container -->
  <rect x="40" y="216" width="680" height="62" rx="10" fill="none" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4 3"/>
  <text x="56" y="232" font-size="11" font-weight="700" fill="#64748b">多轮提示词序列（Multi-turn prompts）</text>
  <rect x="75" y="238" width="175" height="32" rx="6" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.4"/>
  <text x="162" y="259" text-anchor="middle" font-size="12" font-weight="600" fill="#1e40af">第 1 轮提示（Turn 1）</text>
  <rect x="292" y="238" width="175" height="32" rx="6" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.4"/>
  <text x="380" y="259" text-anchor="middle" font-size="12" font-weight="600" fill="#1e40af">第 2 轮提示（Turn 2）</text>
  <rect x="510" y="238" width="175" height="32" rx="6" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.4"/>
  <text x="597" y="259" text-anchor="middle" font-size="12" font-weight="600" fill="#1e40af">第 3 轮提示（Turn 3）</text>

  <!-- Bottom steps -->
  <rect x="115" y="302" width="315" height="42" rx="8" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.5"/>
  <text x="272" y="328" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e293b">用 Qwen3-32B 逐轮生成推理轨迹</text>

  <rect x="505" y="302" width="180" height="42" rx="8" fill="#d1fae5" stroke="#10b981" stroke-width="2"/>
  <text x="595" y="328" text-anchor="middle" font-size="13.5" font-weight="700" fill="#065f46">IFThink 数据集</text>

  <!-- Arrows -->
  <path d="M 330 56 L 165 86" fill="none" stroke="#64748b" stroke-width="1.6" marker-end="url(#arr-if)"/>
  <path d="M 430 56 L 550 86" fill="none" stroke="#64748b" stroke-width="1.6" marker-end="url(#arr-if)"/>
  <line x1="550" y1="130" x2="550" y2="153" stroke="#64748b" stroke-width="1.6" marker-end="url(#arr-if)"/>
  <line x1="165" y1="130" x2="165" y2="235" stroke="#64748b" stroke-width="1.6" marker-end="url(#arr-if)"/>
  <path d="M 510 198 L 385 235" fill="none" stroke="#64748b" stroke-width="1.6" marker-end="url(#arr-if)"/>
  <path d="M 580 198 L 597 235" fill="none" stroke="#64748b" stroke-width="1.6" marker-end="url(#arr-if)"/>
  <path d="M 162 270 L 220 299" fill="none" stroke="#64748b" stroke-width="1.6" marker-end="url(#arr-if)"/>
  <path d="M 380 270 L 290 299" fill="none" stroke="#64748b" stroke-width="1.6" marker-end="url(#arr-if)"/>
  <path d="M 597 270 L 365 299" fill="none" stroke="#64748b" stroke-width="1.6" marker-end="url(#arr-if)"/>
  <line x1="430" y1="323" x2="501" y2="323" stroke="#10b981" stroke-width="2" marker-end="url(#arr-if)"/>
</svg>
<figcaption>IFThink 多轮指令遵循与推理数据合成管线</figcaption>
</figure>

将 IFThink 混入我们的基线配方后，模型在多轮推理切换上的表现迎来了戏剧性飞跃：

{% embed embeds/e46_d3-sft-think-follow-1.html 450 ThinkFollow 多轮推理切换评测（加入 IFThink 之后）：多轮 /think 与 /no_think 切换准确率大幅跃升 %}

借由 IFThink 修复了多轮推理切换缺陷后，我们的基线终于开始按预期运行：它在多轮对话中保持稳定一致，可靠遵循指令，并精准响应对话模板的控制信号。地基既已夯实，接下来便要回到基本功——精细调优训练配置本身。

### 哪些超参数真正重要？

在 SFT 中，真正举足轻重的超参数其实屈指可数。**学习率（Learning Rate）、批次大小（Batch Size）与序列打包（Packing）**几乎决定了模型训练效率与最终泛化能力的全部走向。在早期基线阶段，我们只是选用了稳妥的默认值来验证数据和模板。现在系统已经跑稳，我们将逐一复盘并量化这些核心配置对基线性能的真实影响。

#### 屏蔽用户轮次损失（Masking User Turns）

对话模板中一个微妙却重要的设计抉择，是训练期间是否屏蔽（Mask）用户轮次的损失。在绝大多数对话式数据集中，每条样本都由交替出现的用户消息与助手回复构成（中间可能穿插工具调用）。如果对所有 Token 一视同仁地计算自回归损失，模型实际上也在被迫学习“自动补全用户的提问”，而不是把全部容量集中在生成高质量助手回复上。

如下图所示，屏蔽用户轮次可以杜绝这种浪费，确保交叉熵损失仅在助手输出部分计算，而忽略用户输入部分：

{% embed embeds/e47_input-labels-training.html 450 用户轮次掩码示意图：仅对助手回复 Token 计算交叉熵损失 %}

在 TRL 中，只要对话模板能够返回助手 Token 掩码，框架就会自动启用该机制。实操上只需在 Jinja 模板中用 `{% generation %}` 关键字包裹助手轮次即可：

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
{%- if add_generation_prompt %}
  {{ "<|im_start|>assistant\n" }}
{%- endif %}
```

随后，当调用 `apply_chat_template()` 并传入 `return_assistant_tokens_mask=True` 时，分词器会自动标出对话中哪些位置应当参与损失计算。如下例所示，助手 Token 被标记为 `1`，而用户 Token 则被掩码为 `0`：

```python
chat_template = '''
{%- for message in messages -%}
  {%- if message.role == "user" -%}
    {{ "<|im_start|>" + message.role + "\n" + message.content + "<|im_end|>\n" }}
  {%- elif message.role == "assistant" %}
    {% generation %}
    {{ "<|im_start|>assistant" + "\n" + message.content + "<|im_end|>\n" }}
    {% endgeneration %}
  {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
  {{ "<|im_start|>assistant\n" }}
{%- endif %}
'''
rendered_input = tok.apply_chat_template(messages, chat_template=chat_template, return_assistant_tokens_mask=True, return_dict=True)
print(rendered_input)
## {'input_ids': [128011, 882, 198, 40, 2846, 4560, 311, 743, 709, 856, 12443, 11, 649, 499, 1520, 30, 128012, 198, 257, 128011, 78191, 198, 2173, 3388, 11, 1524, 439, 264, 51587, 11, 5557, 649, 387, 264, 2766, 315, 264, 8815, 7170, 510, 2434, 12921, 9182, 60, 128012, 271], 'attention_mask': [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], 'assistant_masks': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]}
```

从实际效果看，在大多数基准上屏蔽用户轮次并不会带来翻天覆地的变化，通常只有几个百分点的提升。但在 SmolLM3 实验中，它对 **IFEval** 的正面影响最为突出——很可能是因为屏蔽后模型不再倾向于复述用户提示词，从而能够更严格地执行各类格式约束。下图展示了屏蔽用户轮次在各项评测与两种推理模式下的具体消融对比：

{% embed embeds/e48_d3-sft-mask-turns.html 450 用户轮次掩码（Assistant-Only Loss Masking）在各评测基准及推理模式上的消融对比 %}

#### 打包还是不打包？（To Pack or Not to Pack?）

序列打包（Sequence Packing）是少数几个能对训练效率产生巨大影响的工程细节之一。在 SFT 阶段，绝大多数数据集的样本长度参差不齐，如果不加处理，每个 Batch 中都会塞满大量填充（Padding）Token，既白白浪费算力，又拖慢收敛速度。

Packing 的解决思路是将多条短序列首尾拼接在一起，直至填满预设的最大序列长度。拼接策略有多种，其中 TRL 采用了**最佳适应递减（Best-Fit Decreasing, BFD）**算法（[论文](https://huggingface.co/papers/2404.10830)），依据样本长度排序进行装箱。如下图所示，该策略在大幅削减填充 Token 的同时，最大限度地减少了文档跨越批次边界被强行截断的问题：

{% embed embeds/e49_data-packing.html 450 序列打包（Best-Fit Decreasing Packing）对比常规填充（Padding）示意图 %}

<div markdown="1" class="intuition-box">
<div class="box-label">后训练 vs. 预训练中的序列打包</div>

在预训练中，是否打包根本不是一个需要纠结的问题：面对数万亿 Token 的海量语料，不打包所造成的 Padding 算力浪费是不可接受的，因此 Megatron-LM 和 Nanotron 等预训练框架均默认内置 Packing。但后训练不同——由于训练周期短得多，其中的工程权衡发生了微妙变化。
</div>

为了直观感受 Packing 带来的加速效果，我们先对比基线数据集在启用与关闭 Packing 两种模式下跑完 1 个 Epoch 的墙钟耗时（Runtime）：

{% embed embeds/e50_d3-sft-packing-runtime.html 450 Packing 与非 Packing 在基线数据集单 Epoch 训练耗时对比（随有效 Batch Size 变化） %}

<d-footnote>有效 Batch Size 超过 32 之后训练耗时趋于平缓的原因在于：32 是当前硬件配置下无需启用梯度累积（Gradient Accumulation）所能达到的最大批次上限。</d-footnote>

根据批次大小不同，启用 Packing 可将训练吞吐提升 **3–5 倍**！那么，我们是否应该**无脑总是**开启 Packing 呢？答案在很大程度上取决于数据集规模——因为 Packing 把更多有效 Token 塞进了每一步，必然会减少单个 Epoch 内的总优化器更新步数。从下图统计的每个 Batch 平均非填充 Token 数量可以清晰看到这一点：

{% embed embeds/e51_d3-sft-packing-tokens.html 450 Packing 与非 Packing 模式下每个优化步的平均有效（非填充）Token 数对比 %}

开启 Packing 后，每步有效 Token 数随 Batch Size 呈严格线性增长，与不打包相比，单个优化步包含的有效 Token 最多可暴增 **33 倍**！然而，这会悄然改变优化动力学：虽然总处理数据量没变，但模型实际执行的梯度更新次数锐减，从而可能拉低最终效果——在每一条样本都举足轻重的小数据集上尤为明显。例如，当我们在相同有效 Batch Size = 128 下对比 Packing 与非 Packing 时，某些评测（特别是 IFEval）出现了显著掉点：

{% embed embeds/e52_d3-sft-packing-vs-no-packing.html 450 有效 Batch Size = 128 时 Packing 与非 Packing 在各基准评测上的分数对比 %}

更一般地，对于当前这一模型和基线数据集，只要启用 Packing 后的有效 Batch Size 超过 32，综合评测均分便开始出现下滑：

{% embed embeds/e53_d3-sft-packing-vs-bs.html 450 启用 Packing 时不同有效 Batch Size 对平均基准表现的影响 %}

在工程实践中，面对大规模 SFT 海量语料时，开启 Packing 几乎总是划算的，因为省下的巨额算力远远超过梯度更新频率细微变化带来的影响。然而，当数据集规模较小或样本高度多样化时——例如垂直领域精调，或基于有限人工精标数据的指令微调——关闭 Packing 反而可能更有利，它能保留单样本更新粒度，确保每条珍贵样本都能干净地贡献梯度。

归根结底，最佳策略是以实证为准绳：默认先开启 Packing，同时紧盯吞吐速率与下游评测指标，再根据速度收益是否真正转化为持平或更优的模型质量来灵活调整。

#### 调优学习率（Tuning the Learning Rate）

现在来到最后一个重量级超参数：**学习率（Learning Rate）**。设得过高会导致训练发散，设得过低又会令收敛慢如蜗牛。

在 SFT 中，最优学习率通常比预训练阶段低**一个数量级甚至更多**。这是因为我们是从一个已经习得丰富内部表征的基座模型出发，过于激进的权重更新极易引发灾难性遗忘（Catastrophic Forgetting）。

<div markdown="1" class="intuition-box">
<div class="box-label">后训练 vs. 预训练的学习率调优</div>

在预训练中，直接在完整规模上扫描超参数代价高得令人望而却步；但后训练单次运行足够短，我们完全有条件在真实任务上执行完整的学习率网格扫描。
</div>

根据我们的实验经验，“最优”学习率会随模型家族、参数规模以及是否开启 Packing 而变化。由于过高的学习率容易诱发梯度爆炸，我们在开启 Packing 时往往会保守地略微下调学习率。实测结果表明，采用较小的学习率（`3e-6` 或 `1e-5`）在综合表现上明显优于更大的数值：

{% embed embeds/e54_d3-sft-lr-scan.html 450 SFT 学习率扫描消融（1e-6 至 1e-4）对综合及单项推理基准的影响 %}

<d-footnote>在确定初始学习率扫描区间时，我们习惯选取 `[1e-6, 3e-6, 1e-5, 3e-5, 1e-4]`。这组数值恰好横跨两个数量级，能快速锁定有潜力的局部区间以便进一步精细微调。</d-footnote>

虽然平均分上相差几个点乍看并不惊人，但只要拆开看单项高难基准（如 AIME25），你就会发现一旦学习率超过 `1e-5`，推理成绩便会断崖式暴跌。

#### 扩展训练轮数（Scaling the Number of Epochs）

在日常消融阶段，为了加快迭代节奏，我们通常只训练 1 个 Epoch。一旦筛选出理想的数据配比并调妥学习率等关键超参，下一步便是在正式训练中增加 Epoch 数量。

例如，沿用同一套基线数据配比将训练拉长至 5 个 Epoch，我们在综合均分上又能额外榨出好几个百分点的提升：

{% embed embeds/e55_d3-sft-epoch-scan.html 450 SFT 训练轮数（1 至 5 Epochs）扩展扫描对各基准表现的影响 %}

正如学习率扫描所揭示的那样，汇总平均分同样掩盖了多 Epoch 扩展对特定单项基准的巨大冲击：在开启扩展思考模式下，LiveCodeBench v4 的分数在 5 个 Epoch 后相比单 Epoch 几乎**翻了一番**！

当你把 SFT 数据配比反复打磨到位、模型已经达到相当可观的水准之后，常规的下一站通常是进阶方法，例如[偏好优化](../post-training-rl/)或[强化学习](../post-training-rl/)。不过在直接冲向那些方法之前，还有一个非常值得停下来思考的问题：手头的额外算力，是否应该优先投入到**继续预训练（Continued Pretraining）**上，先从根子上强化基座模型？

<div markdown="1" class="intuition-box">
<div class="box-label">后训练中的优化器选择</div>

我们在预训练章节讨论过的另一个重要组件是优化器。在后训练中，AdamW 依然是默认主力。不过业界仍存在一个有趣的开放问题：如果基座模型是用 Muon 等新型优化器预训练的，后训练阶段是否也应该沿用**同一个**优化器？Kimi 团队在研发 [Moonlight](https://arxiv.org/abs/2502.16982) 模型时发现，预训练与后训练保持优化器一致确实取得了最佳表现。
</div>

### 通过继续预训练（中期训练）增强推理能力

继续预训练（Continued Pretraining）——或者换个听起来更时髦的叫法，**中期训练（Mid-Training）**——是指在执行 SFT 之前，先让基座模型在海量特定领域 Token 上继续训练。当你的 SFT 目标能力共享某项底层核心技能（如编程或复杂推理）时，中期训练尤为有效。从分布视角看，它能将基座模型平滑迁移到更利于推理、特定语种或目标能力的权重分布上。从一个已经内化了核心底层技能的检查点出发做 SFT，模型就能把宝贵的算力聚焦在 SFT 数据的具体任务格式与细分主题上，而无需在微调阶段从头硬啃核心技能。

中期训练的思想可以追溯至经典的 ULMFiT（[论文](https://arxiv.org/abs/1801.06146)），它首创了如今在现代 LLM（例如 FAIR 的 Code World Model，[论文](https://huggingface.co/papers/2510.02387)）中已成标配的三阶段范式：**通用预训练 → 中期训练 → 后训练**：

{% embed embeds/e56_training-pipeline.html 450 现代 LLM 三阶段训练管线：通用预训练 → 中期训练（Mid-Training）→ 后训练 %}

Phi-4-Mini-Reasoning（[论文](https://huggingface.co/papers/2504.21233)）同样采用了这套三阶段架构，但做了一个巧妙变通：作者没有在普通网页文本上继续预训练，而是直接使用从 DeepSeek-R1 蒸馏出的海量推理 Token 作为中期训练语料。实验结果极具说服力，多阶段接力带来了持续且惊人的跃升：

| 模型阶段（Model） | AIME24 | MATH-500 | GPQA Diamond |
| --- | --- | --- | --- |
| **Phi-4-Mini** | 10.0 | 71.8 | 36.9 |
| + 蒸馏中期训练（Distill mid-training） | 30.0 | 82.9 | 42.6 |
| + 蒸馏微调（Distill fine-tuning） | 43.3 | 89.3 | 48.3 |
| + Rollout DPO | 50.0 | 93.6 | 49.0 |
| + RL（Phi-4-Mini-Reasoning） | **57.5** | **94.6** | **52.0** |

这组亮眼的数据促使我们在 SmolLM3 上尝试类似路线。凭借早先在 Open-R1 项目中构建与评估推理数据集的积累，我们手头有三个核心候选数据源：

- [**Mixture of Thoughts**](https://huggingface.co/datasets/open-r1/Mixture-of-Thoughts)：从 DeepSeek-R1 蒸馏出的 35 万条推理样本，覆盖数学、代码与科学领域。
- [**Llama-Nemotron-Post-Training-Dataset**](https://huggingface.co/datasets/nvidia/Llama-Nemotron-Post-Training-Dataset)：NVIDIA 开源的超大规模数据集，由 Llama 3、DeepSeek-R1 等多款强模型蒸馏而成。我们从中筛选出 DeepSeek-R1 的输出子集，共得到约 364 万条样本、总计 18.7B Token。
- [**OpenThoughts3-1.2M**](https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M)：公认质量顶尖的推理数据集之一，包含从 QwQ-32B 蒸馏出的 120 万条样本，总计 16.5B Token。

由于我们计划将推理数据也纳入最终 SFT 配方，因此决定把 Mixture of Thoughts 留到最终 SFT 阶段使用，而把另外两个海量数据集投入中期训练。在中期训练中，我们刻意选用 ChatML 作为对话模板，以避免过早把 SmolLM3 专属模板“烧录”固化进权重。训练超参设为：5 个 Epoch、学习率 `2e-5`，使用 8 个计算节点并行加速，有效 Batch Size 为 128。

<div markdown="1" class="intuition-box">
<div class="box-label">究竟什么时候该做中期训练？</div>

你可能会疑惑，为什么我们在做完一轮 SFT 之后才回头讨论中期训练？从时间顺序上讲，中期训练确实发生在基座模型之后、正式 SFT 之前；但在真实研发中，往往只有先跑完初版 SFT 暴露出明显的能力短板，你才会意识到中期训练的必要性。因此实战流程常常是循环迭代的：先跑 SFT 定位短板 → 回头做定向中期训练 → 再重新执行 SFT。不妨把本节理解为**“当单靠 SFT 已力不从心时的破局之道”**。
</div>

#### GPU 过热“熔毁”之谜

在我们的集群上跑这批中期训练实验，意外变成了一场硬核排障历险：老旧的 GPU 节点在运行期间屡屡因过热降频，紧接着触发硬件故障，迫使训练任务反复中断重启。为了让你直观感受当时的惨烈程度，下面贴出一组真实运行日志——图上每一次颜色切换都代表着一次被迫重启：

![老旧集群 GPU 降频与硬件故障导致的频繁重启训练日志（每次颜色变化代表一次重启）](/assets/images/GtU8DnoWsAAruEG_28e1384e-bcac-8051-8122-ed6cacf8f632.png)

我们起初怀疑罪魁祸首是 DeepSpeed——毕竟这个加速器为了极致吞吐把硬件压榨得太狠了。为了验证猜想，我们切换成了普通的分布式数据并行（Data Parallelism）。硬件稳定性确实略有改善，可训练 Loss 曲线却变得面目全非！<d-footnote>半夜三更在代码里抓 Bug 比你想象的常见得多。事后复盘，面对这种量级的长周期训练任务，直接启用历经 11T 预训练实战检验且吞吐更高的 Nanotron 框架本会明智得多。</d-footnote>

![从 DeepSpeed 切换至存在 BF16 主权重 Bug 的 Accelerate DataParallel 后训练 Loss 曲线出现剧烈偏差](/assets/images/Screenshot_2025-10-01_at_11_31_19_28e1384e-bcac-8005-8c5e-f0af3bf70372.png)

追查之下我们终于定位到了根因：Hugging Face Accelerate 在数据并行模式下存在一个 Bug，导致模型权重与梯度全部以原生精度（此处为 BF16）直接存储和更新，进而在梯度累积与优化器步进过程中引发严重的数值不稳定与精度损失。<d-footnote>为了避免此类精度灾难，绝大多数成熟训练加速器都会采用 FP32 维护“主权重（Master Weights）”与优化器状态，仅在前向与反向传播矩阵乘法时向下转换回 BF16。</d-footnote>

查明真相后，我们果断切回 DeepSpeed，并配置了极其高频的检查点保存策略，尽可能将 GPU 过热“掉卡（Falling off the bus）”造成的进度损失压到最低。这套务实策略最终护送任务顺利跑完，也是我们强烈推荐给所有团队的通用经验：

<div markdown="1" class="algorithm">
<div class="box-label">⚠️ 黄金法则：高频远程存档 + 故障自动重启</div>

正如我们在预训练章节反复强调的那样：训练期间务必高频保存检查点，并同步推送至远程持久化存储（例如 Hugging Face Hub）以防意外覆盖或本地盘损毁。同时，务必让你的训练框架具备健壮的故障容错与自动拉起重启能力。对于中期训练这类动辄数日甚至一周的长耗时作业，这两条防线能帮你挽回海量时间与算力。
</div>

日夜守候照看大约一周之后，我们终于拿到了中期训练的对比结果：

{% embed embeds/e57_d3-sft-mid-train.html 450 不同推理蒸馏语料（Llama-Nemotron、OpenThoughts3 及其混合）中期训练评测对比 %}

总体来看，NVIDIA 的 Llama-Nemotron 后训练数据集表现优于 OpenThoughts3，而**将两者混合使用取得了全场最佳成绩**。

接下来，让我们把这些中期训练检查点拿出来，套用与之前完全相同的 SFT 基线数据配比，看看与直接从预训练基座出发相比效果如何：

{% embed embeds/e58_d3-sft-base-vs-mid.html 450 从预训练基座 vs. 推理中期训练检查点出发执行相同 SFT 基线配比的效果对比 %}

从推理中期训练检查点起步带来的增益堪称震撼：在开启扩展思考模式（`/think`）下，AIME25 与 LiveCodeBench v4 的得分几乎**翻了三倍**，GPQA Diamond 也一口气猛涨整整 **10 个百分点**！更令人惊喜的是，这颗强化后的推理内核还部分惠及了非思考模式（`/no_think`），在各项推理基准上同样录得了约 4–6 分的跨模式增益。这组确凿的证据表明：**对于推理模型而言，只要基座模型在预训练阶段尚未充分吸收海量推理语料，投入一定算力进行推理中期训练几乎总是稳赚不赔的决策**。

<div markdown="1" class="intuition-box">
<div class="box-label">什么时候不需要做中期训练？</div>

中期训练最耀眼的舞台，是当模型必须习得一项全新的底层核心技能时。如果基座模型本身已经具备该核心能力，或者你仅仅想激发回复风格、日常闲聊等浅层行为特征，中期训练的边际收益就会很低。在这些情况下，我们建议跳过中期训练，直接把算力留给偏好优化或强化学习等后续阶段。
</div>

当你对 SFT 数据配比充满信心、模型的通用能力也已稳步成型后，研发重心便自然从“教会新技能”转向“精细打磨技能”。在绝大多数实战场景中，通往下一阶段的最高效路径，正是下一章的主题——**偏好优化（Preference Optimization）**。
