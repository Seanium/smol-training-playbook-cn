<div markdown="1" class="announce">
**原著信息**：《The Smol Training Playbook: The Secrets to Building World-Class LLMs》由 Hugging Face 团队（[Loubna Ben Allal](https://huggingface.co/loubnabnl)、[Lewis Tunstall](https://huggingface.co/lewtun)、[Nouamane Tazi](https://huggingface.co/nouamanetazi)、[Elie Bakouch](https://huggingface.co/eliebak)、[Ed Beeching](https://huggingface.co/edbeeching)、[Carlos Miguel Patiño](https://huggingface.co/cmpatino)、[Clémentine Fourrier](https://huggingface.co/clefourrier)、[Thibaud Frere](https://huggingface.co/tfrere)、[Anton Lozhkov](https://huggingface.co/anton-l)、[Colin Raffel](https://huggingface.co/craffel)、[Leandro von Werra](https://huggingface.co/lvwerra)、[Thomas Wolf](https://huggingface.co/thomwolf)）发布于 **2025 年 10 月 30 日**。本页及后续章节提供全本中文精译与互动精读双版本。
</div>

## 引言

在今天，训练一个高性能大语言模型（LLM）究竟需要付出什么？<d-footnote>预计阅读时间：2–4 天。</d-footnote>

公开发表的研究论文往往把这件事描绘得顺理成章：富有战略眼光的架构选型、精心策展的数据集、充足的算力投入。最终呈现的结果光鲜亮丽，消融实验结构清晰、干净利落，事后看来每一个决策都显得理所当然。但这些报告只展示了行之有效的做法，并多少带着一层“事后美化”的滤镜——它们不会记录凌晨两点排查数据加载器（dataloader）的煎熬，不会记录突如其来的 Loss Spike（损失尖峰），更不会提及那个悄无声息毁掉整个训练过程的微妙张量并行（Tensor Parallelism）Bug（后文将会详述！）。真实的模型训练要混乱得多、迭代频繁得多，且充满了永远不会写进最终论文的艰难抉择。

欢迎随我们一同走进 [SmolLM3](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) 训练幕后的真实世界——这是一个在 **11T Tokens** 上训练而成的 **3B 参数**多语言推理模型。这不是一本按部就班的常规教程，而是一次对错综复杂的决策之网、意外发现与失败死胡同的抽丝剥茧，正是这些经历让我们深刻理解了打造世界级语言模型所需的一切。

同时，本书也是我们长篇模型训练技术系列的收官之作。此前，我们已经系统探讨过如何大规模构建预训练数据集（[FineWeb](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1)）、如何编排数千张 GPU 协同齐鸣（[The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)），以及如何在流程的每一步挑选最合适的评测基准（[The LLM Evaluation Guidebook](https://github.com/huggingface/evaluation-guidebook)）。现在，我们将所有这些拼图汇聚一处，完整构建一个强大的 AI 模型。我们将带你走过这段完整的旅程——不仅分享最终奏效的配方，更坦诚展示塑造每一个决策的失败案例、基础设施故障与排障过程。你将看到：在小规模消融实验中极具潜力的改动为何有时在扩大规模后失效；我们为何在训练了 1T Tokens 之后毅然重启整个任务；我们如何在保持强劲英文能力的同时，权衡多语言、数学与代码等相互竞争的目标；以及最终我们如何通过后训练打造出一个混合推理（hybrid reasoning）模型。

我们刻意避免把所有做过的事情平铺直叙地列成流水账，而是希望将其编织成一个脉络清晰的实战故事。你可以把本手册视作一份从“我们手头有优质数据集和 GPU 集群”通往“我们真的练出了一个强力模型”的实战指南。我们希望通过如此彻底的开源与透明，弥合前沿研究与工程生产之间的鸿沟，也让你下一次的模型训练之旅少一分混乱。

### 如何阅读本指南

你无需从头到尾一口气读完这本指南——事实上，它的篇幅已经长到几乎不可能在单次阅读中通读完毕。整本手册划分为若干独立模块，你可以按需跳过或单独研读其中任意一部分：

- **训练指南针（Training Compass）**：从高层战略视角探讨你究竟是否应该预训练自己的模型。我们会带你梳理在烧光所有风投资金之前必须自问的根本性问题，以及如何系统化地推演决策过程。这一部分偏重宏观决策；如果你想直奔硬核技术细节，可以直接跳过。
- **预训练（Pretraining）**：紧随训练指南针之后的章节涵盖了构建可靠预训练配方所需的全部知识：如何设计消融实验、如何选择评测体系、如何调配多源数据混合比例、如何进行架构选型、如何调优超参数，以及如何熬过漫长的预训练马拉松。即便你不打算从零预训练，而只是计划做持续预训练（continued pretraining，又称中期训练 / mid-training），这一部分同样极具参考价值。
- **后训练（Post-training）**：在这一部分中，你将掌握榨干预训练基座模型潜力的各类技巧。我们会逐一剖析整个后训练方法家族，从 SFT、DPO、GRPO 一路讲到模型融合（model merging）的“黑魔法”与炼丹术。让这些算法真正发挥威力的窍门大多源于惨痛的教训，我们在这里倾囊相授，希望能帮你少踩一些坑。
- **基础设施（Infrastructure）**：如果说预训练是蛋糕坯，后训练是表面的奶油与樱桃，那么基础设施就是那台工业级烤箱。没有它，一切无从谈起；而一旦它出了故障，原本愉快的周末烘焙就会瞬间变成火灾现场。关于如何理解、剖析和调试 GPU 集群的知识，目前零散分布在互联网各处的文档、代码库和论坛中。本部分将系统讲解 GPU 内部拓扑、CPU/GPU/节点/存储之间的通信模式，以及如何定位并突破性能瓶颈。

那么，该从哪里开始呢？挑一个最让你兴奋的章节，让我们立刻出发！<d-footnote>如果你有任何疑问或想法，欢迎前往 <a href="https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook/discussions" target="_blank">Community 讨论区</a>发起话题！</d-footnote>

## 训练指南针：Why → What → How

{% embed embeds/e01_training-compass.html 520 图 0.1：训练指南针——从 Why 到 What 再到 How 的系统化决策框架 %}

机器学习领域对“优化”有着近乎偏执的热爱。我们紧盯着损失曲线、模型架构和训练吞吐量——毕竟，机器学习的本质就是优化模型的损失函数。然而，在一头扎进这些技术细节之前，有一个更根本的问题常常被忽略：**我们到底应不应该训练这个模型？**

如下图所示的模型发布热力图所呈现的，开源 AI 生态几乎每天都在发布世界级模型：Qwen、Gemma、DeepSeek、Kimi、Llama 🪦、OLMo……这份名单每个月都在变长。它们绝非仅供把玩的研究原型或玩具示例，而是覆盖了惊人应用场景广度的生产级模型——从多语言理解到代码生成与复杂推理无所不包。其中绝大多数都附带宽松的开源许可协议，并拥有活跃的社区随时协助你落地使用。

<figure class="book-figure plotly-embed">
<iframe class="card card--p0" frameborder="0" width="100%" height="600px" src="https://cfahlgren1-model-release-heatmap.hf.space/" loading="lazy"></iframe>
<figcaption>开源大模型发布密度热力图（实时交互视图，来自 Hugging Face Space）</figcaption>
</figure>

这就引出了一个令人不太舒服的事实：**也许你根本不需要训练自己的模型。**

在一本《LLM 训练实战指南》的开篇就提出这个观点，听起来似乎有些反常。但现实中，许多失败的训练项目并非败于糟糕的超参数或满是 Bug 的代码，而是败于一开始就决定去训练一个本不需要的模型。因此，在真正投入训练、钻研 **How（如何执行）** 之前，你必须先回答两个问题：**Why（为什么要训练这个模型）**，以及 **What（应该训练什么样的模型）**。如果没有清晰的答案，你很可能会耗费数月的算力与工程人力，造出一个世界上早已存在的东西——或者更糟，造出一个根本没人需要的东西。

让我们先从 **Why** 说起：如果连目标都没有想清楚，后续的所有决策都无从谈起。

<div markdown="1" class="announce">
📍 **关于本节**

本节与全书其余部分有所不同：它较少涉及具体实验和技术实现细节，而更侧重战略规划。我们将带你逐步判断**是否真的需要从零训练，以及究竟该构建什么样的模型**。如果你已经对自己的 Why 和 What 做过深入思考，完全可以直接跳至[《每一个大模型都始于一次小规模消融实验》](small-ablations/)进入硬核技术深水区。但如果你仍有几分不确定，在这里投入一点时间，很可能会为你省下后续数倍的精力。
</div>

### Why：没人愿意回答的问题

让我们把现实中经常发生的情况摊开来讲。某人（如果足够幸运的话）拿到了一批 GPU 集群的使用权——或许来自科研算力资助，或许来自公司的闲置算力——于是脑海里的推演大概是这样的：“我们手头有 100 张 H100，可以用三个月。来训个模型吧！”模型参数量拍脑袋定下来，数据集把手边能找到的拼凑在一起，训练就此启动。六个月过去，算力预算烧完了，团队士气磨光了，最终产出的模型却束之高阁、无人问津——因为从始至终，没人认真问过一句 **Why（为什么）**。

以下是一些**不该**训练模型的典型理由：

{% embed embeds/e02_wrong-reasons.html 450 图 0.2：不该从零训练模型的典型错误动机 %}

“我们训练了自己的大模型”这句话自带强大的诱惑力，但在投入巨额时间与资源之前，理性的做法是先问清楚：**我们为什么必须训练这个模型？**

下面的流程图梳理了启动大型预训练项目前应当经历的完整思考路径。从技术视角出发，你首先应当确认：是否存在一个现成模型，只需通过提示词工程（prompting）或微调（fine-tuning）就能胜任你的任务。

{% embed embeds/e03_train-model-decision-flowchart.html 520 图 0.3：是否应当从零预训练大模型的决策流程图 %}

<d-footnote>这里讨论的“Why”聚焦于**从零预训练（training from scratch）**。本指南不涵盖模型蒸馏（distillation）或剪枝（pruning）。它们同样是构建高效模型的有效路径，但属于与从零训练不同的工程工作流。若想系统了解相关方法，推荐阅读 NVIDIA 的 <a href="https://arxiv.org/abs/2408.11796" target="_blank">Minitron 论文</a>。</d-footnote>

归根结底，自研定制预训练通常只在三大场景下具有充分合理性：你要开展前沿科学研究、你的生产业务存在极度特定的需求，或者你希望填补开源模型生态中的某项空白。我们来逐一审视这三种情况。

#### 研究（Research）：你想理解什么？

LLM 领域有数之不尽的研究课题可供探索。所有优秀的 LLM 研究项目都有一个共同特征：通常始于一个清晰界定的科学问题，例如：

- 我们能否将这种新型优化器的训练扩展到 10B+ 参数规模的模型？（参见 [《Muon is Scalable for LLM Training》](https://huggingface.co/papers/2502.16982)）
- 在不使用监督微调（SFT）的情况下，仅凭强化学习（RL）本身能否涌现出推理能力？（参见 [《DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning》](https://huggingface.co/papers/2501.12948)）
- 仅使用纯合成的教科书级数据，能否训练出性能出色的小模型？（参见 [《Textbooks Are All You Need》](https://huggingface.co/papers/2306.11644)）
- 仅依靠公开许可协议的数据进行训练，能否达到具有竞争力的模型性能？（参见 [《The Common Pile v0.1: An 8TB Dataset of Public Domain and Openly Licensed Text》](https://huggingface.co/papers/2506.05209)）

把研究假设界定得越具体，并提前规划好验证该假设所需的恰当实验规模，成功的几率就越高。

#### 生产（Production）：为什么不能使用现有模型？

企业在生产场景下无法直接采用现成开源模型，主要源于三大原因：其中两项是技术约束，另一项则关乎合规与治理。

第一个需要自训模型的理由是**领域专属性（domain specificity）**：当你的数据或任务包含高度专业化的词汇表或结构，现有通用模型难以妥善处理时。例如，你可能需要训练：

- 具备独特词表和超长程依赖关系的 DNA 序列模型；
- 需要深度掌握专业术语与严谨推理逻辑的法律或金融垂直模型。

第二个密切相关的理由是**部署约束（deployment constraints）**：你需要针对特定的硬件平台、延迟上限或隐私要求量身定制模型。典型例子包括运行在无人机端侧的 LLM，或是部署在本地专有硬件（如 FPGA）上的推理系统。

这里有一个简单的试金石：先花几天时间，基于 Qwen3、Gemma 3 或其他当前最先进（SOTA）的开源模型搭建原型。通过提示词工程、工具调用（tool use）或后训练（post-training），你能否达成性能目标？如果不能，那或许就真的到了需要自研训练的时候。

即便为了满足业务指标而投入的后训练预算相当可观，它往往仍然比从零训练便宜得多。**在 1T Tokens 上对现有模型进行微调，远比从零开始训练 10T+ Tokens 更具经济性。**<d-footnote>顺带一提，当训练量达到这个级别时，LLM 训练工程师们就会“神奇地”开始把这件事称为中期训练（mid-training），而不再叫后训练（post-training）。</d-footnote>

第三个构建自研内部语言模型的理由是**安全与治理（safety and governance）**：由于你身处强监管行业或高风险应用场景，你需要对训练数据来源、模型行为边界以及迭代更新周期拥有完全的控制权。你必须*精确*知晓模型吃进了哪些数据，并能够向监管机构出具充分证明。在某些情况下，自研模型可能是你唯一的选择。

以上是企业训练内部私有模型的主要原因——那么，那些对外发布开源模型的公司与机构又出于什么考量呢？

#### 战略开源（Strategic Open Source）：你是否看到了可以填补的空白？

经验丰富的 AI 实验室发布新开源模型最常见的动因之一，是他们敏锐地捕捉到了开源生态中的某项具体空白或全新的 AI 使用范式。

这种模式通常遵循如下脉络：你发现了一个尚未被充分挖掘的细分赛道——也许市面上缺少具备超长上下文能力的强力端侧模型，也许现有多语言模型在低资源语种上表现羸弱，又或者行业正迈向类似 [Genie 3](https://deepmind.google/discover/blog/genie-3-a-new-frontier-for-world-models/) 的交互式世界模型，而目前尚无优秀的开源权重模型可用。

与此同时，你有充分理由相信自己能够做得更好：或许你策展出了更高质量的训练数据，摸索出了更优的训练配方，又或者你拥有充足的算力可以在别人未能涉足的方向上进行充分过训练（overtrain）。你的目标清晰且具体——不是空泛的“史上最强模型”，而是“端侧场景下最强的 3B 模型”或“首个支持 1M Token 上下文窗口的小模型”。

这是一个切实可行的目标，一旦成功就能创造巨大价值：开发者会广泛采用你的模型，它可能成为他人的底层基础设施，或是为团队建立起深厚的技术公信力。但要在这个高度竞争的领域取得成功，经验至关重要——你必须清楚什么在工程上真正可行，并具备可靠落地的执行力。为了让这一点更直观，不妨看看 Hugging Face 自身是如何思考这一问题的。

#### Hugging Face 的演进之路

那么，Hugging Face 为什么要训练开源模型？答案很简单：我们构建对开源生态真正有价值的基础设施，去填补鲜有人涉足的空白。<d-footnote>尽管如今已有数以百万计的开放权重（open-weight）模型，但真正坚持训练**完全开源（fully open）**模型的机构屈指可数。除 Hugging Face 之外，还有 <a href="https://allenai.org/" target="_blank">Ai2</a> 以及 <a href="https://marin.community/" target="_blank">斯坦福的 Marin 社区</a>。</d-footnote>

这涵盖数据集、开源工具链以及模型训练本身。我们启动的每一个 LLM 训练项目，无一例外都始于发现了一个生态空白，并相信自己能够做出有意义的贡献。

我们在 GPT-3（[Brown et al., 2020](https://huggingface.co/papers/2005.14165)）发布后启动了首个 LLM 项目。当时看起来几乎没有其他机构在构建开源替代方案，我们非常担心相关核心技术最终会被锁死在少数几家工业界实验室中。于是我们发起了 [BigScience 研讨项目](https://bigscience.huggingface.co/)，旨在训练一个开源版本的 GPT-3。最终诞生的模型便是 [BLOOM](https://huggingface.co/bigscience/bloom)——由数十位贡献者历时一年协力打造，从零构建了训练框架栈、分词器（tokenizer）和预训练语料库，成功预训练出一个 175B 参数的模型。

BLOOM 之后的接力者是 2022 年的 StarCoder（[Li et al., 2023](https://huggingface.co/papers/2305.06161)）。当时 OpenAI 已经为 GitHub Copilot 开发了 Codex（[Chen et al., 2021](https://huggingface.co/papers/2107.03374)），但它是闭源的。打造一个开源替代品显然能为整个生态带来巨大价值。因此，我们与 ServiceNow 合作，在 [BigCode](https://huggingface.co/bigcode) 组织框架下构建了 [The Stack](https://huggingface.co/datasets/bigcode/the-stack) 代码数据集，并训练了 [StarCoder 15B](https://huggingface.co/bigcode/starcoder) 来复现 Codex 的能力。随后的 [StarCoder2](https://huggingface.co/collections/bigcode/starcoder2-65de6da6e87db3383572be1a)（[Lozhkov et al., 2024](https://huggingface.co/papers/2402.19173)）则源于我们的进一步反思：我们本可以训练得更久，而且比起单个庞大的模型，将更小尺寸的模型训练得更加充分或许更具实用价值。于是我们训练了整个模型家族（3B / 7B / 15B），在数万亿 Tokens 上进行训练，规模远超当时任何开源代码模型。

[SmolLM 系列](https://huggingface.co/HuggingFaceTB) 同样延续了这一脉络。我们注意到市面上真正强悍的小模型寥寥无几，而彼时我们刚刚构建出高质量的预训练数据集 [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)。[SmolLM](https://huggingface.co/collections/HuggingFaceTB/smollm-6695016cad7167254ce15966)（135M / 360M / 1.7B）是我们的初代版本；[SmolLM2](https://huggingface.co/collections/HuggingFaceTB/smollm2-6723884218bcda64b34d7db9) 专注于更优的数据配比和更长的训练周期，在多个维度取得了 SOTA 表现；而 [SmolLM3](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) 进一步扩展至 3B 参数规模，同时引入了混合推理（hybrid reasoning）、多语言支持与长上下文能力——这些正是 2026 年社区最为看重的核心特性。

这一策略并不局限于预训练领域：我们训练了 [Zephyr](https://huggingface.co/HuggingFaceH4/zephyr-7b-alpha)，证明直接偏好优化（DPO）在大规模场景下切实有效；发起了 [Open-R1](https://github.com/huggingface/open-r1) 以复现 DeepSeek-R1 的蒸馏管线；发布了面向竞技编程的 [OlympicCoder](https://huggingface.co/open-r1/OlympicCoder-7B)，在国际信息学奥林匹克（IOI）基准上达到 SOTA 水平。此外，我们还向多模态领域拓展，推出了面向视觉理解的 [SmolVLM](https://huggingface.co/collections/HuggingFaceTB/smolvlm-6740bd584b2dcbf51ecb1f39) 和面向具身机器人的 [SmolVLA](https://huggingface.co/lerobot/smolvla_base)。<d-footnote>如果你对 Hugging Face 旗下的科研项目感兴趣，可以在 <a href="https://huggingface.co/science" target="_blank">https://huggingface.co/science</a> 查看完整概览。</d-footnote>

希望本节已经足以说服你：在动手之前，深入思考“为什么要训练一个模型”绝非浪费时间。

在本指南的其余章节中，我们将假定你已经完成了这场灵魂拷问，并且确实拥有充分正当的理由开启训练之旅。

### What：将目标转化为工程决策

既然已经明确了 **Why（为何训练）**，接下来就要确定 **What（训练什么）**。这里的“What”涵盖模型形态（稠密模型 Dense、混合专家模型 MoE、混合架构 Hybrid 或全新架构）、模型参数规模、具体架构细节以及数据配比。一旦想清楚了 Why，你就可以顺理成章地推导出 What，例如：

- 面向端侧的高速模型 → 小尺寸、高推理效率的紧凑架构
- 多语言模型 → 大词表分词器（large tokenizer vocab）
- 超长上下文场景 → 混合架构（hybrid architecture）

除了由业务场景直接驱动的选型之外，还有一类决策服务于训练过程本身——目标是让训练更稳定、样本效率更高或运行速度更快。这类权衡并非总是黑白分明，但你可以将整个决策流程大致划分为两个阶段：

- **规划（Planning）**：在真正跑任何实验之前，先将你的使用场景映射到每一个需要拍板的技术组件。部署环境决定了模型尺寸的硬约束；项目时间表决定了你能够承担多大的架构创新风险；目标能力边界决定了数据集的构成需求。这一阶段的核心，就是把“Why”中的每一条约束逐一转化为“What”里的具体工程规格。
- **验证（Validation）**：一旦确定了基线起点和待选改动清单，就要展开系统化的实验验证。由于每一次测试都伴随着高昂的算力成本，你必须把精力集中在那些有望为目标场景带来实质性提升、或显著优化训练效率的关键改动上。这正是消融实验的用武之地——我们将在下一章[《每一个大模型都始于一次小规模消融实验》](small-ablations/)中深入剖析。

<div markdown="1" class="announce">
📍 **学会识别什么值得测试，而不只是掌握如何运行测试。**

在无关痛痒的选项上做出无懈可击的消融实验，与在关键决策上敷衍了事的消融实验一样，都是在白白浪费算力。
</div>

在接下来的章节里，你将全面了解定义模型时面临的所有技术选项，以及如何通过系统化实验一步步收敛到最优方案。但在正式进入技术深水区之前，我们还想分享几条关于团队组建与项目运作的核心心得——这些经验既来自我们亲手训练模型的切身体会，也来自对业内其他顶尖 LLM 团队的长期观察。

### 核心超能力：迭代速度与数据质量

条条大路通罗马，但我们发现，真正将顶尖 LLM 训练团队与普通团队拉开差距的核心要素，始终是**迭代速度（iteration speed）**。训练大语言模型归根结底是一门“在实践中学习（learning-by-doing）”的工程学科：团队实际训练模型的频次越高，积累的直觉与工程能力就越强。因此，相比一年训一个模型的团队，每个季度都能完成一次完整训练的团队，进步速度要快上几个量级。看看 Qwen 和 DeepSeek 团队就是最好的例证——如今家喻户晓的他们，背后都有着长期坚持高频率、稳定节奏持续发布新模型的扎实履历。

除了迭代速度之外，对 LLM 训练结果影响最深远的因素莫过于**数据策展（data curation）**。工程师们天生容易把精力倾注在模型架构的微调上以期换取性能提升，但真正脱颖而出的 LLM 团队，往往对高质量数据有着超越一切的执念。

另一个与迭代速度紧密相连的要素是**团队规模（team size）**。对于核心预训练任务而言，你其实只需要一支精干的小团队，配以充足的算力即可高效推进。在今天，想要预训练一个类似 Llama 3 级别的基座模型，核心成员可能只需要两到三个人。而当你开始向更多元的训练范式与下游方向拓展（如多模态、多语言、复杂后训练等）时，再相应补充几位领域专家，就能在各个细分赛道都做到极致。

因此，最佳起步策略是：组建一支精干且算力充沛的小团队，保持每两到三个月迭代发布一个新模型的节奏——不出多久，你们就会跻身行业第一梯队。本指南接下来的全部内容，都将聚焦于这样一支顶尖团队的日常硬核技术实战！
