在正式启动大语言模型（LLM）训练之前，我们需要做出一系列关键决策，这些决策将直接塑造模型的最终性能与训练效率：哪种架构最契合我们的应用场景？应该选用什么优化器和学习率调度策略？又该按什么比例混合哪些数据源？

人们经常询问这些决策究竟是如何做出的。许多人以为这只需要深思熟虑的理论推演；尽管战略思考至关重要——正如我们在[上一节（训练指南针）](../index.html)中所讨论的那样——仅靠纸上推演远远不够。大语言模型的行为往往并不符合直觉，听起来理应奏效的假设在实践中常常事与愿违。

举个例子：使用看似“质量最高的数据”并不总能训练出更强的模型。以汇聚了海量人类科学知识的 [arXiv](https://arxiv.org/) 为例，凭直觉，在如此丰富的 STEM 语料上训练应当能产出更卓越的模型，对吧？但在实践中并非如此，对于小参数模型甚至会损害性能<d-footnote>Shao et al., <em>DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models</em> (2024), <a href="https://arxiv.org/abs/2402.03300" target="_blank">arXiv:2402.03300</a>。</d-footnote>。原因在于：尽管 arXiv 论文知识密度极高，但其领域高度专业化、文风局限于狭义学术范式，与模型最擅长从中习得通用表征的多样化通用文本截然不同。

既然盯着问题冥思苦想无法给出答案，我们该如何弄清什么方法真正有效？答案是：像严谨的经验主义者一样，运行大量实验！机器学习并非纯数学，而是一门彻头彻尾的实验科学。

> **旁注**：从许多方面来看，当今的机器学习很像统计力学诞生之前的热力学——尽管更深层的理论解释仍在逐步浮现，但我们已经掌握了行之有效的经验定律与工程设计原则。

既然这些实验将指引我们做出诸多核心决策，把实验体系搭建好就显得尤为关键。我们对消融实验本质上有两大核心诉求：

1. **速度（Speed）**：运行速度必须尽可能快，以便高频迭代。能跑的消融实验越多，能验证的假设就越多。
2. **可靠性（Reliability）**：必须具备足够强的区分度（Discriminative Power）。如果我们盯着的指标在早期无法有效区分不同配置的优劣，消融实验就几乎提供不了任何洞见（而如果指标本身充满噪声，我们就会陷入追逐噪声的陷阱！）。更多细节可参考我们关于将 FineWeb 扩展至 1000+ 种语言的[技术博客](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fine-tasks)。

不过，在动手配置消融实验之前，我们还需要就架构类型与模型规模做出几项基础抉择。在训练指南针的指引下，这些抉择将直接影响训练框架的选择、算力预算的分配以及起始基线模型的确定。

对于 SmolLM3，由于我们的目标是端侧部署的小模型，我们采用了 3B 参数量的稠密（Dense）Llama 风格架构。但正如你在[模型架构设计](../architecture-design/)一章中将看到的，混合专家模型（MoE）或混合架构（Hybrid）可能更适合你的应用场景，不同模型规模也伴随各自独特的权衡。我们会在后续章节深入探讨这些选择并展示决策方法；现在，先从最具操作性的第一步开始：选择你的基线模型。

## 选择你的基线模型

每一个成功的模型都建立在经过验证的坚实底座之上，并在此基础上针对自身需求进行定制修改。Qwen 在训练其初代模型家族时，从 Llama 架构起步<d-footnote>Bai et al., <em>Qwen Technical Report</em> (2023), <a href="https://arxiv.org/abs/2309.16609" target="_blank">arXiv:2309.16609</a>。</d-footnote>；Meta 训练 Llama 3 时，从 Llama 2 起步；Kimi K2 则从 DeepSeek-V3 的 MoE 架构起步。这一原则不仅适用于模型架构，同样适用于训练超参数与优化器选择。

原因何在？打磨出优秀的架构与训练配置，凝聚了众多机构长达数年的迭代心血。标准 Transformer 以及 Adam 等优化器已经历过成千上万次实验的千锤百炼——社区早已踩过它们的失效坑、排除了数值不稳定问题、并将底层算子实现优化到了极致。站在经过验证的底座上，意味着直接继承这些宝贵的集体经验；从零重造轮子，则意味着你得亲自把别人踩过的每一个坑再踩一遍。

一个优秀的起始基线架构应当满足以下四个条件：

- **匹配你的约束条件**：与目标部署环境和应用场景高度契合；
- **在大规模训练中得到过验证**：在相近或更大参数规模、数万亿 Token 级别的训练中表现可靠；
- **文档完备**：拥有在开源模型中被验证有效的公开超参数配置；
- **具备良好的框架支持**：理想情况下，应同时获得你拟采用的训练框架与推理框架的原生支持。

以下是一份截至撰写时（2026 年初）、面向不同架构类型与参数规模的 2025 年强基线参考清单（非穷举）：

| 架构类型 | 模型家族 | 参数规模 |
| --- | --- | --- |
| **稠密（Dense）** | [Llama 3.1](https://huggingface.co/collections/meta-llama/llama-31-669fc079a0c406a149a5738f) | 8B, 70B |
| **稠密（Dense）** | [Llama 3.2](https://huggingface.co/collections/meta-llama/llama-32-66f448ffc8c32f949b04c8cf) | 1B, 3B |
| **稠密（Dense）** | [Qwen3](https://huggingface.co/collections/Qwen/qwen3-67dd247413f0e2e4f653967f) | 0.6B, 1.7B, 4B, 14B, 32B |
| **稠密（Dense）** | [Gemma 3](https://huggingface.co/collections/google/gemma-3-release-67c6c6f89c4f76621268bb6d) | 12B, 27B |
| **稠密（Dense）** | [SmolLM2](https://huggingface.co/collections/HuggingFaceTB/smollm2-6723884218bcda64b34d7db9), [SmolLM3](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) | 135M, 360M, 1.7B, 3B |
| **混合专家（MoE）** | [Qwen3 MoE](https://huggingface.co/collections/Qwen/qwen3-67dd247413f0e2e4f653967f) | 30B-A3B, 235B-A122B |
| **混合专家（MoE）** | [gpt-oss](https://huggingface.co/collections/openai/gpt-oss-68911959590a1634ba11c7a4) | 21B-A3B, 117B-A5B |
| **混合专家（MoE）** | [Kimi Moonlight](https://huggingface.co/moonshotai/Moonlight-16B-A3B-Instruct) | 16B-A3B |
| **混合专家（MoE）** | [Kimi K2](https://huggingface.co/collections/moonshotai/kimi-k2-6871243b990f2af5ba60617d) | 1T-A32B |
| **混合专家（MoE）** | [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3) | 671B-A37B |
| **混合架构（Hybrid）** | [Zamba2](https://huggingface.co/Zyphra/models?search=zamba2) | 1.2B, 2.7B, 7B |
| **混合架构（Hybrid）** | [Falcon-H1](https://huggingface.co/collections/tiiuae/falcon-h1-6819f2795bc406da60fab8df) | 0.5B, 1.5B, 3B, 7B, 34B |
| **MoE + Hybrid** | [Qwen3-Next](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) | 80B-A3B |
| **MoE + Hybrid** | [MiniMax-01](https://huggingface.co/MiniMaxAI/MiniMax-Text-01) | 456B-A46B |
| **MoE + Hybrid** | [MiMo-V2-Flash](https://huggingface.co/XiaomiMiMo/MiMo-V2-Flash) | 309B-A15B |

确定你的架构类型，挑选一个参数量与目标接近的基线模型即可。不必在这个起点上过度纠结，因为你最初选择的架构并非一成不变。在下一章中，你将看到如何一步步把起始基线演进为最适合自身需求的最优架构。

### 修改基线：去风险化（Derisking）的工程纪律

现在你已经有了一个行之有效且贴合场景的基线。你完全可以就此停手、直接开训，只要数据配比过关，大概率就能得到一个不错的模型——许多成功项目正是这么做的。然而，现成基线并不是针对你的特定约束优化出来的，它们反映的是原作者的应用场景与部署目标。因此，通常存在一些值得尝试的改动来更好地对齐你的目标。但请记住，每一项架构改动都伴随着风险：它可能提升性能，也可能拖垮模型，或者毫无收益却白白烧掉了宝贵的消融算力。

让你始终不偏离正轨的核心纪律就是**去风险化（Derisking）**：未经实验证实有益的改动，绝不引入。

<div markdown="1" class="announce">

**📍 什么才算“已去风险化（Derisked）”？**

当一项改动通过实验证明：它要么能明确提升目标能力上的指标表现，要么能带来实质性的工程收益（例如更快的推理速度、更低的显存占用、更好的训练稳定性），且不会导致性能下降超出可接受范围时，才算完成了去风险化。

</div>

棘手之处在于，基线模型与训练配置中包含大量可调整的组件：注意力机制、位置编码、激活函数、优化器、训练超参数、归一化方案、模型排布等等。每一个组件都代表一个潜在的实验维度，且它们之间往往存在非线性的耦合交互。你既没有时间也没有算力去穷举每一种改动或遍历所有组合交互。

因此，正确的做法是：先围绕当前基线测试最有潜力的改动；一旦某项改动经验证有效，就将其合入以形成新的基线，再基于新基线测试下一项改动。如果算力预算充裕，也可以单独验证各项改动并执行留一法（Leave-One-Out）消融分析。切忌掉进两个陷阱：对所有超参数做穷举式网格搜索（Grid Search），或者每出一篇新论文就把最新的架构变体挨个测一遍。

> **旁注**：关于这一方法论在实践中的精彩运用，推荐阅读 ScaleRL 论文<d-footnote>Khatri et al., <em>The Art of Scaling Reinforcement Learning Compute for LLMs</em> (2025), <a href="https://arxiv.org/abs/2510.13786" target="_blank">arXiv:2510.13786</a>。</d-footnote>。

<div markdown="1" class="takeaway">

**🎯 战略性实验原则**

光知道“怎么跑实验”还不够，更关键的是知道“哪些实验值得跑”。在测试任何改动之前，先问自己两个问题：
- 这项改动有助于我特定的应用场景吗？
- 这项改动能够优化我的训练效率或稳定性吗？

如果两者的答案都不是明确的“是”，直接跳过它。

</div>

既然你已经掌握了如何通过战略规划筛选出高潜力方向，接下来就该进入实证验证环节。下文将展示如何在实践中真正测试这些改动——包括如何搭建可靠的实验体系、解读实验结果以及避开常见陷阱。而在后续章节中，我们将给出关于架构、数据、基础设施与训练决策的大量具体消融案例。

## 选择训练框架

我们要做的第一个实操决策，是选定用于正式训练——并顺理成章用于运行全部消融实验——的训练框架。

> **旁注**：千万别逞英雄，在消融实验和正式大模型训练之间临时更换训练框架。那是一条通往痛苦深渊的不归路。

这一决策需要在三个核心维度之间取得平衡：

1. 框架必须原生支持我们的目标架构，或者允许我们以较低成本进行扩展；
2. 它必须稳定且达到生产级就绪标准，不会在训练中途莫名其妙地崩溃；
3. 它应具备出色的训练吞吐量，以便我们快速迭代并榨干每一分算力预算。

在实践中，这三项要求往往相互掣肘、形成权衡。下面我们对比一下当前主流的几种选择：

| 训练框架 | 功能丰富度 | 实战检验 | 性能优化 | 代码行数（核心 / 总计） | 可扩展性与调试难度 |
| --- | --- | --- | --- | --- | --- |
| **Megatron-LM** | ✅ 功能全面 | ✅ Kimi K2、Nemotron | ✅ 3D 并行先驱 | 93k / 269k | ⚠️ 新手上手较难 |
| **DeepSpeed** | ✅ 功能全面 | ✅ BLOOM、GLM | ✅ ZeRO 与 3D 并行先驱 | 94k / 194k | ⚠️ 新手上手较难 |
| **TorchTitan** | ⚡ 功能持续扩展中 | ⚠️ 较新，但经 PyTorch 团队测试 | ⚡ 针对稠密模型已优化，MoE 持续改进中 | 7k / 9k | ⚡ 中等：需具备并行计算功底 |
| **Nanotron** | 🎯 精简高效，专为 HF 预训练定制 | ✅ 已验证（StarCoder、SmolLM） | ✅ 深度优化（Ultra-Scale Playbook） | 15k / 66k | ⚡ 中等：需具备并行计算功底 |

上表总结了主流框架之间的核心权衡（前三款框架的代码行数引自 TorchTitan 技术报告<d-footnote>Liang et al., <em>TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training</em> (2025), <a href="https://arxiv.org/abs/2410.06511" target="_blank">arXiv:2410.06511</a>。</d-footnote>）。我们来逐一剖析：

- NVIDIA 的 [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) 历经多年打磨、久经沙场，支撑了包括 Kimi K2 在内的众多旗舰模型<d-footnote>Kimi Team, <em>Kimi K2: Open Agentic Intelligence</em> (2025), <a href="https://arxiv.org/abs/2507.20534" target="_blank">arXiv:2507.20534</a>。</d-footnote>。它吞吐表现稳健，涵盖了绝大多数生产级特性；但成熟的代价是高复杂度——对于新手而言，代码库很难理清脉络并进行定制修改。
- [DeepSpeed](https://github.com/deepspeedai/DeepSpeed) 属于同一阵营。作为 ZeRO 显存优化技术的开创者，它驱动了 BLOOM、GLM 等知名模型。与 Megatron-LM 一样，它久经实战且深度优化，但也面临相同的复杂度门槛：庞大的代码库（总计 19.4 万行）对初学者极具威慑力，尤其在实现自定义特性或排查非预期行为时颇为棘手。
- 另一端，PyTorch 团队近期推出的 [TorchTitan](https://github.com/pytorch/torchtitan) 则轻巧得多，凭借紧凑模块化的代码结构极易阅读与导航。它具备预训练所需的核心功能，非常适合快速实验。但作为后起之秀，它经历的极限实战尚不如前两者，在高速迭代开发中偶尔会出现一定不稳定性。
- [Nanotron](https://github.com/huggingface/nanotron) 是我们从零自研的训练框架。这赋予了我们极高的灵活性，也促使团队对大规模预训练建立了透彻理解——这些洞察最终沉淀为《[Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)》。开源之后，我们也收获了大量宝贵的社区反馈，但在多数情况下仍需自己率先把新特性打磨至生产级稳定。目前 Nanotron 已支持我们所需的全部生产特性，但 MoE 等方向的支持仍在持续完善中。

从零自研在我们的情境下是合理的，但它需要团队投入大量工程精力与时间去排障和补齐缺失特性。一个极具性价比的替代方案是：**Fork 一个现有框架并按需二次开发**。例如，Thinking Machines Lab 就通过 [Fork TorchTitan](https://x.com/cHHillee/status/1949470943291805832) 构建了其内部预训练库。

归根结底，框架选型取决于你团队的技术栈积累、目标特性清单，以及你愿意在“自研开发”与“拿来即用的生产稳定性”之间投入多少时间成本。

如果有多个框架同时满足你的功能需求，不妨直接在你的目标硬件上实测它们的吞吐量。对于追求快速实验和极限迭代的项目而言，代码库更简洁的框架往往胜出。

## 消融实验设计

选定训练框架后，接下来就需要设计消融实验方案。我们的实验必须满足一对精妙的平衡：规模要足够小以保证快速迭代，但又要足够大以确保能产出清晰信号并可靠外推至最终大模型。

### 搭建消融实验框架

消融实验的核心目的，是在小尺度上跑出能够让我们有信心外推到最终生产训练的结论。

实践中主要有两种路径。**第一种路径**是保持目标模型参数规模不变，但减少训练 Token 数。例如在 SmolLM3 的消融阶段，我们直接用完整的 3B 参数模型训练 100B tokens，而非最终的 11T tokens。**第二种路径**则适用于目标模型过于庞大的场景：使用更小的代理模型（Proxy Model）做消融。比如 Kimi 在研发总参数 1T、激活参数 32B 的 K2 模型时，如果每轮消融都用全尺寸模型，算力开销将高不可攀，因此他们采用了一个总参数 3B、激活参数 0.5B 的 MoE 模型来执行部分消融实验<d-footnote>同前引 Kimi K2 技术报告（arXiv:2507.20534）。</d-footnote>。

一个绕不开的关键问题是：小尺度的实验结论真的能迁移到大尺度吗？根据我们的经验，**如果某项改动在小尺度上就损害了性能，你可以放心地在大尺度上将其排除**；但**如果某项改动在小尺度上表现有效，你必须确保训练了足够多的 Token，才能以较高置信度断定该收益能够外推至更大规模**。消融训练得越久、代理模型越接近最终目标模型，外推的可靠性就越高。

我们决定采用一个标准的原生（Vanilla）Transformer 作为所有消融实验的统一基线。主力配置是遵循 [Llama 3.2 1B](https://huggingface.co/meta-llama/Llama-3.2-1B) 架构的 1B Transformer，训练 45B tokens。使用[这份 Nanotron 配置文件](https://huggingface.co/datasets/HuggingFaceTB/training-guide-nanotron-configs/blob/main/baseline_config_1B.yaml)，在单节点 8 张 H100 上跑完一轮大约需要一天半（单卡吞吐约 42k tokens/s）。

> **旁注**：尽管对于该参数规模的模型而言，[Chinchilla 最优](https://arxiv.org/abs/2203.15556)训练量大约在 35B tokens 左右，但我们刻意训练至 45B tokens，以获取更稳定的评测信号。

我们的 1B 基线配置文件以结构化的 YAML 格式完整记录了所有关键训练细节，核心片段如下：

```yaml
## Datasets and mixing weights
data_stages:
- data:

    dataset:
      dataset_folder:
      - fineweb-edu
      - stack-edu-python
      - finemath-3plus

      dataset_weights:
      - 0.7
      - 0.2
      - 0.1

## Model architecture, Llama 3.2 1B configuration
model:
  model_config:
    hidden_size: 2048
    num_hidden_layers: 16
    num_attention_heads: 32
    num_key_value_heads: 8  
    intermediate_size: 8192
    max_position_embeddings: 4096
    rope_theta: 50000.0
    tie_word_embeddings: true

## Training hyperparameters, AdamW with cosine schedule
optimizer:
  clip_grad: 1.0
  learning_rate_scheduler:
    learning_rate: 0.0005
    lr_decay_starting_step: 2000
    lr_decay_steps: 18000
    lr_decay_style: cosine
    lr_warmup_steps: 2000
    lr_warmup_style: linear
    min_decay_lr: 5.0e-05
  optimizer_factory:
    adam_beta1: 0.9
    adam_beta2: 0.95
    adam_eps: 1.0e-08
    name: adamW

## Parallelism, 1 node
parallelism:
  dp: 8  # Data parallel across 8 GPUs
  tp: 1  # No tensor or pipeline parallelism needed at 1B scale
  pp: 1 

## Tokenizer
tokenizer:
  tokenizer_max_length: 4096
  tokenizer_name_or_path: HuggingFaceTB/SmolLM3-3B

## Batch size, sequence length and total training for 30B tokens
tokens:
  batch_accumulation_per_replica: 16
  micro_batch_size: 3 # GBS (global batch size)=dp * batch_acc* MBS * sequence=1.5M tokens
  sequence_length: 4096
  train_steps: 20000 # GBS * 20000 = 30B
 
...
```

在开展消融实验时，我们会根据测试目标精准修改对应字段，同时锁定其余全部配置不变：验证[架构设计选择](../architecture-design/)时修改 `model` 字段；验证[优化器与训练超参数](../architecture-tok-opt/)时修改 `optimizer` 字段；验证[数据策展配方](../data-curation/)时则修改 `data_stages` 字段。

<div markdown="1" class="algorithm">

**☝️ 每次只改动一个变量**

每一组消融实验只改变一个变量，其余一切保持严格一致。如果你同时改了多个配置且指标提升了，你根本无法知道究竟是哪一项起了作用。务必逐项单独测试，再将验证成功的改动组合起来重新评估。

</div>

在运行架构消融时，某些改动会显著改变模型的总参数量。例如，从共享词嵌入（Tied Embeddings）切换为非共享词嵌入（Untied Embeddings）会使嵌入层参数翻倍；而将多头注意力（MHA）替换为分组查询注意力（GQA）或多查询注意力（MQA）则会大幅削减注意力层参数（这些概念我们很快会在下一章详述）。

为了保证对比的公平性，我们需要精确追踪参数量，并在必要时微调其他结构超参（如 `hidden_size` 或 `num_hidden_layers`），使对比模型的总参数规模大致保持一致。以下是我们用于估算不同配置参数量的简易函数：

```python
from transformers import LlamaConfig, LlamaForCausalLM

def count_parameters(
    tie_embeddings=True,
    num_key_value_heads=4,
    num_attention_heads=32,
    hidden_size=2048,
    num_hidden_layers=16,
    intermediate_size=8192,
    vocab_size=128256,
    sequence_length=4096,
):
    config = LlamaConfig(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        intermediate_size=intermediate_size,
        vocab_size=vocab_size,
        max_position_embeddings=sequence_length,
        tie_word_embeddings=tie_embeddings,
    )
    model = LlamaForCausalLM(config)  
    return f"{sum(p.numel() for p in model.parameters())/1e9:.2f}B"
```

我们还提供了一个交互式工具，用于直观展示稠密 Transformer 的参数分布情况。在制定架构决策或搭建消融配置时，它能派上大用场。

{% embed embeds/e04_parameter-calculator.html 450 交互式工具：稠密 Transformer 参数分布计算器（Parameter Calculator） %}

> **旁注**：该计算器默认采用主流标准架构假定——门控前馈网络（Gated FFN，如 SwiGLU）、标准注意力头维度（`hidden_size / num_heads`），以及每个 Transformer 层包含两个层归一化（LayerNorm / RMSNorm），未计入偏置项（Bias，若使用）。

### 如何判断什么有效：评测体系设计

消融实验启动后，我们究竟该如何判断哪些方案有效、哪些无效？

所有模型训练者的第一直觉往往是紧盯训练损失（Loss）——没错，Loss 确实很重要，你希望看到它平滑下降，不出现剧烈尖峰（Spike）或发散。对于许多架构级选择而言，预训练 Loss 与下游任务表现高度相关，甚至足以作为判据<d-footnote>Chen et al., <em>Scaling Laws for Predicting Downstream Performance in LLMs</em> (2025), <a href="https://arxiv.org/abs/2410.08527" target="_blank">arXiv:2410.08527</a>。</d-footnote>。然而，仅仅依赖 Loss 并不总是可靠。拿数据消融来说，在维基百科（Wikipedia）上训练得到的 Loss 往往低于网页语料（因为维基百科行文规整，下一个 Token 更容易预测），但这绝不意味着你得到了一个能力更强的模型。同样，一旦你在不同实验间更换了分词器（Tokenizer），由于文本切分粒度发生变化，Loss 之间便不再具有直接可比性。此外，某些改动可能专门影响推理或数学等特定能力，但这种局部变化很容易被全局平均 Loss 所淹没。最后同样重要的是，即便预训练 Loss 已经趋于收敛，模型在下游任务上的表现依然可能持续提升<d-footnote>Liu et al., <em>Same Pre-training Loss, Better Downstream: Implicit Bias Matters for Language Models</em> (2022), <a href="https://arxiv.org/abs/2210.14199" target="_blank">arXiv:2210.14199</a>。</d-footnote>。

因此，我们需要更细粒度的评测手段来洞察全貌、捕捉这些微妙差异。最自然的做法是引入下游任务评测，覆盖世界知识、语言理解、逻辑推理以及任何对我们至关重要的垂直领域。

在消融实验中，核心在于精选能够提供清晰早期信号的基准任务，同时剔除高噪声基准。在 [FineTasks](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fine-tasks) 与 [FineWeb2](https://arxiv.org/pdf/2506.20920) 中，可靠的评测任务由以下四项基本原则界定：

- **单调性（Monotonicity）**：随着训练步数增加，基准得分应持续稳定上升；
- **低噪声（Low noise）**：使用相同配置但不同随机种子训练多个模型时，基准得分不应剧烈波动；
- **高于随机基线（Above-random performance）**：许多高阶能力只在训练后期才涌现，如果某项任务在很长一段时间内都停留在随机猜测水平，它对早期消融毫无用处（例如采用多选题格式的 MMLU 就是如此，下文会详细解释）；
- **排序一致性（Ranking consistency）**：若方案 A 在训练早期优于方案 B，这种相对排位应随着训练推进保持稳定。

一项评测任务的质量还取决于**任务形式（Task Formulation，即如何向模型提问）**以及**指标选择（Metric Choice，即如何计算答案得分）**。

业界常见的三种任务形式是：**多项选择格式（Multiple Choice Format，MCF）**、**完形填空格式（Cloze Formulation，CF）**以及**自由生成格式（Free-form Generation，FG）**。在 MCF 中，模型需要从提示词（Prompt）里显式给出的、带 A/B/C/D 前缀的选项中选出正确答案（如标准 MMLU 评测）。在 CF 中，我们不在 Prompt 中列出所有选项，而是分别计算各个候选答案的续写似然概率，比较哪一个更可能出现。在 FG 中，我们直接评估模型在给定 Prompt 下贪心解码（Greedy Generation）输出的准确率。FG 对模型的隐含知识储备要求极高，在正式全量训练前的短周期预训练消融中通常难度过大、难以产生有效区分信号。因此，在小规模消融实验中，我们聚焦于多选类任务形式（MCF 或 CF）。

<div markdown="1" class="announce">

**📍 提示**

对于经过后训练（Post-training）的模型，自由生成（FG）将成为主力评测形式，因为此时我们需要检验模型是否真正能够生成高质量、有帮助的完整回复。关于后训练评测体系，详见《[超越基座模型（上）：后训练指南针、评测体系与 SFT 实战](../post-training-sft/)》。

</div>

已有研究表明，模型在训练早期很难掌握 MCF 格式，因此 CF 更适合提取早期信号<d-footnote>参见 Gu et al., <em>OLMES: A Standard for Language Model Evaluations</em> (2025), <a href="https://arxiv.org/abs/2406.08446" target="_blank">arXiv:2406.08446</a>；Du et al., <em>Understanding Emergent Abilities of Language Models from the Loss Perspective</em> (2025), <a href="https://arxiv.org/abs/2403.15796" target="_blank">arXiv:2403.15796</a>；以及 Li et al., <em>DataComp-LM</em> (2025), <a href="https://arxiv.org/abs/2406.11794" target="_blank">arXiv:2406.11794</a>。</d-footnote>。据此，我们在小规模消融中统一采用 CF，并在主训练阶段接入 MCF（它在训练中后期能提供更佳信号）。在 CF 这类基于序列似然度的评测中，我们计算准确率的方式是：统计“正确答案拥有最高**按字符数归一化的对数概率（Log Probability Normalized by Character Count）**”的题目占比。按字符数归一化可以有效防止模型偏向更短的候选答案。

> **旁注**：MMLU MCF 何时突破随机水平取决于模型规模与训练数据。OLMES 论文（arXiv:2406.08446）发现 7B Transformer 在训练约 500B tokens 后开始呈现高于随机的表现；而在我们的 SmolLM2（1.7B）训练中，这一拐点出现在 6T tokens 之后<d-footnote>Allal et al., <em>SmolLM2: When Smol Goes Big -- Data-Centric Training of a Small Language Model</em> (2025), <a href="https://arxiv.org/abs/2502.02737" target="_blank">arXiv:2502.02737</a>。</d-footnote>。Du et al.（2025）指出，其本质在于预训练 Loss 降低到了某个特定阈值以下。

我们的消融评测套件沿用了 [FineWeb](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1) 消融实验的基准组合，但剔除了实测噪声过大的 SIQA；同时针对数学、代码与长上下文消融，分别加入了 GSM8K、HumanEval 以及长上下文基准 RULER。这套组合涵盖多种题型，全面检验世界知识、逻辑推理与常识能力（详见下表）。为了加快评测速度（代价是引入少量额外方差），我们在每项基准中仅抽样评测 1,000 道题（GSM8K、HumanEval 和 RULER 除外——它们在 3B 的 SmolLM3 消融中全量评测，但在 1B 实验中略去）。如前所述，所有多项选择类基准均采用 CF 格式评测。此外，在多语言消融与正式主训练中，我们还会追加更多多语言基准（详见后文）。全部评测均通过 [LightEval](https://github.com/huggingface/lighteval) 执行。各基准的核心特征汇总如下：

| 评测基准 | 能力领域 | 任务类型 | 题目数量 | 考查内容 |
| --- | --- | --- | --- | --- |
| MMLU | 综合知识 | 多项选择 | 14k | 覆盖 57 个学科的广泛学术知识 |
| ARC | 科学与推理 | 多项选择 | 7k | 中小学科学推理题 |
| HellaSwag | 常识推理 | 多项选择 | 10k | 日常情境下的常识推理（叙事补全） |
| WinoGrande | 常识推理 | 二选一 | 1.7k | 需结合世界知识的代词指代消歧 |
| CommonSenseQA | 常识推理 | 多项选择 | 1.1k | 关于日常概念的常识问答 |
| OpenBookQA | 科学 | 多项选择 | 500 | 结合基础科学事实的推理题 |
| PIQA | 物理常识 | 二选一 | 1.8k | 关于日常物体的物理常识推理 |
| GSM8K | 数学 | 自由生成 | 1.3k | 小学数学应用题 |
| HumanEval | 代码 | 自由生成 | 164 | 根据函数文档字符串合成 Python 函数 |

下面我们可以直接浏览各评测基准中的具体样例，直观感受它们到底在考什么：

<iframe src="https://huggingface.co/datasets/HuggingFaceTB/llm-benchmarks-viewer/embed/viewer/default/mmlu" class="card card--p0" frameborder="0" width="100%" height="450px"></iframe>

你也可以前往[完整交互版数据浏览器](https://huggingface.co/datasets/HuggingFaceTB/llm-benchmarks-viewer/viewer)翻阅各个基准的题目样例。可以看到，MMLU 和 ARC 以多选题形式考查事实知识，GSM8K 要求推导出数学题的精确数值解，而 HumanEval 则要求写出完整可运行的 Python 代码。正是这种题型多样性，确保了我们在整个消融周期内能够立体监测模型的各项能力维度。

**消融实验应当选用怎样的数据配比？**

在进行**架构消融**时，我们使用一组固定的高质量混合数据集，确保能在多类任务上快速获得清晰早期信号：英文通用知识（[FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)）、数学（[FineMath](https://huggingface.co/datasets/HuggingFaceTB/finemath)）以及代码（[Stack-Edu-Python](https://huggingface.co/datasets/HuggingFaceTB/stack-edu)）。架构层面的结论通常能够很好地迁移到其他数据集和领域（包括多语言数据），因此架构消融的数据配比可以保持简洁。

在进行**数据消融**时，我们采取恰好相反的策略：严格锁定模型架构不变，系统性地调整数据配比，以精确量化不同数据源对模型性能的影响。

> **旁注**：有时不同消融实验之间的评测分差非常细微。如果算力预算允许，不妨使用不同的随机种子将同一组消融实验重跑几次，以摸清结果的随机波动幅度。

一套扎实的消融实验体系，其真正价值远不止于帮你炼出一个好模型。当正式主训练突发异常时（无论准备多充分，异常总会发生），它能让你对之前做出的每一项决策心中有数，并迅速锁定哪些组件未经充分验证。这种前期投入不仅能节省大量排障时间，更能在关键时刻守护你未来的精神健康。

### 估算消融实验的算力成本

消融实验威力巨大，但它实打实地消耗 GPU 机时，因此务必提前算清这笔算力账。下表列出了 SmolLM3 预训练阶段的完整算力开销拆解：涵盖主训练运行（计入偶发停机）、训练前与训练中的消融实验，以及一次意外扩展故障导致的重启与排障算力（后文将详述此次故障）。

| 阶段 | GPU 数量 | 天数 | GPU 小时（GPU Hours） |
| --- | --- | --- | --- |
| 主预训练运行（Main pretraining run） | 384 | 30 | 276,480 |
| 消融实验（预训练阶段） | 192 | 15 | 69,120 |
| 消融实验（中期训练 Mid-training 阶段） | 192 | 10 | 46,080 |
| 训练重启 / 故障排查 | 384 / 192 | 3 / 4 | 46,080 |
| **总算力成本** | - | - | **437,760** |

> **旁注**：我们估算全流程的评测开销略低于 10,000 GPU 小时。整套完整评测套件（英文、多语言、数学与代码）单卡耗时约 1.5 小时，在 11T tokens 训练全程中我们每 10B tokens 评测一次，外加大量消融实验评测。其中长上下文评测尤为昂贵，单次运行需占用 8 张 GPU 约 1 小时。

这组数字揭示了一个至关重要的事实：消融实验与排障总计消耗了 **161,280 GPU 小时**，**超过了主训练运行开销（276,480 GPU 小时）的一半**。在整个 SmolLM3 研发周期中，我们累计跑了超过 100 组消融实验——其中预训练消融耗时 20 天，中期训练消融耗时 10 天，从上述突发训练故障中恢复耗时 7 天。

这再次提醒我们：规划算力预算时必须将消融成本正式纳入账本——总预算应等于**主训练算力 + 消融实验算力 + 应对意外的缓冲余量**。如果你的目标是冲击 SOTA 性能、引入全新的架构创新，或者手头尚未掌握一套经过验证的成熟配方，那么消融实验绝非无足轻重的小打小闹，而是一个体量庞大的核心成本中心。

> **旁注**：当 [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3) 发布时，[全世界都将目光锁定在](https://www.forbes.com/sites/markminevich/2025/02/06/the-6-million-ai-bombshell-how-deepseek-shook-wall-street-and-ai-leadership/)其披露的 560 万美元训练成本上，许多人误以为这就是全部研发投入。事实上，这个数字仅仅反映了最终那一次正式训练的直接开销。真正更为庞大——却往往隐于水面之下——的是前期研究本身的投入：为了打磨出最终配方而进行的大量消融实验、失败尝试与深度排障。考虑到该模型的体量与架构原创性，其整体研发算力成本必然高得多。

在正式步入模型架构设计之前，让我们先立下几条铁律——这是每一位运行实验的工程师都必须恪守的行动准则。

## 实验交战规则（Rules of Engagement）

> **核心提炼（TL;DR）**：保持偏执（Be paranoid）。

**验证你的评测套件。** 在启动任何模型训练之前，务必确认你的评测套件能够准确复现待对比开源模型的官方公布分数。如果套件中包含生成式基准（如 GSM8K），更要拿出十二分的偏执，人工抽查若干样本——核实 Prompt 格式是否正确无误、后处理正则脚本是否准确提取了答案。既然评测指标将主导后续的每一项决策，把这一步彻底做对，是整个项目成败的基石！

**测试每一处改动，无论它看起来多么微小。** 切勿低估一次看似人畜无害的依赖库升级，或者一个“只改了两行代码”的提交（Commit）。这些细微变更极易引入隐蔽的 Bug 或性能偏移，从而悄无声息地污染你的实验结果。你需要为代码库建立覆盖核心关键路径的强测试套件，严防功能与精度回退。

> **旁注**：当然，有时升级到最新版库恰恰能修复潜藏已久的 Bug。想看一个精彩绝伦的侦探式排障案例，强烈推荐阅读 Elana Simon 的[技术博客](https://elanapearl.github.io/blog/2025/the-bug-that-taught-me-pytorch/?t=1)。

**每次只改一件事。** 确保对照实验之间除目标变量外的一切配置完全一致。不同改动之间可能产生出人意料的交互效应，因此务必先独立评估每一项改动的净贡献，再将它们组合起来验证整体叠加效果。

**训练足够多的 Token，并使用充分的评测覆盖。** 如前所述，必须保证评测套件具备良好的能力覆盖度，同时训练足够长的 Token 周期以获取可靠信号。在这两件事上偷工减料，最终只会换来满屏噪声和错误决策。

恪守这些规则或许显得有些谨小慎微，但如果不这么做，代价就是花上好几天去排查一次莫名其妙的性能下滑——最后却发现罪魁祸首不过是几天前一次毫不相干的依赖包升级。请牢记这条黄金准则：一旦你建立起一套可靠的基线配置，**绝不允许任何未经测试的改动混入其中！**
