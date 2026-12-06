## 总结

我们带着一个简单的问题开启了这段旅程：在 2026 年，真正训练出一个高性能的大语言模型（LLM）究竟需要什么？为了回答这个问题，我们完整走过了一条从预训练到后训练的全链路流程——不仅展示了我们所使用的具体技术，更剖析了让这些技术真正奏效背后的工程方法论。

我们从“训练指南针（Training Compass）”切入，建立了一套用于判断“究竟值不值得从头训练”的决策框架，随后展示了如何将业务与能力目标转化为具体的架构决策。你看到了如何搭建可靠的消融实验流水线、逐项隔离验证改动，并将几十亿 Token 级别的小规模实验稳妥地扩展至数万亿 Token 的生产级训练。我们还如实记录了大规模训练中必然涌现的基础设施挑战（吞吐骤降、数据加载器瓶颈、隐蔽的软件 Bug），以及如何借助完备监控与系统化去风险（Derisking）手段及早发现问题、快速定位排障。

同时我们也展示了，将基座模型（Base Model）打磨为真正好用的助手同样需要一套严密的系统工程：在启动任何训练之前先建立评测体系，持续迭代 SFT 数据配比，应用偏好优化（Preference Optimization），并按需通过强化学习（RL）进一步拔高上限。你看到了“直觉测试（Vibe Testing）”如何捕捉到自动化指标漏掉的缺陷，对话模板（Chat Template）如何悄无声息地破坏指令遵循能力，以及为什么数据配比平衡在后训练阶段与预训练阶段同等关键。

纵观预训练与后训练两大阶段，我们反复回到同一组核心工程洞见：**一切假设都通过实验验证，每次只改变一个变量，预期规模化必然以全新的方式暴露故障，并且始终由实际应用场景驱动决策、而非盲目追逐每一篇新论文。**正是遵循这一套流程，我们训练出了 SmolLM3——一款具备竞争力的 3B 参数多语言、长上下文推理模型。在这一路上，我们积累了大量关于“什么有效、什么会崩、出问题时该如何调试”的一手经验，并力求将成功经验与踩坑教训悉数记录于此。

### 接下来做什么？

本指南涵盖了现代 LLM 训练的核心基础，但这一领域仍在飞速演进。如果你想继续深入，以下是几条行之有效的路径：

- **亲自动手跑实验。**阅读别人的消融实验很有启发，但亲自跑通自己的消融实验才能真正领悟哪些因素起决定性作用。挑选一个小模型，搭好评测基准，立刻开始实验。
- **精读训练框架源码。**诸如 Nanotron、TRL 等主流训练框架均已开源。深入阅读其底层实现，能让你看到许多论文一笔带过的关键工程细节。
- **持续追踪前沿工作。**最新一代顶尖模型的技术报告指明了整个领域的演进方向。下方的参考文献章节收录了我们精选的高影响力论文与开源资源清单。

无论你身处探索能力边界的大型实验室，还是在精干小团队中攻克特定垂直问题，我们都希望这份指南能帮助你带着清晰思路与笃定信心开启下一个训练项目。

现在，去动手训练点什么吧。而当你的 Loss 在凌晨两点莫名其妙地飙升（Spike）时，请记住：每一个伟大模型的背后，都藏着一连串硬核的排障故事。愿开源与开放科学之力常伴你左右！

### 致谢

感谢 [Guilherme](https://huggingface.co/guipenedo)、[Hugo](https://huggingface.co/hlarcher) 和 [Mario](https://huggingface.co/mariolr) 提供的宝贵审阅意见，同时感谢 [Abubakar](https://huggingface.co/abidlabs) 在 Trackio 功能特性上给予的帮助。

## 参考文献

以下是一份精选的论文、书籍与技术博客清单，它们在我们的 LLM 训练征途中提供了重要的理论与实践启发。

### LLM 架构

- 稠密模型（Dense Models）：[Llama 3](https://huggingface.co/papers/2407.21783)、[OLMo 2](https://huggingface.co/papers/2501.00656)、[MobileLLM](https://huggingface.co/papers/2402.14905)
- 混合专家模型（MoEs）：[DeepSeek-V2](https://huggingface.co/papers/2405.04434)、[DeepSeek-V3](https://huggingface.co/papers/2412.19437)、[Scaling Laws of Efficient MoEs](https://huggingface.co/papers/2507.17702)
- 混合架构模型（Hybrid Models）：[MiniMax-01](https://huggingface.co/papers/2501.08313)、[Mamba2](https://huggingface.co/papers/2405.21060)

### 优化器与训练参数

- [Muon is Scalable for LLM Training](https://huggingface.co/papers/2502.16982)、[Fantastic Pretraining Optimizers](https://huggingface.co/papers/2509.02046)
- [Large Batch Training](https://arxiv.org/abs/1812.06162)、[DeepSeek LLM](https://arxiv.org/abs/2401.02954)

### 数据策展

- 网页语料（Web）：[FineWeb & FineWeb-Edu](https://huggingface.co/papers/2406.17557)、[FineWeb2](https://huggingface.co/papers/2506.20920)、[DCLM](https://huggingface.co/papers/2406.11794)
- 代码语料（Code）：[The Stack v2](https://huggingface.co/papers/2402.19173)、[To Code or Not to Code](https://huggingface.co/papers/2408.10914)
- 数学语料（Math）：[DeepSeekMath](https://huggingface.co/papers/2402.03300)、[FineMath](https://huggingface.co/papers/2502.02737)、[MegaMath](https://huggingface.co/papers/2504.02807)
- 数据配比（Data Mixtures）：[SmolLM2](https://huggingface.co/papers/2502.02737)、[Does Your Data Spark Joy?](https://huggingface.co/papers/2406.03476)

### 缩放律（Scaling Laws）

- [Kaplan](https://huggingface.co/papers/2001.08361)、[Chinchilla](https://huggingface.co/papers/2203.15556)、[Scaling Data-Constrained Language Models](https://huggingface.co/papers/2305.16264)

### 后训练

- [InstructGPT](https://huggingface.co/papers/2203.02155)：OpenAI 将基座模型转化为实用助手的奠基之作，既是 ChatGPT 的前身，也是人类向卡尔达肖夫指数（Kardashev Scale）攀升进程中的关键一步。
- [Llama 2](https://huggingface.co/papers/2307.09288) 与 [Llama 3](https://huggingface.co/papers/2407.21783)：Meta 发布的极其详尽的 Llama 系列训练技术报告（愿它们安息）。两篇报告均包含了大量关于人类数据采集的一手洞察，涵盖人类偏好数据构建与模型评测两大维度。
- Secrets of RLHF in LLMs：[Part I](https://huggingface.co/papers/2307.04964) 与 [Part II](https://huggingface.co/papers/2401.06080)：这两篇论文干货满满，深入剖析了 RLHF 的工程细枝末节，尤其是如何训练出强劲的奖励模型（Reward Model）。
- [Direct Preference Optimization](https://huggingface.co/papers/2305.18290)：2023 年的突破性论文，一度说服了整个社区放弃在 LLM 上做强化学习（RL）。
- [DeepSeek-R1](https://huggingface.co/papers/2501.12948)：2025 年的突破性论文，反过来又说服了整个社区重新开始在 LLM 上做强化学习（RL）。
- [Understanding R1-Zero-Like Training (Dr. GRPO)](https://huggingface.co/papers/2503.20783)：理解 GRPO 算法固有偏差（Baked-in Biases）及其修正方法的最重要论文之一。
- [DAPO](https://huggingface.co/papers/2503.14476)：字节跳动公开了大量关键实现细节，为社区解锁了稳定的类 R1-Zero 训练配方。
- [ScaleRL](https://huggingface.co/papers/2510.13786)：Meta 为推导强化学习缩放律展现的硬核肌肉——消耗超过 40 万 GPU 小时，确立了一套能在多个算力量级上稳定扩展的 RL 训练配方。
- [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)：一篇文笔极佳的技术博客，揭示了低秩 LoRA 结合强化学习竟能匹敌全参数微调（一个极其出人意料的结论）。
- [Command A](https://huggingface.co/papers/2504.00698)：Cohere 发布的极其详尽的技术报告，系统阐述了多种高效开展 LLM 后训练的实战策略。

### 基础设施

- [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)
- [Jax scaling book](https://jax-ml.github.io/scaling-book/)
- [Modal GPU Glossary](https://modal.com/gpu-glossary/readme)

### 训练框架

- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
- [DeepSpeed](https://github.com/deepspeedai/DeepSpeed)
- [TorchTitan](https://github.com/pytorch/torchtitan)
- [Nanotron](https://github.com/huggingface/nanotron/)
- [NanoChat](https://github.com/karpathy/nanochat)
- [TRL](https://github.com/huggingface/trl)

### 评测

- [LLM Evaluation Guidebook](https://github.com/huggingface/evaluation-guidebook)
- [OLMES](https://huggingface.co/papers/2406.08446)
- [FineTasks](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fine-tasks)
- [Lessons from the Trenches](https://huggingface.co/papers/2405.14782)
