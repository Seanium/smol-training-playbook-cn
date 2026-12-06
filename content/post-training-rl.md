## 从 SFT 到偏好优化：教会模型什么是“更好”

尽管你可以不断投入更多数据来扩展监督微调（SFT），但到了一定阶段，你会发现收益逐渐递减，甚至出现诸如“模型无法修复自己写出的有缺陷代码”之类的失败模式。原因何在？因为 SFT 本质上是一种**模仿学习（imitation learning）**，模型只能学会复现训练数据中出现过的模式。如果数据中原本就不包含高质量的修复过程，或者目标行为很难单纯通过蒸馏诱发出来，模型就缺乏明确的训练信号来判断什么才叫“更好”。<d-footnote>即便你的数据集里均匀混合了各类推理轨迹（例如一部分样本一步到位给出正确答案，另一部分样本先犯错再自行纠正），这个问题依然存在。在这种情况下，模型可能只是学会把“先犯一个错”当成目标输出模式的一部分；而我们真正想要的，当然是一个从一开始就能直接产出正确解法的模型。</d-footnote>

这正是**偏好优化（preference optimization）**大显身手的地方。我们不再只是让模型机械复制示范样本，而是直接给它提供对比反馈，例如“回复 A 优于回复 B”。这类偏好信号能够为回复质量提供更直接的优化方向，让模型性能突破单纯 SFT 的天花板。

偏好优化的另一大优势在于，它所需的数据量通常远少于 SFT——因为此时的起点已经是一个经过前置阶段训练、具备知识储备且能较好遵循指令的成熟模型。

下面我们来看看这些偏好数据集是如何构建的。

### 构建偏好数据集

历史上，偏好数据集是由人工标注员对比成对的模型回复，并评判哪一条更好（有时还会打分分级）来构建的。如今各大 LLM 厂商仍在使用这种方式收集**人类偏好（human preference）**标签，但它成本极高且难以规模化。近年来，大语言模型本身已经能够以极具性价比的方式生成高质量回复，这使得用 LLM 自动**生成**偏好数据在许多应用场景中变得切实可行。在工程实践中，常见的方法主要有以下两种。

**强模型 vs. 弱模型（Strong vs. Weak）**

1. 选取一组固定的提示词 $x$（通常会针对主题覆盖度与难度进行策展）。
2. 分别由一个较弱的基线模型和一个高性能强模型各生成一条回复。
3. 将强模型的输出标记为优选回复（chosen）$y_c$，将弱模型的输出标记为拒选回复（rejected）$y_r$。

由此便构建出一个“强 vs. 弱”对比数据集 $(\{x, y_c, y_r\})$。这种方法构建简单，因为我们默认强模型的输出稳定地优于弱模型。

下面是一个来自 Intel 的经典案例：他们选取了一个包含 GPT-3.5 与 GPT-4 回复的 SFT 数据集，通过将 GPT-4 回复设为优选、GPT-3.5 回复设为拒选，直接将其转换成了偏好数据集（[在 Hugging Face 查看 `Intel/orca_dpo_pairs` ↗](https://huggingface.co/datasets/Intel/orca_dpo_pairs)）：

<figure class="book-figure">
<iframe src="https://huggingface.co/datasets/Intel/orca_dpo_pairs/embed/viewer/default/train" frameborder="0" width="100%" height="560px" loading="lazy"></iframe>
<figcaption>Intel orca_dpo_pairs 数据集浏览器：采用 GPT-4（优选）与 GPT-3.5（拒选）构造的“强 vs. 弱”偏好对。</figcaption>
</figure>

**同策略采样与评分（On-Policy with Grading）**

1. 使用**待训练的同一个模型**针对同一条提示词生成多个候选回复。这样产生的数据属于“同策略（on-policy）”数据，因为它反映的是该模型当前自然生成的输出分布。
2. 不再依赖更强的参考模型，而是引入一个**外部评分器（external grader）**——可以是验证器（verifier），也可以是奖励模型（reward model）——从单一或多个质量维度（如实用性、事实准确性）为候选回复打分。
3. 评分器随后在候选回复之间分配偏好标签，从而产出更细腻、更灵活的偏好数据集。

这种方法支持随着模型能力提升而持续自举（bootstrapping）迭代偏好数据，但其数据质量高度依赖评估器的可靠性与校准精度。

SnorkelAI 为这类数据集提供了一个非常好的范例。他们从广受欢迎的偏好数据集 [UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback) 中取出提示词，将其划分为三份，然后迭代式地应用上述流程不断提升模型性能（[在 Hugging Face 查看 `Snorkel-Mistral-PairRM-DPO-Dataset` ↗](https://huggingface.co/datasets/snorkelai/Snorkel-Mistral-PairRM-DPO-Dataset)）：

<figure class="book-figure">
<iframe src="https://huggingface.co/datasets/snorkelai/Snorkel-Mistral-PairRM-DPO-Dataset/embed/viewer/default/train_iteration_1" frameborder="0" width="100%" height="560px" loading="lazy"></iframe>
<figcaption>SnorkelAI 迭代式同策略 DPO 偏好数据集浏览器（第 1 轮迭代）。</figcaption>
</figure>

在开发 SmolLM3 时，开源社区尚不存在带有推理轨迹（reasoning traces）的偏好数据集，因此我们决定采用“强 vs. 弱”方案自行合成。我们选取了 Ai2 的 Tulu 3 偏好混合提示词，分别使用 Qwen3-0.6B 和 Qwen3-32B 在 `/think` 模式下生成回复。最终得到了一个[包含超过 25 万条 LLM 合成偏好的大规模数据集](https://huggingface.co/datasets/HuggingFaceTB/smoltalk2/viewer/Preference/tulu_3_8b_pref_mix_Qwen3_32B_Qwen3_0.6B_think)，可直接用于借助偏好优化算法，从多个维度同步提升我们的 SFT 检查点。

### 应该选用哪种算法？

**直接偏好优化（Direct Preference Optimization，DPO）**[[@dpo](https://arxiv.org/abs/2305.18290)] 是开源社区最早获得广泛采用的偏好优化算法。<d-footnote>2023 年年中 DPO 论文刚发表时，业界曾围绕它能否媲美 RL 方法展开激烈争论，当时也缺乏验证其在工业级场景有效性的公开配方。为了回应这一质疑，我们在几个月后发布了 <a href="https://huggingface.co/HuggingFaceH4/zephyr-7b-beta">Zephyr 7B</a>，全程基于合成数据训练，直观证明了 DPO 带来的显著性能收益。</d-footnote>

它的魅力在于实现简单、训练稳定，且即便在偏好数据量不大的情况下也能奏效。因此，在诉诸 RL 等更复杂的技术之前，DPO 已成为提升 SFT 模型性能的默认首选。

不过研究者很快发现 DPO 仍有诸多改进空间，如今已有多种值得探索的替代算法。以下几类是我们在实战中发现最有效的方案：

- **Kahneman–Tversky 优化（KTO）**[[@kto](https://huggingface.co/papers/2402.01306)]：KTO 不依赖成对的偏好样本，而是借鉴人类决策理论，直接对单条回复是否“令人满意（desirable）”进行建模。如果你手头没有成对偏好数据（例如只有终端用户点下的原始 👍 或 👎 反馈），KTO 会是极佳选择。
- **优势比偏好优化（Odds Ratio Preference Optimization，ORPO）**[[@orpo](https://huggingface.co/papers/2403.07691)]：ORPO 通过在交叉熵损失中加入优势比（odds ratio）惩罚项，将偏好优化直接融入 SFT 阶段。它无需额外的参考模型，也不需要拆分为独立两阶段，因此在计算与显存上更为高效。
- **锚定偏好优化（Anchored Preference Optimization，APO）**[[@apo](https://huggingface.co/papers/2408.06266)]：这是一种可控性更强的优化目标，它不仅优化优选与拒选输出的似然差值，还显式地对两类输出似然相对于参考模型的偏移幅度进行正则化。APO 包含两个变体（**APO-zero** 与 **APO-down**），具体选用哪一种取决于当前模型与偏好数据之间的强弱关系——即数据集中的优选输出是优于当前模型，还是弱于当前模型。

幸运的是，在 TRL 的 `DPOTrainer` 中只需修改一行配置，即可在多种算法之间无缝切换。因此，对于初始基线实验，我们设计了如下流程：

1. 使用 Ai2 的 [Tulu 3 Preference Personas IF 数据集](https://huggingface.co/datasets/allenai/tulu-3-pref-personas-instruction-following)中的提示词与回复，评测 `/no_think` 推理模式下 IFEval 指令遵循能力的提升。
2. 复用上述数据集的提示词，但改用 Qwen3-32B 和 Qwen3-0.6B 生成“强 vs. 弱”偏好对，从而获得 `/think` 推理模式的偏好数据。
3. 训练 1 个 epoch，同时观测 IFEval 上的**域内（in-domain）**收益，以及对其他与指令遵循密切相关的评测（如 AIME25）带来的**域外（out-of-domain）**影响。

如下图所示，两种推理模式的域内收益都非常显著：在 IFEval 上，APO-zero 相比 SFT 检查点直接提升了 15–20 个百分点！

{% embed embeds/e59_d3-po-loss-ablations.html 450 偏好优化损失函数消融对比：DPO、APO-zero 与 APO-down 等算法在域内（IFEval）及域外基准上的表现 %}

由于 APO-zero 在域外综合性能上也拔得头筹，我们在后续所有消融实验中都锁定使用 APO-zero。

<div class="callout announce" markdown="1">
**📍 偏好优化同样能够提升推理能力**

如我们的实验结果所示，偏好优化不仅能让模型更有帮助、更符合对齐要求，还能教会模型**更好地推理**。如果你希望快速提升推理模型的表现，不妨尝试构造“强 vs. 弱”偏好对并对不同损失函数做消融实验——你很可能会发现比标准 DPO 显著得多的收益！
</div>

### 偏好优化中最关键的超参数有哪些？

在偏好优化阶段，真正左右训练动态的超参数通常只有三个：

- **学习率（learning rate）**：通常比 SFT 阶段小 10–100 倍；
- **$\beta$ 参数**：通常用于控制偏好对之间的间隔（margin）尺度；
- **批大小（batch size）**。

下面我们从基于全量 `smoltalk2` 训练得到的 [SFT 检查点](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-checkpoints/tree/it-SFT)出发，看看这几个超参数在 SmolLM3 上的实测表现。

#### 使用较小学习率以获得最佳性能

我们首先对学习率进行了消融实验，考察从比 SFT 学习率（`2e-5`）小约 200 倍（`1e-7`）到小约 2 倍（`1e-5`）的宽范围表现。此前 Zephyr 7B 等项目已经告诉我们，偏好优化的最佳学习率通常约为 SFT 的 1/10；SmolLM3 的消融实验再次印证了这条经验法则。

如下图所示，大约缩小 10 倍的学习率能够在两种推理模式下同时提升 SFT 模型的性能；但一旦学习率超过这个 1/10 阈值继续增大，扩展思考（`/think`）模式的性能就会全面退化：

{% embed embeds/e60_d3-po-lr-ablation.html 450 偏好优化学习率消融实验：1e-7 至 1e-5 对 /think 与 /no_think 两种推理模式性能的影响 %}

`/no_think` 模式的趋势则更为平稳，最优学习率出现在 `5e-6`。不过这一优势主要由单一基准（LiveCodeBench v4）拉动，因此我们在最终的 SmolLM3 训练中选择了更稳健的 `1e-6`。

针对你自己的训练任务，我们建议在 SFT 学习率的 **1/5 到 1/20** 区间内进行学习率扫描——最优配置极大概率落在这个范围内！

#### 精细调节 $\beta$

我们对 $\beta$ 参数在宽区间内（`0.01` 至 `0.99`）进行了消融扫描，以探索与参考模型保持不同对齐程度的影响。需要回顾的是，较小的 $\beta$ 值鼓励模型更贴近参考模型，而较大的 $\beta$ 值则允许模型更紧密地拟合偏好数据。在关闭扩展思考（`/no_think`）模式下，模型性能在多个 $\beta$ 取值下都保持平稳。当 $\beta=0.1$ 时，两种推理模式同时取得最高分，且均显著优于 SFT 检查点；而采用更低的 $\beta$ 值会损害性能，最终得到的模型甚至不如 SFT 检查点。

这些结果表明，偏好优化通常应选用不低于 `0.1` 的 $\beta$ 值——让模型更充分地拟合偏好数据比死守参考模型收益更大。不过，我们依然建议将搜索范围控制在 `0.01–0.5` 之间：过高的 $\beta$ 值可能会抹除 SFT 检查点中原本具备、但未被当前评测集覆盖的隐性能力。

{% embed embeds/e61_d3-po-beta-ablation.html 450 偏好优化 β 参数消融实验：0.01 至 0.99 取值对双推理模式下游性能的影响 %}

#### 偏好数据规模扩展

我们还测试了数据集规模对结果的影响，涵盖从 2k 到 340k 条偏好对的跨度。在整个区间内，性能总体保持稳定。当数据量超过 100k 条偏好对时，扩展思考模式出现了轻微的性能下降，但跌幅远不如学习率失当时剧烈。SmolLM3 最终训练使用了 169k 条偏好对，但实验同时证明，较小规模的数据集同样能够带来超越 SFT 检查点的提升。这对未来项目极具启发意义：在早期迭代阶段，完全可以用小规模偏好数据快速试错，高效筛选出最有潜力的配方。

{% embed embeds/e62_d3-po-size-ablation.html 450 偏好数据集规模消融实验：2k 至 340k 偏好对下的性能变化趋势 %}

#### 汇总成果

将上述所有消融发现融会贯通后，我们得到了最终的 **SmolLM3-3B** 模型：在同参数量级中达到业界领先水平，并与 Qwen 系列的混合推理模型共同站上了帕累托前沿（Pareto front）。

{% embed embeds/e63_instruct-models-without-reasoning.html 450 不含显式推理模式的指令微调模型综合性能帕累托前沿对比 %}

仅仅几周的工作就能收获这样的成果，相当不错了！

### 实战行动准则

以下是我们在偏好优化中的核心经验总结，可供你的后续项目参考：

- **不要畏惧自建偏好数据**：如今推理成本正变得“廉价到近乎无需计量”，通过各类[推理服务提供商](https://huggingface.co/docs/inference-providers/en/index)生成 LLM 偏好数据已经非常简单且经济。
- **以 DPO 作为初始基线，再逐步迭代**：我们发现，根据偏好数据特性的不同，ORPO、KTO 或 APO 等算法往往能带来显著超越 DPO 的收益。
- **选用约为 SFT 学习率 1/10 的学习率**。
- **在 `0.01` 到 `0.5` 区间内扫描 $\beta$**。
- **分片迭代训练**：由于大多数偏好优化算法在超过 1 个 epoch 后就会过拟合，将偏好数据切分为多份并迭代训练通常能获得最佳表现。

偏好优化往往位于“实现简洁”与“性能强劲”的黄金平衡点，但它继承了一个根本局限：**它的上限取决于你所能收集到的离线偏好数据质量**。到了某个临界点，静态数据集的信号就会枯竭，你必须转向能够在模型与提示词及环境交互过程中实时生成新鲜反馈的方法。这正是偏好优化与更广阔的同策略（on-policy）及强化学习（RL）方法体系交汇之处。

## 迈向同策略学习，超越监督标签

如果你希望模型能够稳定解出数学题、生成可直接执行的代码，或者进行跨多步的规划，那么仅仅提供“A 比 B 好”的相对比较往往不够——你需要直接的**奖励信号（reward signal）**。

这正是强化学习（RL）开始发挥价值的契机。你不再只用静态偏好来监督模型，而是让它直接与环境交互（环境可以是数学验证器、代码执行沙箱，甚至是真实用户反馈），并直接从执行结果中学习。RL 在以下场景中尤为出色：

- **能够自动检验正确性**：例如通过单元测试、数学证明验证、API 调用校验，或者拥有高质量的验证器 / 奖励模型。
- **任务需要多步推理或长期规划**：局部的成对偏好难以捕捉跨越多步的长期成败。
- **希望优化超越偏好标签的具体目标**：例如最大化代码单元测试通过率，或优化某项明确的业务指标。

在大语言模型领域，RL 主要分为两大流派：

- **基于人类反馈的强化学习（RLHF）**：由 OpenAI 的 InstructGPT 论文[[@instructgpt](https://huggingface.co/papers/2203.02155)]推广开来，奠定了 GPT-3.5 以及众多现代 LLM 的基础。其流程是先由人工标注员比较模型输出（如“A 优于 B”），据此训练一个奖励模型来预测人类偏好，再使用 RL 微调策略模型以最大化该预测奖励。<d-footnote>由于奖励模型只是对人类偏好的近似，它有时会诱发“奖励黑客（reward hacking）”行为——策略模型可能输出类似 “the the the the” 这样的分布外异常序列，却意外骗取了虚假高分，随后又通过 RL 循环被固化进模型权重中。</d-footnote>
- **基于可验证奖励的强化学习（RLVR）**：因 DeepSeek-R1 而广受关注，其核心是引入验证器直接检查模型输出是否满足明确定义的正确性标准（例如代码能否编译并通过全部测试，或数学最终答案是否正确），随后用 RL 微调策略模型以产出更多经验证正确的回复。

RLHF 与 RLVR 定义了模型要优化**什么（what）**，但并没有规定具体**如何（how）**进行优化。在实际工程中，RL 训练的效率与稳定性在很大程度上取决于优化算法是**同策略（on-policy）**还是**离策略（off-policy）**。

以 **GRPO** 为代表的方法通常被归类为同策略优化算法，即生成回复的模型（行为策略）与正在被优化的模型（目标策略）是同一个模型。尽管大体如此，但实践中仍有一些重要细节：首先，为了提升生成阶段的吞吐效率，系统通常会一次性采样多批（several batches）回复，然后连续对模型执行 $k$ 次梯度更新——此时只有第一批数据是严格同策略的，随后的几批则处于轻微离策略状态。

为了修正生成模型与当前优化模型之间的策略滞后（policy lag），算法引入了**重要性采样（importance sampling）**与**裁剪（clipping）**机制，对 token 概率进行重加权并限制单步更新幅度。<d-footnote>本文不展开讨论纯粹的离策略 RL，但业界确实存在诸如 Q-learning 等完全离策略算法，其生成轨迹所用的策略可以与被优化策略截然不同。在将 GRPO 应用于 LLM 时，生成策略虽可能滞后于当前优化策略，但两者之间通常相差不到 16 个更新步。</d-footnote>

由于 LLM 的自回归生成速度较慢，[verl](https://github.com/volcengine/verl) 和 [PipelineRL](https://github.com/ServiceNow/PipelineRL) 等许多现代框架都引入了**异步生成（asynchronous generation）**与**“飞行中”权重更新（in-flight weight updates）**以最大化训练吞吐量。这类架构的实现更加复杂且需要精细调试，但能够将训练速度提升至同步方案的 **4–5 倍**。正如后文所示，对于输出长度呈长尾分布的推理模型，这种效率收益尤为突出。

在 SmolLM3 正式发布时，我们完全跳过了 RL 阶段——主要出于时间紧迫，且仅靠离线偏好优化就已经打造出了同量级最优模型。不过在发布之后，我们重新系统研究了这一课题；接下来我们就分享其中的关键实战教训。

### 将 RLVR 应用于混合推理模型

对混合推理模型施加 RLVR 会引入额外复杂度，因为不同推理模式下的生成长度差异极大。例如，下图展示了 SmolLM3 [最终 APO 检查点](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-checkpoints/tree/it-soup-APO)在 AIME25 基准上的输出 token 长度分布：

{% embed embeds/e64_d3-rl-token-histogram.html 450 SmolLM3 最终 APO 检查点在 AIME25 上 /no_think 与 /think 模式的输出 Token 长度分布直方图 %}

可以看到，`/no_think` 模式下解答长度的中位数约为 **2k tokens**，而 `/think` 模式的中位数则高达 **16k tokens**，且呈现明显的肥尾（fat-tailed）分布。理想情况下，我们希望用 RLVR 同步提升两种模式的整体准确率，同时不至于剧烈破坏它们各自原本的长度分布特性。

为了探索这一点，我们首先聚焦于优化 `/no_think` 模式，使用来自 [Big-Math](https://huggingface.co/datasets/SynthLabsAI/Big-Math-RL-Verified)（一个包含超过 25 万道带验证答案数学题的数据集）的提示词子集进行训练。

令人意外的是，朴素地应用 GRPO 立刻引发了一种特殊形式的奖励黑客：尽管从未在提示词中要求模型输出长思维链（CoT），模型依然自发“钻空子”，调动起自身的底层推理能力来换取更高奖励。如下图所示，随着平均奖励一路攀升，回复的生成长度也随之失控暴涨：

{% embed embeds/e65_d3-rl-full-length.html 450 对 SmolLM3 朴素应用 RLVR 虽然带来了高奖励与下游性能提升，但代价是生成长度剧烈膨胀 %}

换言之，使用 GRPO 进行 RLVR 硬生生把我们混合推理模型的 `/no_think` 模式，改造成了一个看起来与 `/think` 模式如出一辙的形态！

检查模型的实际生成样本后我们发现，它此时不仅输出了冗长的思维链，甚至开始频频出现与推理模型高度相关的认知行为（cognitive behaviors）[@cognitivebehaviours]，例如反复自我核验的 “Wait, …”。下面就是一条真实生成片段：

```text
However, since the jogger and the train are moving in the same direction, the relative speed between them is the difference of their speeds:
\( v_{\text{rel}} = v_t - v_j = 12.7778 - 2.7778 = 10 \) m/s

**Wait,** let me double-check the calculation:

**Wait,** 46 km/hr to m/s:
46 * 1000 m / 3600 s = (46 * 10)/36 = 460/36 ≈ 12.7778 m/s (correct)
10 km/hr is:
10 * 1000 / 3600 = 10000 / 3600 ≈ 2.7778 m/s (correct)
Difference: 12.7778 - 2.7778 = 10 m/s (exact, since 46-10=36 km/hr → 36*(1000/3600)=10 m/s exactly)

The jogger is 340 meters ahead of the train's engine. When the train passes the jogger, the distance the train needs to cover relative to the jogger is 340 meters plus the length of the train? Wait, actually, let me think about the problem again.

**Wait,** actually, when the problem says the train takes 46 seconds to pass the jogger, that usually means the time from the front of the train to the end passing the jogger. The length of the train would then be equal to the relative speed multiplied by the time.

But first, the initial position: the jogger is 340 meters ahead of the engine. So the engine is 340 meters ahead of the jogger. Wait no, the wording says "340 m ahead of the engine", so the jogger is ahead by 340 meters. So when the jogger is running alongside, the engine of the train is 340 m away behind the jogger? Wait, maybe I need to clarify.

**Wait** the problem says: "A jogger running at 10 km/hr alongside a railway track is 340 m ahead of the engine of a train running at 46 km/hr in the same direction. The train takes 46 seconds to pass the jogger. How long is the train in meters?"

Hmm, so the jogger is 340 m ahead of the engine along the track. Since they're moving in the same direction, the train is behind the jogger by 340 meters. To pass the jogger, the train has to cover that 340 meters plus the length of the train itself?
```

#### 使用超长惩罚缓解奖励黑客

这一现象可以通过引入**超长回复惩罚（overlong completion penalty）**来有效缓解——对超过特定长度阈值的生成施加惩罚。该惩罚项由两个超参数控制：最大允许长度 $L_{\text{max}}$ 以及软惩罚缓冲区间 $L_{\text{cache}}$。这是 DAPO 论文[[@dapo](https://huggingface.co/papers/2503.14476)]提出的改进之一，其对应的长度奖励函数定义如下：

$$
R_{\text{length}}(y) = \begin{cases}
0, & |y| \le L_{\text{max}} - L_{\text{cache}} \\
\dfrac{L_{\text{max}} - L_{\text{cache}} - |y|}{L_{\text{cache}}}, & L_{\text{max}} - L_{\text{cache}} < |y| \le L_{\text{max}} \\
-1, & L_{\text{max}} < |y|
\end{cases}
$$

借助该惩罚函数，我们可以直接调控模型的输出长度分布，并量化评估“增加回复长度”与“提升任务性能”之间的权衡。下图展示了我们将超长惩罚阈值从 1.5k 到 4k 以 512 tokens 为步长逐步扫描的训练曲线：

{% embed embeds/e66_d3-rl-reward-curves.html 450 引入超长惩罚可有效约束每次 Rollout 的生成长度，同时平均奖励也会相应下降 %}

当我们进一步考察 AIME25 上的下游指标变化时，回复长度与推理性能之间的权衡关系变得更加一目了然：

{% embed embeds/e67_d3-rl-aime25.html 450 不同超长惩罚配置下 SmolLM3 经 RLVR 训练后在 AIME25 上的下游性能曲线 %}

此时，超长惩罚对下游表现的影响清晰可见：将惩罚阈值设在 **2–4k** 区间内，既能带来显著的性能跃升，又能将 token 长度分布牢牢控制在合理范围内。如果我们取出第 400 步的检查点，就可以直观对比初始策略与不同惩罚阈值下最终模型的输出 token 分布：

{% embed embeds/e68_d3-rl-token-comparison.html 450 第 400 步检查点在不同超长惩罚阈值下的输出 Token 长度分布对比（与初始策略对照） %}

#### 汇总效果

我们发现，将长度惩罚设置在 **2.5–3k** 区间能够在推理准确率与回复长度之间取得最佳平衡。如下图所示，在此配置下，GRPO 在 AIME 2025 上的成绩几乎达到了 APO 等离线偏好优化方法的**两倍**：

{% embed embeds/e69_d3-rl-aime25-comparisons.html 450 AIME 2025 上离线偏好优化（APO）与在线强化学习（GRPO）性能对比 %}

既然我们已经掌握了如何在 `/no_think` 推理模式下稳定提分，RL 训练流水线的下一步自然是对两种推理模式进行**联合训练（joint training）**。然而实践证明这是一块极难啃的硬骨头：由于两种模式需要截然不同的长度惩罚配置，二者在联合优化中的相互干扰至今仍会导致训练不稳定。这恰恰折射出对混合推理模型开展 RL 的核心难点，也解释了为何 Qwen 等模型开发团队近期开始转向将 [Instruct 版本（Qwen3-4B-Instruct-2507）](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)与 [Thinking 推理版本（Qwen3-4B-Thinking-2507）](https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507)分开独立发布的新趋势。

我们的实验表明，RLVR 确实能够高效塑造推理行为，但前提是必须辅以精细的奖励塑形（reward shaping）与稳定化机制。考虑到这套工程复杂度，一个很自然的问题随之浮现：强化学习是唯一可行的道路吗？事实上，近期学术界提出了数种更轻量级的同策略优化策略，但开源社区对它们的探索却出人意料地少。本章最后，让我们一探这些替代方案的究竟。

### RL 是唯一选择吗？

除了完整的 RL，另一类同策略学习范式将偏好优化与知识蒸馏拓展为迭代闭环，随着模型自身演化持续刷新训练信号。其中最具代表性的两种方法是：

- **在线 DPO（Online DPO）**：不再在固定不变的偏好数据集上只训一轮，而是让模型持续采样新回复、实时收集新鲜偏好标签（由奖励模型或 LLM 评分器打分）并更新自身参数。这使得优化始终保持同策略，有效缓解了训练数据分布与模型当前行为之间的漂移[@onlinedpo]。
- **同策略蒸馏（On-policy distillation）**：训练信号不再来自偏好标签，而是来自更强的教师模型。每一步训练中，学生模型先基于自身当前策略采样回复，随后通过计算学生与教师在这批采样上的 logits KL 散度来提供梯度信号。这使得学生无需显式偏好标签或验证器，也能持续吸收教师模型的能力[@gkd]。

这类方法模糊了静态偏好优化与完整 RL 之间的界限：你既能获得紧贴模型当前输出分布的同策略收益，又不必承担设计与稳定整套强化学习闭环的沉重复杂度。

### 应该如何选择后训练方法？

尽管探讨哪种同策略方法“最强”的论文汗牛充栋，但在工程实践中，技术选型主要取决于下表所列的几个关键因素：

| 算法 | 适用场景 | 权衡取舍 | 适配模型规模 |
| --- | --- | --- | --- |
| **在线 DPO（Online DPO）** | 能够以较低成本获取偏好标签；最适合在分布演化过程中持续对齐模型行为。 | 易于迭代扩展，比 RL 更稳定，但受限于标签质量与覆盖面；目前仅有少数训练框架原生支持。 | 适用于任意参数规模，尤其适合偏好信号能带来超越模仿学习提升的场景。 |
| **同策略蒸馏（On-policy distillation）** | 手头拥有更强的教师模型，希望高效迁移其能力。 | 实现简单、运行成本低，但会继承教师模型的偏置，且能力上限受制于教师模型；目前仅 TRL 与 NemoRL 原生支持。 | 对中小规模模型（`<30B`）最为有效。 |
| **强化学习（Reinforcement learning）** | 具备可验证奖励，或任务需要多步推理 / 规划；也可配合奖励模型使用，但需面对奖励黑客（模型钻奖励模型漏洞）等挑战。 | 灵活性与上限极高，但算力昂贵且难以稳定，需要精细的奖励塑形；主流后训练框架普遍支持。 | 最适合中大规模模型（`20B+`），更充裕的模型容量使其更善于利用结构化奖励信号。 |

在开源生态中，GRPO 与 REINFORCE 等强化学习方法目前使用最为广泛；不过，Qwen3 技术报告[[@qwen3](https://arxiv.org/abs/2505.09388)]着重强调了他们如何利用**同策略蒸馏**来训练 32B 参数以下的轻量级模型：

<figure class="book-figure">
<svg viewBox="0 0 860 280" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Qwen3 旗舰模型四阶段训练与轻量级模型强到弱蒸馏流程图">
  <defs>
    <marker id="qwen-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/>
    </marker>
  </defs>
  <!-- Flagship Models Container -->
  <rect x="12" y="14" width="836" height="114" rx="10" fill="none" stroke="#94a3b8" stroke-dasharray="5,4" stroke-width="1.4"/>
  <text x="26" y="34" font-size="13" font-weight="700" fill="#475569">旗舰模型（Flagship Models）</text>
  <!-- Flagship Nodes -->
  <rect x="26" y="50" width="104" height="58" rx="7" fill="#f1f5f9" stroke="#94a3b8" stroke-width="1.2"/>
  <text x="78" y="84" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b">基座模型</text>

  <rect x="156" y="50" width="120" height="58" rx="7" fill="#ffd0c5" stroke="#e07a5f" stroke-width="1.2"/>
  <text x="216" y="74" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1e293b">阶段 1：</text>
  <text x="216" y="92" text-anchor="middle" font-size="11" fill="#1e293b">长 CoT 冷启动</text>

  <rect x="302" y="50" width="104" height="58" rx="7" fill="#ffd0c5" stroke="#e07a5f" stroke-width="1.2"/>
  <text x="354" y="74" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1e293b">阶段 2：</text>
  <text x="354" y="92" text-anchor="middle" font-size="11" fill="#1e293b">推理 RL</text>

  <rect x="432" y="50" width="114" height="58" rx="7" fill="#ffd0c5" stroke="#e07a5f" stroke-width="1.2"/>
  <text x="489" y="74" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1e293b">阶段 3：</text>
  <text x="489" y="92" text-anchor="middle" font-size="11" fill="#1e293b">思考模式融合</text>

  <rect x="572" y="50" width="104" height="58" rx="7" fill="#ffd0c5" stroke="#e07a5f" stroke-width="1.2"/>
  <text x="624" y="74" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1e293b">阶段 4：</text>
  <text x="624" y="92" text-anchor="middle" font-size="11" fill="#1e293b">通用 RL</text>

  <rect x="702" y="50" width="132" height="58" rx="7" fill="#f8d7da" stroke="#c85a68" stroke-width="1.3"/>
  <text x="768" y="74" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1e293b">Qwen3-235B-A22B</text>
  <text x="768" y="92" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1e293b">Qwen3-32B</text>

  <!-- Flagship Arrows -->
  <line x1="130" y1="79" x2="154" y2="79" stroke="#64748b" stroke-width="1.6" marker-end="url(#qwen-arrow)"/>
  <line x1="276" y1="79" x2="300" y2="79" stroke="#64748b" stroke-width="1.6" marker-end="url(#qwen-arrow)"/>
  <line x1="406" y1="79" x2="430" y2="79" stroke="#64748b" stroke-width="1.6" marker-end="url(#qwen-arrow)"/>
  <line x1="546" y1="79" x2="570" y2="79" stroke="#64748b" stroke-width="1.6" marker-end="url(#qwen-arrow)"/>
  <line x1="676" y1="79" x2="700" y2="79" stroke="#64748b" stroke-width="1.6" marker-end="url(#qwen-arrow)"/>

  <!-- Lightweight Models Container -->
  <rect x="12" y="152" width="836" height="114" rx="10" fill="none" stroke="#94a3b8" stroke-dasharray="5,4" stroke-width="1.4"/>
  <text x="26" y="172" font-size="13" font-weight="700" fill="#475569">轻量级模型（Lightweight Models）</text>

  <rect x="26" y="188" width="150" height="58" rx="7" fill="#f1f5f9" stroke="#94a3b8" stroke-width="1.2"/>
  <text x="101" y="222" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b">轻量基座模型</text>

  <rect x="330" y="188" width="210" height="58" rx="7" fill="#fef3c7" stroke="#d97706" stroke-width="1.3"/>
  <text x="435" y="212" text-anchor="middle" font-size="12" font-weight="700" fill="#1e293b">强到弱同策略蒸馏</text>
  <text x="435" y="230" text-anchor="middle" font-size="11" fill="#475569">Strong-to-Weak Distillation</text>

  <rect x="650" y="188" width="184" height="58" rx="7" fill="#f8d7da" stroke="#c85a68" stroke-width="1.3"/>
  <text x="742" y="212" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1e293b">Qwen3-30B-A3B</text>
  <text x="742" y="230" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1e293b">14B / 8B / 4B / 1.7B / 0.6B</text>

  <!-- Lightweight Arrows -->
  <line x1="176" y1="217" x2="328" y2="217" stroke="#64748b" stroke-width="1.6" marker-end="url(#qwen-arrow)"/>
  <line x1="540" y1="217" x2="648" y2="217" stroke="#64748b" stroke-width="1.6" marker-end="url(#qwen-arrow)"/>
  <!-- Teacher Arrow from FlagshipOut to Distillation -->
  <path d="M 768 108 L 768 139 L 435 139 L 435 186" fill="none" stroke="#d97706" stroke-width="1.8" stroke-dasharray="6,3" marker-end="url(#qwen-arrow)"/>
  <text x="605" y="134" text-anchor="middle" font-size="11" font-weight="600" fill="#b45309">教师模型信号（Teacher Logits）</text>
</svg>
<figcaption>Qwen3 后训练架构示意图：旗舰模型经历四阶段 SFT/RL 流水线，轻量级模型则直接接受旗舰模型的强到弱同策略蒸馏。</figcaption>
</figure>

同策略蒸馏在小模型上有一个极为迷人的特性：**它通常只需消耗 RL 算力的一小部分，就能取得超越 RL 方法的性能**。原因在于，我们不再需要为每条提示词采样多条 rollout，而是只需采样一条，再由教师模型通过单次前向 / 反向传播即可完成密集评分。正如 Qwen3 技术报告所展示的，其相对 GRPO 的优势极为显著：

| 方法 | AIME24 | AIME25 | MATH500 | LiveCodeBench v5 | MMLU-Redux | GPQ Diamond | GPU 小时数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 离策略蒸馏（Off-policy distillation） | 55.0 | 42.8 | 92.4 | 42.0 | 86.4 | 55.6 | - |
| + 强化学习（RL） | 67.6 | 55.5 | 94.8 | 52.9 | 86.9 | 61.3 | 17,920 |
| + 同策略蒸馏（On-policy distillation） | **74.4** | **65.5** | **97.0** | **60.3** | **88.3** | **63.3** | 1,800 |

更近期的研究中，[Thinking Machines](https://thinkingmachines.ai/blog/on-policy-distillation/) 证明同策略蒸馏同样能有效缓解**灾难性遗忘（catastrophic forgetting）**——即一个已经完成对话对齐的模型在针对新领域继续微调后，原有通用能力出现退化的现象。如下表所示，尽管 Qwen3-8B 在内部数据上微调后其对话遵循性能（IFEval）断崖式下跌，但只需极低成本的同策略蒸馏就能将其完全恢复：

![Thinking Machines 实验结果：Qwen3-8B 在内部数据微调后 IFEval 对话性能大幅退化，但通过低成本同策略蒸馏即可有效恢复](/assets/images/Screenshot_2025-10-30_at_13_02_36_29c1384e-bcac-80d6-a72d-ff34bc221b60.png)

我们对同策略蒸馏的前景倍感振奋，因为当前开源生态拥有极其丰富的高能力开源权重模型，都可以蒸馏进更小、面向特定任务的高效模型中。不过，所有传统同策略蒸馏方法都有一个硬伤：**教师模型与学生模型必须共享完全相同的分词器（tokenizer）**。为了突破这一束缚，我们提出了一种名为**通用同策略 Logit 蒸馏（General On-Policy Logit Distillation，GOLD）**的新方法，支持将任意教师模型蒸馏到任意学生模型。如果你对这些前沿方向感兴趣，推荐阅读我们的[技术解析文章](https://huggingface.co/spaces/HuggingFaceH4/on-policy-distillation)。

无独有偶，FAIR 的研究者对比了 DPO 从完全离策略到同策略的不同变体，证明只需远少于 GRPO 的算力，同样可以匹敌 GRPO 的性能[[@online-offline](https://huggingface.co/papers/2506.21495)]：

{% embed embeds/e70_rl-training-sync.html 450 离线、半在线、在线偏好优化与 GRPO 训练同步机制及策略更新频率对比 %}

正如其论文所示，在线 DPO 在数学任务上表现出色，甚至连半在线（semi-on-policy）变体在策略滞后多步的情况下依然取得了可媲美在线方法与 GRPO 的成绩：

| 训练方法 | Math500 | NuminaMath | AMC23 |
| --- | --- | --- | --- |
| 基座种子模型（Llama-3.1-8B-Instruct） | 47.4 | 33.9 | 23.7 |
| 离线 DPO（$s = \infty$） | 53.7 | 36.4 | 28.8 |
| 半在线 DPO（$s = 100$） | **58.9** | 39.3 | **35.1** |
| 半在线 DPO（$s = 10$） | 57.2 | 39.4 | 31.4 |
| 在线 DPO（$s = 1$） | 58.7 | **39.6** | 32.9 |
| GRPO | 58.1 | 38.8 | 33.6 |

总而言之，无论是在如何高效扩展 RL 规模[@scalerl]，还是在探索更高计算效率的替代优化范式上，这个领域仍有广阔的探索空间。这无疑是一个令人激动万分的时代！

## 后训练篇小结

如果你一路读到了这里，恭喜你：你已经掌握了成功开展后训练所需的全部核心要素，完全可以着手运行消融实验、检验不同优化算法，去冲击业界最前沿（SOTA）的性能表现。

不过你大概也已经意识到，懂得如何训练好模型只是成功的一半。要真正把这些模型从蓝图变为现实，你还需要坚实的底层基础设施作为支撑。接下来，让我们通过揭秘大模型训练背后的无名英雄——集群基础设施，为这部实战手记画上圆满的句号。
