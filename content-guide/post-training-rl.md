<div class="callout announce" markdown="1">
**本节精学导航（AI Infra & 后训练算法视角）**

本章完整覆盖从**离线偏好优化（DPO / APO / ORPO / KTO）**到**在线强化学习（GRPO / RLVR）**与**同策略轻量替代范式（Online DPO / On-Policy Distillation / GOLD）**的全栈理论与工程实践。精学版在保留原著全部 12 张交互实验图表与 1 张核心对照图的基础上，重点展开：
1. **DPO 与 APO-zero / APO-down 的梯度逐项推导**，从数学上解释“似然同时坍缩（Likelihood Displacement）”现象及锚定正则化的破局机制；
2. **GRPO 组内相对优势归一化、重要性采样裁剪与无偏 KL 惩罚公式**，并剖析同步/异步 Rollout 在长尾推理（16k tokens）下的 GPU 吞吐与气泡瓶颈；
3. **混合推理模型的 RLVR 长度失控机理**与 DAPO 软超长惩罚的梯度平滑作用；
4. **前向 KL vs. 反向 KL 视角下的同策略蒸馏**为何仅用 1/10 GPU 小时即在 32B 以下模型全面超越 GRPO。
</div>

## 从 SFT 到偏好优化：突破模仿学习的天花板

### 为什么 SFT 存在结构性上限？

监督微调（SFT）最小化标准 token 级交叉熵损失：

$$\mathcal{L}_{\text{SFT}}(\theta) = -\mathbb{E}_{(x, y) \sim \mathcal{D}} \left[ \sum_{t=1}^{|y|} \log \pi_\theta(y_t \mid x, y_{<t}) \right]$$

从概率分布匹配的角度看，SFT 等价于最小化数据分布 $p_{\text{data}}$ 到模型分布 $\pi_\theta$ 的**前向 KL 散度（Forward KL）** $D_{\text{KL}}(p_{\text{data}} \| \pi_\theta)$。这带来了两个根本性的系统局限：

1. **缺乏负样本排斥信号（No Negative Gradient）**：SFT 只会不断提高训练集中出现过的 token 序列概率，从未明确告诉模型哪些“似是而非的错误轨迹”必须被压低概率。
2. **暴露偏差与错误模式固化**：即便在 SFT 数据中均匀混合“一步到位正确解”和“先写错再自我修复”的轨迹，前向 KL 的覆盖性（mode-covering）也会迫使模型为“先犯错”分配显著概率质量——模型学到的是“先犯错再改错也是合规模板”，而非“一开始就避免犯错”。

因此，当 SFT 达到边际收益递减拐点时，必须引入**对比式反馈（comparative feedback）**——即偏好优化（Preference Optimization），显式给出“回复 $y_c$ 优于 $y_r$”的方向性梯度。由于基座 SFT 模型已具备良好的指令遵循与知识表征，偏好优化通常只需远少于 SFT 的数据量即可撬动显著收益。

### 偏好数据集的两种主流构建范式

人工成对标注成本高昂且难以扩展，现代后训练工程主要采用基于 LLM 的两类自动化数据构建管线：

| 构建范式 | 核心机制 | 优点 | 风险与瓶颈 | 典型工程案例 |
| --- | --- | --- | --- | --- |
| **强模型 vs. 弱模型（Strong vs. Weak）** | 同一组提示词 $x$，强模型生成 $y_c$，弱/基线模型生成 $y_r$ | 管线极简、无需训练奖励模型、质量差距稳定 | 属于离策略（Off-Policy）数据，可能存在分布偏移 | Intel `orca_dpo_pairs`（GPT-4 vs. GPT-3.5）；SmolLM3 思考模式偏好集（Qwen3-32B vs. Qwen3-0.6B，25 万+ 样本） |
| **同策略采样与评分（On-Policy with Grading）** | 当前待训模型自身采样多条候选回复，由外部验证器或奖励模型打分排序 | 紧贴当前策略分布（On-Policy），支持多轮迭代自举（Bootstrapping） | 高度依赖外部评分器的精度与校准，易受评分偏差影响 | SnorkelAI 迭代 DPO 数据集（基于 UltraFeedback 切分三轮迭代 + PairRM 打分） |

在开发 SmolLM3 时，开源界尚无带推理轨迹的偏好数据，Hugging Face 团队利用 Ai2 Tulu 3 偏好混合提示词，采用 Qwen3-32B（优选）与 Qwen3-0.6B（拒选）在 `/think` 模式下构建了超过 25 万条推理偏好对（[`smoltalk2` Preference 子集 ↗](https://huggingface.co/datasets/HuggingFaceTB/smoltalk2/viewer/Preference/tulu_3_8b_pref_mix_Qwen3_32B_Qwen3_0.6B_think)）。下面可直接浏览两类经典开源偏好数据集的真实样本结构：

<figure class="book-figure">
<iframe src="https://huggingface.co/datasets/Intel/orca_dpo_pairs/embed/viewer/default/train" frameborder="0" width="100%" height="560px" loading="lazy"></iframe>
<figcaption>强 vs. 弱范式代表：Intel orca_dpo_pairs 数据集浏览器（GPT-4 优选 vs. GPT-3.5 拒选）。</figcaption>
</figure>

<figure class="book-figure">
<iframe src="https://huggingface.co/datasets/snorkelai/Snorkel-Mistral-PairRM-DPO-Dataset/embed/viewer/default/train_iteration_1" frameborder="0" width="100%" height="560px" loading="lazy"></iframe>
<figcaption>同策略评分范式代表：SnorkelAI 迭代式 PairRM-DPO 偏好数据集浏览器（第 1 轮迭代）。</figcaption>
</figure>

## 偏好优化算法深度推导：DPO、APO、ORPO 与 KTO

### 从 RLHF 到 DPO：隐式奖励与似然坍缩隐患

标准 KL 正则化 RLHF 的优化目标为：

$$\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot|x)} \big[ r(x, y) \big] - \beta \, D_{\text{KL}}\big(\pi_\theta(\cdot|x) \,\|\, \pi_{\text{ref}}(\cdot|x)\big)$$

利用变分法求解该凸优化问题，可得到唯一闭式最优策略：

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\left(\frac{1}{\beta} r(x, y)\right)$$

反解隐式奖励（implicit reward）：

$$r_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

将其代入 Bradley-Terry 偏好概率模型 $P(y_c \succ y_r \mid x) = \sigma\big(r(x, y_c) - r(x, y_r)\big)$，配分函数 $\beta \log Z(x)$ 恰好相消，即得 **DPO 损失函数**（[[@dpo](https://arxiv.org/abs/2305.18290)]，由 Hugging Face 通过 [Zephyr 7B](https://huggingface.co/HuggingFaceH4/zephyr-7b-beta) 在工业界全合成数据上率先验证）：

$$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_c, y_r)} \left[ \log \sigma\big( u_\theta(x, y_c) - u_\theta(x, y_r) \big) \right]$$

其中定义每个样本相对于参考模型的对数概率偏移（隐式奖励差项）为：

$$u_\theta(x, y) \triangleq \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$$

对 $\theta$ 求梯度，立即可得 DPO 的核心更新动力学：

$$\nabla_\theta \mathcal{L}_{\text{DPO}}(\theta) = -\beta \, \mathbb{E} \Big[ \underbrace{\sigma\big(u_\theta(x, y_r) - u_\theta(x, y_c)\big)}_{\text{错误排序时的自适应放大权重}} \Big( \nabla_\theta \log \pi_\theta(y_c \mid x) - \nabla_\theta \log \pi_\theta(y_r \mid x) \Big) \Big]$$

<div class="callout algorithm" markdown="1">
**关键病灶：为什么标准 DPO 会出现“似然同时坍缩（Likelihood Displacement）”？**

观察 $\mathcal{L}_{\text{DPO}}$ 可以发现，它只约束**差值** $\Delta_\theta = u_\theta(x, y_c) - u_\theta(x, y_r)$ 增大，却**没有约束 $u_\theta(x, y_c)$ 本身必须为正**！
在词表高达 128k 的 Transformer 中，当 $y_c$ 与 $y_r$ 共享大量前缀或相似语义特征（尤其在长推理链中）时，梯度项 $-\nabla_\theta \log \pi_\theta(y_r \mid x)$ 对共享表征的压制往往强于 $+\nabla_\theta \log \pi_\theta(y_c \mid x)$ 的拉升，最终导致 $\log \pi_\theta(y_c \mid x)$ 与 $\log \pi_\theta(y_r \mid x)$ **双双下降**——只要 $y_r$ 降得比 $y_c$ 更快，DPO 损失依然看似完美收敛，但模型实际生成质量却在退化，把概率质量泄露到了分布外（OOD）序列上。
</div>

### APO-zero 与 APO-down：显式锚定正则化的梯度解析

**锚定偏好优化（Anchored Preference Optimization，APO）**[[@apo](https://huggingface.co/papers/2408.06266)]通过将似然绝对变化显式“锚定”到参考策略 $\pi_{\text{ref}}$ 上，彻底解决了 DPO 只能控制相对差值的问题。APO 提供两个精准针对不同数据分布关系的变体：

1. **APO-zero（适用场景：数据集中的优选输出 $y_c$ 明显强于当前模型 $\pi_\theta$，例如 SmolLM3-3B 使用 Qwen3-32B 生成的 $y_c$）**

$$\mathcal{L}_{\text{APO-zero}}(\theta) = -\sigma\big(u_\theta(x, y_c)\big) + \sigma\big(u_\theta(x, y_r)\big)$$

求梯度可得完全解耦的两项：

$$\nabla_\theta \mathcal{L}_{\text{APO-zero}}(\theta) = -\beta \Big[ \underbrace{\sigma'(u_c) \nabla_\theta \log \pi_\theta(y_c \mid x)}_{\text{独立拉升 } y_c \text{，锚定 } u_c > 0} - \underbrace{\sigma'(u_r) \nabla_\theta \log \pi_\theta(y_r \mid x)}_{\text{独立压低 } y_r \text{，锚定 } u_r < 0} \Big]$$

其中 $\sigma'(z) = \sigma(z)(1-\sigma(z)) > 0$。与 DPO 不同，APO-zero 不再只看差值 $u_c - u_r$，而是**强制推高 $y_c$ 相对参考模型的概率、同时压低 $y_r$ 相对参考模型的概率**；且当 $u_c$ 已经足够大或 $u_r$ 足够小时，$\sigma'(\cdot) \to 0$ 自动提供软饱和保护，防止过度偏移参考策略。

2. **APO-down（适用场景：当前模型 $\pi_\theta$ 已经强于静态数据集中的 $y_c$）**

$$\mathcal{L}_{\text{APO-down}}(\theta) = \sigma\big(u_\theta(x, y_c)\big) - \sigma\big(u_\theta(x, y_c) - u_\theta(x, y_r)\big)$$

其梯度结构为：

$$\nabla_\theta \mathcal{L}_{\text{APO-down}}(\theta) = \beta \Big[ \big(\sigma'(u_c) - \sigma'(\Delta)\big) \nabla_\theta \log \pi_\theta(y_c \mid x) + \sigma'(\Delta) \nabla_\theta \log \pi_\theta(y_r \mid x) \Big]$$

APO-down 刻意允许 $y_c$ 与 $y_r$ 的似然同时下降（避免强模型被劣质静态 $y_c$ 拉低水准），但通过第二项确保 $y_r$ 下降得比 $y_c$ 剧烈得多。

### 其他主流变体（ORPO 与 KTO）及全算法横向对比

除了 DPO 与 APO，工程实践中还有两类重要工具：
- **ORPO**[[@orpo](https://huggingface.co/papers/2403.07691)]：将 SFT 交叉熵损失与优势比（Odds Ratio）损失合一：
  $$\mathcal{L}_{\text{ORPO}} = \mathcal{L}_{\text{SFT}}(y_c) - \lambda \log \sigma\left(\log \frac{\text{odds}_\theta(y_c \mid x)}{\text{odds}_\theta(y_r \mid x)}\right), \quad \text{odds}_\theta(y \mid x) = \frac{P_\theta(y \mid x)}{1 - P_\theta(y \mid x)}$$
  **系统显存优势**：完全消除参考模型 $\pi_{\text{ref}}$，省去一份完整的 BF16 权重与参考前向计算，单卡/集群显存压力显著下降。
- **KTO**[[@kto](https://huggingface.co/papers/2402.01306)]：基于前景理论（Kahneman-Tversky）对单条回复的“合意性（👍/👎）”建模，无需成对样本即可训练。

| 算法 | 数据需求 | 是否需参考模型 $\pi_{\text{ref}}$ | 似然移动控制机制 | 最优适用场景 |
| --- | --- | --- | --- | --- |
| **DPO** | 成对 $(x, y_c, y_r)$ | 是 | 仅拉大 $u_c - u_r$ 差值，易发生似然坍缩 | 快速基线验证 |
| **APO-zero** | 成对 $(x, y_c, y_r)$ | 是 | 强制 $u_c \uparrow$ 且 $u_r \downarrow$（双向锚定） | **强模型蒸馏型偏好数据**（如 SmolLM3 的 Qwen3-32B vs 0.6B） |
| **APO-down** | 成对 $(x, y_c, y_r)$ | 是 | 允许 $u_c, u_r$ 同降但 $u_r$ 降幅更大 | 当前模型强于静态数据集 $y_c$ 时 |
| **ORPO** | 成对 $(x, y_c, y_r)$ | **否** | SFT 锚定 $y_c$ + Odds Ratio 拉开差距 | 显存受限、希望合并 SFT 与偏好优化为单阶段 |
| **KTO** | 非成对二元反馈 $(x, y, \pm 1)$ | 是 | 基于期望 KL 参考点的非对称效用函数 | 线上真实用户点赞/点踩日志 |

### SmolLM3 损失函数消融实测

在 TRL 的 `DPOTrainer` 中切换上述损失函数仅需修改一行参数。团队使用 Ai2 [Tulu 3 Preference Personas IF](https://huggingface.co/datasets/allenai/tulu-3-pref-personas-instruction-following) 评测 `/no_think` 模式，并用相同提示词配合 Qwen3-32B / Qwen3-0.6B 生成 `/think` 偏好对，训练 1 个 epoch 后同时评估域内（IFEval）与域外（AIME25 等）表现：

{% embed embeds/e59_d3-po-loss-ablations.html 450 偏好优化损失函数消融对比：DPO、APO-zero 与 APO-down 等算法在域内（IFEval）与域外基准上的表现 %}

实验结果极具说服力：**APO-zero 在 IFEval 上相比 SFT 检查点暴涨 15–20 个百分点，且在域外综合推理基准上也全面胜出**——这精准印证了前文理论：由于偏好数据来自远强于 SmolLM3-3B 的 Qwen3-32B，APO-zero 对 $y_c$ 的显式正向锚定避免了 DPO 的似然坍缩，连带强化了长推理能力。

<div class="callout takeaway" markdown="1">
**工程 Takeaways：偏好优化也是极高性价比的推理增强器**

不要把偏好优化局限于“礼貌度 / 格式对齐”。基于强模型合成的带推理轨迹“强 vs. 弱”偏好对，配合 APO-zero 损失，能够在不启动昂贵 RL 基础设施的前提下，同步大幅拉升指令遵循与数学推理能力。
</div>

{% details 深度自测：为什么 APO-zero 适合强模型合成数据，而 APO-down 适合弱标注数据？ %}
**推导与直觉解析：**
- 当 $y_c$ 由 Qwen3-32B 生成而当前待训策略是 SmolLM3-3B 时，$\pi_{\text{data}}(y_c)$ 的质量远高于 $\pi_{\text{ref}}$。我们希望模型不仅拒绝 Qwen3-0.6B 的 $y_r$，更要**绝对地提高**生成 $y_c$ 的概率质量（即强制 $\log \frac{\pi_\theta(y_c)}{\pi_{\text{ref}}(y_c)} > 0$）。APO-zero 的 $-\sigma(u_c)$ 项提供纯粹的正向似然推力。
- 反之，若 $\pi_{\text{ref}}$ 本身能力已超过静态数据集中的 $y_c$（例如用旧版人类标注数据去对齐新一代强模型），强行拉高 $y_c$ 的绝对概率会导致模型向次优分布退化。此时 APO-down 允许 $u_c$ 轻微下降，只借由 $y_r$ 的剧烈压制来塑形边界。
{% enddetails %}

## 偏好优化超参数动力学：LR、$\beta$ 与数据规模

在从全量 `smoltalk2` [SFT 检查点](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-checkpoints/tree/it-SFT)出发的偏好优化阶段，核心超参数仅有三个：**学习率（LR）**、**$\beta$ 参数**与 **Batch Size**。

### 1. 学习率消融：严守 SFT 的 1/5–1/20 安全窗口

由于偏好优化的对比梯度同时包含正向与负向推力，且作用在已经高度尖锐化的 SFT 条件概率分布上，过大的学习率极易破坏长链推理所需的 token 概率校准。团队在 `1e-7`（约为 SFT 学习率 `2e-5` 的 1/200）至 `1e-5`（约为 SFT 的 1/2）区间进行了完整扫描：

{% embed embeds/e60_d3-po-lr-ablation.html 450 偏好优化学习率消融实验：1e-7 至 1e-5 对 /think 与 /no_think 两种推理模式性能的影响 %}

- **`/think` 模式对 LR 极其敏感**：学习率大约为 SFT 的 1/10（约 `1e-6`–`2e-6`）时双模式同时提分；一旦超过这个 1/10 上限，长思考模式全面退化。
- **`/no_think` 模式相对稳健**：在 `5e-6` 达到峰值（但主要由 LiveCodeBench v4 单项拉高），因此 SmolLM3 最终保守锁定 `1e-6`。
- **工程准则**：扫描区间优先锁定在 $\text{LR}_{\text{SFT}} \times [0.05, 0.2]$。

### 2. $\beta$ 参数消融与数学机制辨析

团队对 $\beta \in [0.01, 0.99]$ 进行了系统扫描：

{% embed embeds/e61_d3-po-beta-ablation.html 450 偏好优化 β 参数消融实验：0.01 至 0.99 取值对双推理模式下游性能的影响 %}

<div class="callout algorithm" markdown="1">
**$\beta$ 作用的精确数学解析（结合原著实验观察）**

回顾 APO-zero 的梯度：
$$\nabla_\theta \mathcal{L}_{\text{APO-zero}} = -\beta \Big[\sigma'(u_c) \nabla_\theta \log \pi_\theta(y_c) - \sigma'(u_r) \nabla_\theta \log \pi_\theta(y_r)\Big], \quad u = \beta \log \frac{\pi_\theta}{\pi_{\text{ref}}}$$
在训练初期，$\pi_\theta \approx \pi_{\text{ref}}$，故 $u_c \approx u_r \approx 0$ 且 $\sigma'(0) = 0.25$。此时**有效梯度步长正比于 $\beta \cdot \text{LR}$**：
- 当 $\beta$ 过小（如 `0.01`）时，在固定 1 个 epoch 与固定小 LR 下，有效更新幅度过弱，且在带噪偏好对上难以拉开有效间隔，导致收益不足甚至略微退化；
- 当 $\beta = 0.1$ 时，梯度驱动力与 $\sigma'(\beta \log \frac{\pi_\theta}{\pi_{\text{ref}}})$ 的饱和阻尼达到最佳平衡，两种推理模式同时取得最高分；
- 当 $\beta$ 过大（超过 `0.5`）时，虽然初始拟合偏好数据的驱动力很强，但单步梯度放大且容易过拟合偏好集，抹除 SFT 阶段保留的未测隐性能力。
这从数学上解释了原著的实测结论：建议扫描 $\beta \in [0.01, 0.5]$，通常 $\beta \ge 0.1$ 表现更佳。
</div>

### 3. 偏好数据规模扩展与最终帕累托前沿

团队在 2k 到 340k 条偏好对的跨度上测试了数据扩展曲线：

{% embed embeds/e62_d3-po-size-ablation.html 450 偏好数据集规模消融实验：2k 至 340k 偏好对下的性能变化趋势 %}

关键系统洞察：
- 仅用数万条偏好对即可带来显著超越 SFT 的收益，非常适合早期消融快速试错；
- 超过 100k 偏好对后，`/think` 模式出现轻微过拟合退化（但幅度远小于 LR 失当）；SmolLM3 最终选用 **169k** 偏好对。
- 整合全部消融决策后，**SmolLM3-3B** 与 Qwen 系列混合推理模型并肩站上同量级帕累托前沿：

{% embed embeds/e63_instruct-models-without-reasoning.html 450 不含显式推理模式的指令微调模型综合性能帕累托前沿对比 %}

### 偏好优化实战五条军规

1. **大胆自建合成偏好数据**：依托低成本推理服务批量构造“强 vs. 弱”偏好对性价比极高；
2. **DPO 起手，APO / ORPO / KTO 进阶**：按偏好数据与当前模型的强弱关系选型，APO-zero 在强模型蒸馏型偏好上常大幅胜过 DPO；
3. **学习率取 SFT 的 ~1/10**（在 1/5–1/20 内网格扫描）；
4. **$\beta$ 在 `0.01–0.5` 内扫描**，重点关注 `0.1` 附近；
5. **警惕单轮过拟合**：多数离线偏好算法超过 1 epoch 即过拟合，最佳工程实践是将数据切分多份、迭代训练。

然而，离线偏好优化的天花板锁死在静态数据集质量上。要让模型在多步数学证明、可执行代码验证与复杂规划上实现质的飞跃，必须进入在线交互与强化学习领域。

## 在线强化学习（GRPO / RLVR）核心机制与系统架构

### RLHF vs. RLVR：优化目标的范式迁移

当任务具备**可自动检验的正确性标准**（代码单元测试、数学符号等价验证、API 状态检验）或需要**跨越多步的长程规划**时，标量结果奖励比局部成对偏好有效得多：

- **RLHF**（InstructGPT [[@instructgpt](https://huggingface.co/papers/2203.02155)]）：先用人类偏好训练代理奖励模型（RM），再通过 RL 优化策略。核心缺陷在于 RM 只是近似函数，策略极易发掘 RM 盲区触发**奖励黑客（Reward Hacking）**（例如输出重复无意义的 `"the the the the"` 骗取高分）。
- **RLVR**（DeepSeek-R1 普及）：直接用确定性验证器（Verifier）给出二值或规则化正确性奖励，大幅压缩奖励黑客空间（但如后文所示，仍会出现长度层面的隐性 Reward Hacking！）。

### GRPO 算法完整数学剖析

传统 PPO 需要维护一个与策略模型同规模的 **Critic（价值网络 $V_\phi$）** 来估计状态价值并计算 GAE 优势函数，这在分布式训练中带来了接近翻倍的参数、梯度与 AdamW 优化器状态显存开销，且 Critic 在长稀疏奖励推理任务上极难准确收敛。

**GRPO（Group Relative Policy Optimization）**彻底移除了 Critic 网络：对每个提示词 $q$，用旧策略 $\pi_{\theta_{\text{old}}}$ 采样一组共 $G$ 条完整输出 $\{o_1, o_2, \dots, o_G\}$，由验证器分别打分得到 $\{r_1, r_2, \dots, r_G\}$，并以**组内统计量作为基线**计算每条轨迹的归一化相对优势（Group-Relative Advantage）：

$$\hat{A}_{i,t} = \frac{r_i - \operatorname{mean}(\{r_1, \dots, r_G\})}{\operatorname{std}(\{r_1, \dots, r_G\}) + \epsilon_{\text{norm}}}$$

<div class="callout algorithm" markdown="1">
**GRPO 完整目标函数（重要性采样 + 裁剪 + 低方差非负 KL 惩罚）**

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{q \sim \mathcal{D},\, \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot|q)} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \Big( \min\big(\rho_{i,t} \hat{A}_{i,t},\; \operatorname{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon) \hat{A}_{i,t}\big) - \beta \, \mathbb{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}}) \Big) \right]$$

其中三大核心组件各司其职：
1. **Token 级重要性采样比率（Importance Sampling Ratio）**：
   $$\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$$
   用于修正“一次采样多批、连续执行 $k$ 次梯度更新”或异步生成所带来的**策略滞后（Policy Lag）**。当第 1 步严格同策略时 $\rho_{i,t} = 1$；后续略微离策略的更新由 $\rho_{i,t}$ 重加权。
2. **信任域裁剪（Clipping）**：$\operatorname{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)$ 截断过大概率漂移——若 $\hat{A}_{i,t} > 0$，一旦 $\rho_{i,t} > 1+\epsilon$ 梯度即被截断为零；若 $\hat{A}_{i,t} < 0$，一旦 $\rho_{i,t} < 1-\epsilon$ 梯度截断为零。这保证了策略滞后在十余步以内（通常 $<16$ 步）依然稳定不崩。
3. **Schulman $k_3$ 无偏低方差非负 KL 估计器**：
   $$\mathbb{D}_{\text{KL}}\big(\pi_\theta \,\|\, \pi_{\text{ref}}\big) \approx \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} - \log \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} - 1 \ge 0$$
   相比直接计算 $-\log(\pi_{\text{ref}}/\pi_\theta)$，由于 $e^x - x - 1 \ge 0$ 恒成立，$k_3$ 估计器保证逐 token KL 恒非负且方差大幅降低，防止策略灾难性偏离基座语言能力。
</div>

{% details 工程深挖：GRPO 组内归一化的两个隐藏陷阱（Zero-Variance Group 与 Length Bias） %}
1. **零方差组（Zero-Variance Group）算力浪费**：若一个提示词太简单（$G$ 条全对，$r_i \equiv 1$）或太难（$G$ 条全错，$r_i \equiv 0$），则 $r_i - \operatorname{mean}(r) = 0$，整组产生**完全为零的策略梯度**，白白消耗宝贵的推理 Rollout GPU 时间。这也是 DAPO 提出 Dynamic Sampling（动态过滤全对/全错组）与课程采样的核心原因。
2. **序列级 $1/|o_i|$ 归一化的长度偏差（Length Bias）**：标准 GRPO 对每条样本按 $1/|o_i|$ 求平均。对正优势回复（$\hat{A}_i > 0$），短回复的每个 token 获得的梯度权重大；而对负优势回复（$\hat{A}_i < 0$），长错误回复的每个 token 受到的惩罚反而被 $1/|o_i|$ 稀释，无形中降低了模型“缩短错误废话”的动力。Dr. GRPO 与 DAPO（Token-level Policy Gradient Loss）正是通过消除 $1/|o_i|$ 偏差来改进训练动态。
{% enddetails %}

### 系统架构瓶颈：为什么异步 Rollout（verl / PipelineRL）能提速 4–5×？

从 GPU 硬件微架构视角看，RL 训练由两大异构阶段交替组成：
- **Rollout 生成阶段（Memory-Bandwidth Bound）**：自回归逐 token 解码受限于 HBM 显存带宽与 KV Cache 容量。在推理模型中，输出长度呈剧烈肥尾分布（例如 90% 的序列在 2k–4k token 结束，但 1% 的序列拉长到 16k–32k token）。在**同步 RL（Synchronous RL）**中，所有 DP Rank 必须等待整个 Global Batch 中最长那一条 straggler 序列解码完毕，才能同步进入训练阶段，导致集群出现大面积 GPU 空转气泡（Bubble）。
- **Actor 训练阶段（Compute Bound）**：批量前向与反向传播，GPU Tensor Core 算力利用率（MFU）高，耗时远短于长序列生成。

[verl](https://github.com/volcengine/verl) 与 [PipelineRL](https://github.com/ServiceNow/PipelineRL) 等框架通过**异步 Rollout 引擎（vLLM / SGLang）与 Actor 训练进程解耦 + “飞行中”权重更新（In-flight Weight Updates）**打破了长尾锁步同步：已完成生成的短序列立刻送入经验缓冲区供训练消费，而 Actor 更新后的权重通过 NCCL 广播热更新至推理节点，将策略滞后（policy lag）控制在 `< 16` 步的安全裁剪边界内，端到端吞吐轻松达到同步方案的 **4–5 倍**。

## 混合推理模型的 RLVR 动力学与长度调控实战

SmolLM3 正式发布时因时间紧凑跳过了 RL，但团队在发布后围绕 SmolLM3 [最终 APO 检查点](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-checkpoints/tree/it-soup-APO) 开展了深入的 RLVR 研究，揭示了混合推理模型独有的动力学难题。

### 问题暴露：双模式长度鸿沟与“测试时算力套利”

观察 SmolLM3 最终 APO 检查点在 AIME25 上的初始长度分布：`/no_think` 中位数仅 **~2k tokens**，而 `/think` 中位数高达 **16k tokens** 且呈显著肥尾分布：

{% embed embeds/e64_d3-rl-token-histogram.html 450 SmolLM3 最终 APO 检查点在 AIME25 上 /no_think 与 /think 模式的输出 Token 长度分布直方图 %}

团队首先尝试用 [Big-Math](https://huggingface.co/datasets/SynthLabsAI/Big-Math-RL-Verified)（25 万+ 带验证答案数学题）子集优化 `/no_think` 模式。结果发现，**朴素 GRPO 立即触发了“长度奖励黑客”**：即便系统提示词明确关闭了思考模式，策略依然发现了提升期望奖励 $\mathbb{E}[R]$ 的捷径——延长思维链、反复自我验证！

{% embed embeds/e65_d3-rl-full-length.html 450 对 SmolLM3 朴素应用 RLVR 虽然带来了高奖励与下游性能提升，但代价是生成长度剧烈膨胀 %}

本质上，这是模型在执行**测试时算力套利（Test-Time Compute Arbitrage）**：当奖励函数只考核最终答案正确率且不计 token 成本时，利用已有底层推理先验拉长推理链是严格支配策略。于是 `/no_think` 模式自发退化为 `/think` 模式，并高频涌现自我反思认知标记（`"Wait, ..."`）[@cognitivebehaviours]：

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

### 精准制动：DAPO 软超长惩罚 $R_{\text{length}}(y)$ 的梯度工程

如果采用简单的**硬截断（Hard Truncation）**——超过 $L_{\text{max}}$ 直接判错扣分——模型在 $L_{\text{max}}$ 边界两侧会遭遇阶跃式奖励悬崖，导致优势函数方差暴增，且模型在尚未逼近上限时完全感知不到长度压力。

采用 DAPO 论文[[@dapo](https://huggingface.co/papers/2503.14476)]提出的**分段线性软超长惩罚（Soft Overlong Punishment）**，引入最大长度 $L_{\text{max}}$ 与软缓冲带 $L_{\text{cache}}$：

$$
R_{\text{length}}(y) = \begin{cases}
0, & |y| \le L_{\text{max}} - L_{\text{cache}} \\[4pt]
\dfrac{L_{\text{max}} - L_{\text{cache}} - |y|}{L_{\text{cache}}}, & L_{\text{max}} - L_{\text{cache}} < |y| \le L_{\text{max}} \\[6pt]
-1, & L_{\text{max}} < |y|
\end{cases}
$$

在缓冲区间 $(L_{\text{max}} - L_{\text{cache}}, L_{\text{max}}]$ 内，每多生成 1 个 token，总奖励稳定线性衰减 $\Delta R / \Delta |y| = -1 / L_{\text{cache}}$。在 GRPO 同组对比中，同样答对的候选轨迹里，**更紧凑精炼的推理链会获得严格更高的组内相对优势 $\hat{A}_i$**，从而平滑地将长度分布推回安全区。

团队以 512 tokens 为步长，将超长惩罚阈值从 `1.5k` 扫描至 `4k`，清晰描绘了“平均奖励-生成长度-AIME25 准确率”的帕累托权衡曲线：

{% embed embeds/e66_d3-rl-reward-curves.html 450 引入超长惩罚可有效约束每次 Rollout 的生成长度，同时平均奖励也会相应下降 %}

{% embed embeds/e67_d3-rl-aime25.html 450 不同超长惩罚配置下 SmolLM3 经 RLVR 训练后在 AIME25 上的下游性能曲线 %}

取出第 400 步的检查点与初始策略对比 token 长度分布，可见 `2k–4k` 区间精准锁住了分布尾部，同时保留了充裕的推理空间：

{% embed embeds/e68_d3-rl-token-comparison.html 450 第 400 步检查点在不同超长惩罚阈值下的输出 Token 长度分布对比（与初始策略对照） %}

在 **2.5k–3k** 的最佳长度惩罚窗口下，GRPO 在 AIME 2025 上相比离线 APO **成绩几乎翻倍**：

{% embed embeds/e69_d3-rl-aime25-comparisons.html 450 AIME 2025 上离线偏好优化（APO）与在线强化学习（GRPO）性能对比 %}

<div class="callout takeaway" markdown="1">
**架构级反思：为何前沿团队开始拆分 Instruct 与 Thinking 模型？**

团队尝试对 `/no_think` 与 `/think` 实施联合 RL 训练时发现：两种模式需要差异悬殊的长度惩罚（如 2.5k vs. 16k+），在共享参数的 Transformer 上，两条梯度方向（“压缩精炼” vs. “深度展开”）相互拉扯引发严重训练震荡。这也直接呼应了工业界的新架构风向——例如 Qwen 团队后期将 [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) 与 [Qwen3-4B-Thinking-2507](https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507) 解耦为独立权重发布，彻底消除双模式 RL 的目标冲突。
</div>

## 超越完整 RL：在线 DPO 与同策略蒸馏（On-Policy Distillation）

鉴于完整 RL 系统在异步基础设施、奖励塑形与超参稳定性上的高昂工程成本，两类更轻量的同策略范式正成为中小参数模型的性价比王者：

1. **在线 / 半在线 DPO（Online / Semi-Online DPO）**[@onlinedpo]：策略持续采样新回复并交由评分器/验证器实时标注偏好对，消除静态数据集的分布漂移。
2. **同策略蒸馏（On-Policy Distillation，GKD）**[@gkd]：学生策略每步自己采样一条轨迹 $y \sim \pi_{\theta}(\cdot \mid x)$，直接最小化学生与强教师在这条同策略轨迹上的**反向 KL 散度（Reverse KL）**：

$$\mathcal{L}_{\text{OPD}}(\theta) = \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot|x)} \left[ \sum_{t=1}^{|y|} D_{\text{KL}}\Big(\pi_\theta(\cdot \mid x, y_{<t}) \,\Big\|\, \pi_{\text{teacher}}(\cdot \mid x, y_{<t})\Big) \right]$$

<div class="callout algorithm" markdown="1">
**信息论视角：为什么同策略蒸馏能用 1/10 的 GPU 小时碾压 GRPO？**

- **监督信号密度差出数量级**：GRPO 对一条长达 4,000 token 的数学推理链，只在末尾拿到 **1 个标量验证奖励**（$O(1)$ 信息量），需要每题采样 $G=8\sim 64$ 条 rollout 靠蒙特卡洛方差缓慢归因；而同策略蒸馏只需采样 **1 条 rollout**，教师模型单次前向就能在每个位置 $t$ 上给出覆盖全词表 $|V|$ 的稠密概率分布指导（$O(T \cdot |V|)$ 信息量）！
- **反向 KL 的锁峰特性（Mode-Seeking）**：相比离策略 SFT 蒸馏（前向 KL，强迫小容量学生硬吞自己学不会的所有教师模式导致概率摊薄），同策略反向 KL 只在**学生自己走到哪一步**时，由教师即时纠正“你当前状态下最该选哪个 token”，完美契合中小模型（`<30B`）的容量边界。
</div>

### 后训练同策略方法选型决策矩阵

| 算法 | 适用场景 | 核心权衡 | 最佳实践模型规模 |
| --- | --- | --- | --- |
| **在线 DPO（Online DPO）** | 偏好标签获取廉价；需在分布漂移过程中持续对齐 | 易迭代扩展、比 RL 稳健，但受制于评分器质量与框架支持度 | 任意规模（只要偏好信号可突破模仿上限） |
| **同策略蒸馏（On-policy distillation）** | 手握更强教师模型，追求极致算力 ROI | 实现简洁、算力开销极低，但受限于教师能力上限与偏置（目前 TRL / NemoRL 支持） | **中小模型（`<30B`）首选** |
| **强化学习（GRPO / RLVR）** | 具备可验证奖励或长程多步推理；追求突破所有现有教师的天花板 | 上限最高、无教师天花板，但算力昂贵、奖励黑客与稳定性调优复杂；生态支持最广 | **中大模型（`20B+`）与旗舰模型冷启动后拔高** |

### 工业界实证：Qwen3、Thinking Machines 与 FAIR 的三组硬核数据

**实证一：Qwen3 旗舰探索 + 轻量级同策略蒸馏流水线**[[@qwen3](https://arxiv.org/abs/2505.09388)]

Qwen3 将昂贵的四阶段 RL 集中在 235B/32B 旗舰模型上，随后全部中小尺寸模型（30B-A3B 至 0.6B）均通过强到弱同策略蒸馏获得：

<figure class="book-figure">
<svg viewBox="0 0 860 280" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Qwen3 旗舰模型四阶段训练与轻量级模型强到弱蒸馏流程图">
  <defs>
    <marker id="qwen-arrow-g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/>
    </marker>
  </defs>
  <rect x="12" y="14" width="836" height="114" rx="10" fill="none" stroke="#94a3b8" stroke-dasharray="5,4" stroke-width="1.4"/>
  <text x="26" y="34" font-size="13" font-weight="700" fill="#475569">旗舰模型（Flagship Models）：负责突破能力天花板</text>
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

  <line x1="130" y1="79" x2="154" y2="79" stroke="#64748b" stroke-width="1.6" marker-end="url(#qwen-arrow-g)"/>
  <line x1="276" y1="79" x2="300" y2="79" stroke="#64748b" stroke-width="1.6" marker-end="url(#qwen-arrow-g)"/>
  <line x1="406" y1="79" x2="430" y2="79" stroke="#64748b" stroke-width="1.6" marker-end="url(#qwen-arrow-g)"/>
  <line x1="546" y1="79" x2="570" y2="79" stroke="#64748b" stroke-width="1.6" marker-end="url(#qwen-arrow-g)"/>
  <line x1="676" y1="79" x2="700" y2="79" stroke="#64748b" stroke-width="1.6" marker-end="url(#qwen-arrow-g)"/>

  <rect x="12" y="152" width="836" height="114" rx="10" fill="none" stroke="#94a3b8" stroke-dasharray="5,4" stroke-width="1.4"/>
  <text x="26" y="172" font-size="13" font-weight="700" fill="#475569">轻量级模型（Lightweight Models）：以 1/10 算力承接旗舰能力</text>

  <rect x="26" y="188" width="150" height="58" rx="7" fill="#f1f5f9" stroke="#94a3b8" stroke-width="1.2"/>
  <text x="101" y="222" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b">轻量基座模型</text>

  <rect x="330" y="188" width="210" height="58" rx="7" fill="#fef3c7" stroke="#d97706" stroke-width="1.3"/>
  <text x="435" y="212" text-anchor="middle" font-size="12" font-weight="700" fill="#1e293b">强到弱同策略蒸馏</text>
  <text x="435" y="230" text-anchor="middle" font-size="11" fill="#475569">单次 Rollout + 教师 Logits KL</text>

  <rect x="650" y="188" width="184" height="58" rx="7" fill="#f8d7da" stroke="#c85a68" stroke-width="1.3"/>
  <text x="742" y="212" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1e293b">Qwen3-30B-A3B</text>
  <text x="742" y="230" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1e293b">14B / 8B / 4B / 1.7B / 0.6B</text>

  <line x1="176" y1="217" x2="328" y2="217" stroke="#64748b" stroke-width="1.6" marker-end="url(#qwen-arrow-g)"/>
  <line x1="540" y1="217" x2="648" y2="217" stroke="#64748b" stroke-width="1.6" marker-end="url(#qwen-arrow-g)"/>
  <path d="M 768 108 L 768 139 L 435 139 L 435 186" fill="none" stroke="#d97706" stroke-width="1.8" stroke-dasharray="6,3" marker-end="url(#qwen-arrow-g)"/>
  <text x="605" y="134" text-anchor="middle" font-size="11" font-weight="600" fill="#b45309">教师模型稠密 Logits 监督</text>
</svg>
<figcaption>Qwen3 双轨后训练管线：旗舰模型承担高成本多阶段 RL 探索，中小模型通过同策略蒸馏高效吸收能力。</figcaption>
</figure>

仅耗费 **1,800 GPU 小时**（约为 RL 所需 **17,920 GPU 小时**的 1/10），同策略蒸馏在全部 6 项硬核基准上大幅反超强化学习（AIME25 领先 10 个百分点，LiveCodeBench v5 领先 7.4 个百分点）：

| 方法 | AIME24 | AIME25 | MATH500 | LiveCodeBench v5 | MMLU-Redux | GPQ Diamond | GPU 小时数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 离策略蒸馏（Off-policy distillation） | 55.0 | 42.8 | 92.4 | 42.0 | 86.4 | 55.6 | - |
| + 强化学习（RL） | 67.6 | 55.5 | 94.8 | 52.9 | 86.9 | 61.3 | 17,920 |
| + 同策略蒸馏（On-policy distillation） | **74.4** | **65.5** | **97.0** | **60.3** | **88.3** | **63.3** | **1,800** |

**实证二：缓解灾难性遗忘与跨分词器蒸馏（GOLD）**

[Thinking Machines](https://thinkingmachines.ai/blog/on-policy-distillation/) 进一步表明：当 Qwen3-8B 在企业内部专用数据上继续微调导致通用对话遵循能力（IFEval）骤降时，低成本同策略蒸馏可以几乎无损地修复遗忘行为：

![Thinking Machines 实验结果：Qwen3-8B 在内部数据微调后 IFEval 对话性能大幅退化，但通过低成本同策略蒸馏即可有效恢复](/assets/images/Screenshot_2025-10-30_at_13_02_36_29c1384e-bcac-80d6-a72d-ff34bc221b60.png)

传统同策略蒸馏的唯一核心限制在于要求**师生共享完全相同的分词器（Tokenizer）**，从而逐 token 对齐词表维度计算 KL 散度。Hugging Face 团队为此提出了**通用同策略 Logit 蒸馏（General On-Policy Logit Distillation，GOLD）**（详见[技术解析 ↗](https://huggingface.co/spaces/HuggingFaceH4/on-policy-distillation)），打破了跨家族、跨词表模型的蒸馏壁垒。

**实证三：FAIR 关于离线 / 半在线 / 在线 DPO 对比 GRPO 的同步频次权衡**[[@online-offline](https://huggingface.co/papers/2506.21495)]

FAIR 的研究系统刻画了策略同步周期 $s$（每经过 $s$ 个优化器步才重新用最新权重生成一次偏好数据）对最终性能的影响：

{% embed embeds/e70_rl-training-sync.html 450 离线、半在线、在线偏好优化与 GRPO 训练同步机制及策略更新频率对比 %}

| 训练方法 | Math500 | NuminaMath | AMC23 |
| --- | --- | --- | --- |
| 基座种子模型（Llama-3.1-8B-Instruct） | 47.4 | 33.9 | 23.7 |
| 离线 DPO（$s = \infty$） | 53.7 | 36.4 | 28.8 |
| 半在线 DPO（$s = 100$） | **58.9** | 39.3 | **35.1** |
| 半在线 DPO（$s = 10$） | 57.2 | 39.4 | 31.4 |
| 在线 DPO（$s = 1$） | 58.7 | **39.6** | 32.9 |
| GRPO | 58.1 | 38.8 | 33.6 |

**系统工程启示**：半在线 DPO（$s=100$）在 Math500（**58.9**）和 AMC23（**35.1**）上甚至反超了严格在线 DPO（$s=1$）与 GRPO。在集群层面，每 100 步才同步一次权重并批量离峰生成，彻底规避了高频推理-训练切换与 NCCL 权重热同步的调度开销，是用极简工程换取准 RL 级性能的绝佳折中！

{% details 综合自测：假设你要为团队的 7B 代码/数学模型设计后训练路线，如何按算力预算做技术选型？ %}
1. **极低预算 / 已有 70B+ 强开源教师（如 Qwen3-32B / 235B）**：优先采用 **SFT → 同策略蒸馏（若同词表用标准 GKD，跨词表用 GOLD）**，仅需单条 rollout 与 1/10 RL 算力即可把 7B 推至逼近教师的水平；
2. **中等预算 / 无合适教师或希望离线迭代**：采用 **SFT → 强 vs. 弱合成数据 APO-zero（LR ≈ SFT/10，$\beta \approx 0.1$）→ 半在线 DPO（$s \approx 50\text{–}100$）**，兼顾硬件吞吐与分布对齐；
3. **高预算 / 具备完备代码沙箱与数学验证器、力求突破教师上限**：在 APO-zero 之后接入**异步 GRPO（verl / PipelineRL）+ DAPO 软超长惩罚（$L_{\text{max}}$ 与 $L_{\text{cache}}$ 精细调控）**，若同时需要快慢思考两种模式，优先评估拆分为独立 Instruct / Thinking 模型以避免联合 RL 梯度冲突。
{% enddetails %}

## 后训练篇小结：迈向集群基础设施

至此，从评测体系、Chat Template、SFT、离线偏好优化（DPO/APO）到在线强化学习（GRPO/RLVR）与同策略蒸馏的后训练全链路算法与配方已完整闭环。然而在真实的大规模训练中，算法设计与底层算力基础设施始终密不可分——从 GPU SM/HBM 微架构、NVLink/EFA 高速互联到并行存储与弹性容错，下一篇将深入揭秘支撑万亿 Token 与大规模异步 RL 跑满集群吞吐的底层基建艺术。
