在大语言模型工程实践中，**从 100B 消融放大到 11T 全量预训练，绝不是简单地改大 `train_steps` 和节点数**。当集群规模扩张到 384 张 H100 GPU（48 节点）、训练数据体量达到 24 TB、训练周期拉长到近 1 个月时，存储缓存边界、数据加载器内存复杂度、分布式并行随机数语义以及 BF16 数值动力学都会同时暴露在显微镜下。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">起飞门禁与算力账本</div>
    <p>48 节点 Slurm 独占预留、GPU Fryer/DCGM 压测剔除 2 张降频卡、自动评测与 <code>--requeue</code> 续训、30% MFU 吞吐基线（13.5k–14k tok/s）。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">四大规模化谜团排障</div>
    <p>FSx/Weka 驱逐 → 本地 NVMe + 热备节点；<code>nanosets</code> 索引膨胀 → <code>TokenizedBytes</code>；文档顺序读 → 序列级预洗牌；TP=2 同种子退化 → 按 Rank 偏移种子。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">Loss Spike 与数值精度</div>
    <p>Grad Norm 与 Loss 联合波形指纹、BF16 7-bit 尾数吞噬阈值推导、FP32 梯度累加必要性，以及 Z-loss / QK-Norm 稳定性工具箱。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">Mid-Training 与长上下文</div>
    <p>8T + 2T + 1.1T 三阶段退火、4k→32k→64k 渐进扩窗、RoPE ABF（2M/5M）频谱分辨率权衡与 YaRN 128k 推理外推原理。</p>
  </div>
</div>

---

## 一、启动前检查清单（Preflight Checklist）与集群算力账本

在大规模集群上，**每一次非计划中断或隐性性能退化都在直接烧毁昂贵的 GPU 小时**。SmolLM3 在正式拉起 384×H100 训练前，构建了一套端到端的上线门禁体系。

### 1.1 五大开训门禁矩阵

| 门禁维度 | 核心验证项与工具链 | SmolLM3 实战配置与排雷案例 | 缺失时的典型故障模式 |
| :--- | :--- | :--- | :--- |
| **集群与硬件压测** | Slurm Reservation；[GPU Fryer](https://github.com/huggingface/gpu-fryer)；[DCGM Diagnostics](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html) | 锁定固定 48 节点预留；压测提前揪出并替换 **2 张发生降频（throttling）的 H100** | 单张慢卡通过 All-Reduce 同步栅栏把整个 384 卡集群拖垮至最慢节点速度（Straggler 效应） |
| **存储与 Checkpoint 清理** | 异步上传 S3 + 本地滚动清理策略 | Checkpoint 上传 S3 后，在下一个 Checkpoint 落盘后立即删除本地旧副本，本地高速 SSD 永远只留 1 份 | 本地 SSD 写满导致 `ENOSPC` 崩溃，或 Checkpoint 写入卡死阻塞训练步 |
| **全自动评测管线** | Checkpoint 落盘事件驱动评测作业 + Wandb / [Trackio](https://github.com/gradio-app/trackio) | 每次保存 Checkpoint 自动拉起集群评测任务并实时绘图，无人工介入 | 评测滞后数天，像 Mystery #4 这类静默退化直到浪费数万 GPU 小时才被发现 |
| **容错与自动续训** | Slurm `--requeue` + 最新 Checkpoint 自动加载 | 节点故障退出后自动重入队列并从最近 Checkpoint 无缝恢复 | 夜间故障无人值守，集群空转十余小时 |
| **全栈观测指标** | 训练指标（Loss、Grad Norm、tok/s）+ 硬件指标（温度、显存、利用率） | Grafana 仪表盘 + Slack 实时硬件异常告警；核对全部 config、脚本与提交命令 | 吞吐掉速或单卡显存/温度异常无法关联根因，陷入盲目排查 |

### 1.2 吞吐量与 MFU 的工程账本

为什么原书反复强调“吞吐量下跌 50%，一个月训练就会变成两个月”？对于 $N \approx 3\times 10^9$ 参数的稠密 Transformer，处理每个 Token 的标准前向+反向浮点运算量约 $C_{\text{tok}} \approx 6N$（开启 Activation Checkpointing 时约 $8N$，按 MFU 惯例仍以 $6N$ 计入有效模型算力）。单张 H100 SXM5 的 BF16 Tensor Core 理论峰值算力为 $F_{\text{peak}} = 989\text{ TFLOPS}$，因此 384 卡集群的 MFU 与吞吐关系满足：

$$\text{MFU} = \frac{6 N \cdot \text{Throughput}_{\text{cluster}}}{N_{\text{GPU}} \cdot F_{\text{peak}}}$$

而全量训练 $D = 11 \times 10^{12}$ Token 所需的纯计算墙钟时间（不含故障恢复与 Checkpoint 阻塞）为：

$$T_{\text{wall}} = \frac{D}{\text{Throughput}_{\text{cluster}}} = \frac{6 N D}{N_{\text{GPU}} \cdot F_{\text{peak}} \cdot \text{MFU}}$$

代入 SmolLM3 参数（$N \approx 3\text{B}$，$D = 11\text{T}$，$N_{\text{GPU}} = 384$，$\text{MFU} \approx 30\%$）：
- 所需有效总算力 $6 N D \approx 1.98 \times 10^{23}\text{ FLOPs}$；
- 集群有效算力 $384 \times 989\text{ TFLOPS} \times 0.30 \approx 1.14 \times 10^{17}\text{ FLOP/s}$；
- 对应理论墙钟时间约 $1.74 \times 10^6\text{ s} \approx 20.1\text{ 天}$（计入序列开销、评测、Checkpoint 落盘、重启与实际每步有效吞吐后接近一个月）。

<div markdown="1" class="takeaway">

**工程铁律：上线前必须跑全规模吞吐消融**

SmolLM3 在正式启动前专门在完整 48 节点上验证了 30% MFU 吞吐基线（实测监控稳态目标为 13,500–14,000 tokens/sec，注：此数值口径通常对应单节点或日志记录的特定并行组吞吐）。拥有精确的“预期稳态基线”，才可能在开训数小时内立刻识别出非正常的吞吐塌方。

</div>

---

## 二、规模化四大谜团（Mystery #1–#4）：排障决策树与根因剖析

当 SmolLM3 从 100B 消融切换到 11T 正式训练时，唯一发生变化的外部条件只有三个：**数据集体量（子集 → 24 TB 全量）**、**训练步数（32k 级 → 3.2M 级）**以及**长时满载下的硬件状态**。随后接连爆发的四个故障，构成了一份堪称教科书级别的大规模分布式系统排障实战案例。

### 2.1 谜团一：FSx (Weka) 缓存驱逐引发的吞吐雪崩

开训数小时后，吞吐曲线迅速下坠并反复剧烈掉零，但此前 48 节点吞吐消融从未出现类似问题：

{% embed embeds/e36_d3-line-chart.html 450 谜团一：开训数小时内吞吐量剧烈下滑并出现反复骤降（FSx/Weka 缓存驱逐导致 I/O Stall） %}

通过将吞吐曲线与节点系统指标做时间轴对齐，团队发现**吞吐下坠与磁盘读延迟尖峰精确重合**，瞬间排除计算与网络通信瓶颈，锁定存储层。

#### 集群三级存储体系与故障恢复带宽对比

| 存储层级 | 底层实现 | 吞吐/延迟特性 | 24 TB 全量训练下的瓶颈 | 故障节点数据恢复方案与耗时 |
| :--- | :--- | :--- | :--- | :--- |
| **FSx (Weka)** | 网络附加并行文件系统 + “keep-hot” 缓存层 | 命中缓存极快；发生缓存淘汰后回源 S3 延迟暴涨 | 24 TB 工作集叠加其他团队占用，**打穿 Weka 热缓存容量**，训练中途分片被持续驱逐再回源，造成严重 I/O Stall | 共享命名空间无需单机拷贝，但无法 pin 住目录，导致全局吞吐崩盘 |
| **Scratch (本地 NVMe RAID)** | 单节点 8 × 3.5 TB NVMe 组 RAID（共 28 TB 可用空间级别） | 节点本地独占、高并发顺序/随机读带宽极稳，不受其他租户干扰 | 节点宕机更换后新节点无本地数据 | ① `s5cmd` 从 S3 拉取：3 小时（有效吞吐 $\approx 2.2\text{ GB/s}$）<br>② 同机房健康节点 `fpsync` 对拷：1.5 小时（有效吞吐 $\approx 4.4\text{ GB/s}$）<br>③ **Slurm 预留 1 台预加载数据的热备节点**：**0 秒切换恢复** |
| **S3** | 远端对象存储 | 高持久性，直接流式拉取高吞吐随机读延迟高 | 直接流式供数速度无法喂饱 384 张 H100 | 作为冷数据底座与 Checkpoint 持久化目标 |

<div markdown="1" class="takeaway">

**热备节点（Warm Spare）的经济账**

在 48 节点集群中多预留 1 台节点（算力成本仅增加约 $1/48 \approx 2.1\%$），却把每次节点故障带来的 1.5 小时全集群停机损失（$48 \times 1.5 = 72$ 节点小时）直接归零；而且热备节点平时跑自动化评测与开发调试，几乎没有算力闲置。

</div>

---

### 2.2 谜团二：`nanosets` 步数索引膨胀导致的共享内存抖动

迁移到本地 NVMe Scratch 后，整体吞吐虽有回升，但单个尖锐骤降反而比之前更加剧烈（下图橙色 vs 蓝色消融基线），且此时硬件监控（温度、磁盘延迟、网络）全部正常：

{% embed embeds/e37_d3-line-chart.html 450 谜团二：迁移至本地 Scratch 后（橙色）与消融实验（蓝色）的吞吐量对比，单次骤降更为尖锐 %}

#### 经典二分控制变量排障法

1. **剥离集群规模与硬件因素**：从 48 节点退回 **1 个节点**复现——无论选哪台物理机，尖锐骤降均稳定复现。**硬件与跨机网络被 100% 排除**。
2. **锁定唯一残留变量——`train_steps`**：在 3 个初始变化量中，数据存储已解决、硬件已排除，仅剩总步数（3.2M vs 32k）。通过如下配置切换做对照实验：

```diff
## Short run (32k steps)
- "lr_decay_starting_step": 2560000
- "lr_decay_steps": 640000
- "train_steps": 3200000

## Long run (3.2M steps)
+ "lr_decay_starting_step": 26000
+ "lr_decay_steps": 6000
+ "train_steps": 32000
```

{% embed embeds/e38_d3-line-chart.html 450 步数对比实验：32k 短跑与 3.2M 长跑的吞吐量曲线，证明骤降幅度与频率随总步数单调加剧 %}

#### 底层机制剖析：为什么总步数会拖垮 DataLoader？

在标准的 Transformer 训练循环中，前向计算、反向传播、All-Reduce 和优化器更新都是无状态（或固定大小状态）的每步常数复杂度 $O(1)$ 操作，几乎不可能随 `train_steps` 变慢。唯一需要提前规划全局训练轨迹的组件，就是**数据集索引构建器**。

SmolLM3 首次在大规模预训练中启用了 Nanotron 内置的 `nanosets` 加载器（而 SmolLM2 用的是 Megatron-LM 风格的 [`TokenizedBytes`](https://github.com/huggingface/nanotron/blob/7bc9923285a03069ebffe994379a311aceaea546/src/nanotron/data/tokenized_bytes.py#L80)）。`nanosets` 朴素地构建了一个随总步数（样本总数）线性膨胀的巨型内存索引。当总步数跃升至 320 万步级别时：
- 主进程与多 Worker DataLoader 进程共享该庞大索引表，导致**共享内存（`/dev/shm` 与页表）占用剧增**；
- 在 Linux `fork` 模式下，哪怕对 Python 对象引用计数的微小修改也会触发大规模 **Copy-on-Write（CoW）缺页中断**与内存页换出/回收停顿；
- 最终表现为周期性且随步数加剧的 DataLoader 供数卡顿。

**根治措施**：直接移植久经验证的 `TokenizedBytes` 数据加载器（基于扁平二进制文件 `mmap` 偏移读取，内存占用与总步数解耦），48 节点吞吐瞬间恢复平滑。

---

### 2.3 谜团三：文档内顺序读取引发的 Batch 梯度方差爆炸

换上 `TokenizedBytes` 后，吞吐稳了，但 Loss 曲线变得明显毛躁。排查发现，`TokenizedBytes` 虽然做了文档级打乱，却在同一文档内部**按顺序连续切片装入同一个 Batch**。

#### 为什么缺少序列级打乱会让 Loss 曲线长满毛刺？

设一个全局 Batch 包含 $B$ 条序列，单条序列的随机梯度记为 $g_i$（均值 $\mu$，方差 $\sigma^2$）。若序列间独立同分布（i.i.d.），则平均梯度的方差满足经典的 $\frac{1}{B}$ 衰减律：

$$\text{Var}\!\left(\frac{1}{B}\sum_{i=1}^{B} g_i\right) = \frac{\sigma^2}{B}$$

但若序列来自同一篇超长低质量文档（如自动生成的冗长代码、日志或重复表格），序列间存在显著正相关 $\text{Cov}(g_i, g_j) = \rho \sigma^2$（$\rho > 0$），此时 Batch 梯度方差退化为：

$$\text{Var}\!\left(\frac{1}{B}\sum_{i=1}^{B} g_i\right) = \frac{\sigma^2}{B} + \frac{B-1}{B}\rho \sigma^2 \xrightarrow{B \gg 1} \rho \sigma^2$$

**Batch Size 带来的方差平滑红利完全失效！** 即使有效全局 Batch 很大，一旦某个超长低质文件塞满整个 Batch，就会产生接近单样本级别的巨大梯度偏移，直接打出 Loss 尖峰。

**工程权衡（Patch vs Fix）**：
- 方案 A：改造 DataLoader 为在线随机位置读取（风险：随机 I/O 与索引结构可能再次引入内存或吞吐隐患）。
- 方案 B：**离线按 Epoch 分不同随机种子预打乱序列**。由于 24 TB 分词数据已在本地 NVMe 上，本地重洗牌仅耗约 1 小时，零运行时开销且确定性强。团队在集群预留时间倒计时压力下果断选择方案 B，同时也在复盘中警示：**应急打补丁可以救火，但切忌积重难返形成难以维护的补丁山**。

---

### 2.4 谜团四：张量并行（TP=2）同随机种子初始化的对称性退化

前三个基础设施与数据坑全部填平后，第二次启航在前两天一切看似完美——Loss 平滑下降、吞吐稳如直线。但当训练推进至 **1T Token** 时，自动下游评测拉响警报：**参数量 3B、数据更优的 SmolLM3，竟然在同等进度下跑输了 1.7B 的 SmolLM2 历史中间 Checkpoint！**

由于架构与数据改动都做过严密消融，团队在一天内迅速锁定唯一未经单变量对照的组件——**张量并行（Tensor Parallelism, TP=2）**（SmolLM2 单卡训练未开 TP）。通过用 1.7B 模型执行“同配置开 TP vs 关 TP”的严格对照实验，问题立刻复现。

#### 核心修复 Diff

```diff
diff --git a/src/nanotron/trainer.py b/src/nanotron/trainer.py
index 1234567..abcdefg 100644
--- a/src/nanotron/trainer.py
+++ b/src/nanotron/trainer.py
@@ -185,7 +185,10 @@ class DistributedTrainer:
     ):
         # Set random states
-        set_random_seed(self.config.general.seed)
+        # Set different random seed for each TP rank to ensure diversity
+        tp_rank = dist.get_rank(self.parallel_context.tp_pg)
+        set_random_seed(self.config.general.seed + tp_rank)

+
```

{% embed embeds/e39_d3-line-chart.html 450 谜团四：修复 TP Rank 随机种子 Bug 前后，开启 TP 与非 TP 运行的训练损失对比曲线 %}

#### 线性代数深度推导：为什么同种子不会导致 NaN，却让 3B 退化成 1.7B？

以 Megatron 风格张量并行（`TP=2`）中的前馈网络（FFN / SwiGLU）为例。设输入激活矩阵为 $X \in \mathbb{R}^{L \times d}$：
1. **列并行（Column-Parallel）升维投影**：将权重 $W_{\text{up}} \in \mathbb{R}^{d \times 2m}$ 按列切分到 Rank 0 与 Rank 1，得到 $W^{(0)}, W^{(1)} \in \mathbb{R}^{d \times m}$。当两个 Rank 调用相同的 `set_random_seed(seed)` 时，两张卡独立采样出**逐元素完全一致的初始化权重**：
   $$W^{(0)} = W^{(1)} = W$$
   前向输出为完全镜像的两半隐藏状态：
   $$H^{(0)} = \phi(X W^{(0)}) = \phi(X W) = H^{(1)}$$
2. **行并行（Row-Parallel）降维投影**：同理，降维矩阵按行切分得到 $V^{(0)}, V^{(1)} \in \mathbb{R}^{m \times d}$，在相同种子下同样满足 $V^{(0)} = V^{(1)} = V$。经 All-Reduce 求和后的输出为：
   $$Y = H^{(0)} V^{(0)} + H^{(1)} V^{(1)} = 2 \cdot \phi(X W) V$$
3. **反向传播的对称性锁死（Symmetry Locking）**：记损失对输出的梯度为 $G = \frac{\partial \mathcal{L}}{\partial Y}$。由链式法则，两个 TP Rank 上各自算出的权重梯度满足：
   $$\frac{\partial \mathcal{L}}{\partial V^{(0)}} = (H^{(0)})^\top G = (H^{(1)})^\top G = \frac{\partial \mathcal{L}}{\partial V^{(1)}}$$
   $$\frac{\partial \mathcal{L}}{\partial W^{(0)}} = X^\top \!\left[(G (V^{(0)})^\top) \odot \phi'(X W^{(0)})\right] = \frac{\partial \mathcal{L}}{\partial W^{(1)}}$$

**毁灭性的静默后果**：在关闭 Dropout（现代大模型预训练通常关闭 Dropout）且各 Rank 数值累加路径对称的情况下，**两个 TP 分片的权重在整个训练过程中始终保持完全镜像或高度强相关**！原本宽为 $2m$ 的 FFN 和多头注意力 QKV 投影，其**有效独立参数量与特征秩（Effective Rank）直接被腰斩了一半**——模型不会炸 NaN，Loss 也会照常下降，只是你的 3B 模型在数学上等价于一个**花着 3B 算力、却只拥有约半数有效宽度的残血模型**！这完美解释了为何它恰好在 1.7B 水平附近徘徊不前。

修复 `seed + tp_rank` 后，团队用 SmolLM2-1.7B、SmolLM2 风格 3B 与 SmolLM3-3B 做了六项核心下游基准的严格排序验证，曲线彻底回归正常预期：

{% embed embeds/e40_d3-six-line-charts.html 560 修复 TP 种子 Bug 后的六项下游基准消融验证（HellaSwag、MMLU、ARC、PIQA、OpenBookQA、WinoGrande）：SmolLM2 1.7B < SmolLM2 风格 3B < SmolLM3 3B %}

{% details 思考题：如果在存在同种子 TP Bug 的前提下开启了 Dropout，对称性会被打破吗？为什么依然不能接受？ %}

**解析**：如果不同 TP Rank 上的 Dropout Mask 使用不同种子，确实可以在前向引入随机扰动从而微弱地打破完全镜像（$H^{(0)} \neq H^{(1)}$）；但如果整张卡共用同一个 RNG 状态（这正是 `set_random_seed(seed)` 造成的），连 Dropout Mask 都会在两个 TP Rank 上完全一致，对称性根本无法打破！而且即便存在微小浮点舍入误差或异步扰动慢慢打破对称性，模型在前数百亿甚至上千亿 Token 内仍处于严重病态的高度共线性子空间中，白白损失大量早期表征学习效率。正确的分布式随机数设计规范必须严格区分：**数据并行组（DP）内同模型权重必须同种子，张量并行组（TP）和流水线并行组（PP）内不同分片必须按 `(tp_rank, pp_rank)` 偏移赋予独立种子**。

{% enddetails %}

---

## 三、持续监控、Loss Spike 根因诊断与数值稳定性工程

第三次启航之后，长达近一个月的 11T 马拉松进入稳态巡航阶段。能否把模型安全带到终点，取决于两件事：**超越 Loss 曲线的多维可观测性**，以及**面对 Loss Spike 时的冷静诊断与外科手术式干预**。

### 3.1 超越 Loss 曲线的监控体系

SmolLM3 的经验给出了两条铁律：
1. **尽早拉起下游评测 + 锚定参考基线**：TP Bug 期间训练 Loss 曲线“看起来完全正常”，是早期评测对比 SmolLM2 历史中间 Checkpoint 挽救了整个项目。建议在训练早期就按固定 Token 间隔自动评估核心基准，并尽量收集对标开源模型的中间 Checkpoint 作为参照系。
2. **吞吐与硬件双层告警**：将每步吞吐量（SmolLM3 稳态目标 `13,500–14,000 tokens/sec`）与底层硬件指标（GPU 温度、显存占用、SM 利用率）统一汇聚到 Grafana，并配置 Slack 实时告警，第一时间捕捉降频、ECC 报错或网络退化。

---

### 3.2 Grad Norm vs Loss Spike：四类异常的联合波形指纹

正如 Stas Bekman 所说，训练 Loss 曲线宛如心电图。下面这个交互式 Trackio 面板直观展示了可恢复与不可恢复 Loss Spike 的真实走势：

<figure class="book-figure">
<iframe
  src="https://tfrere-loss-experiment.hf.space?project=spike-loss-comparison&metrics=loss&sidebar=hidden&navbar=hidden&smoothing=0&"
  style="width:100%; height:350px; border:0; border-radius:6px;"
  title="Trackio 仪表盘——不同类型 Loss Spike 波形对比"
  loading="lazy">
</iframe>
<figcaption>Trackio 交互式仪表盘：不同类型 Loss Spike 的真实曲线形态对比</figcaption>
</figure>

在实际排障中，**单独看 Loss 往往滞后且信息不足，必须把 Loss、全局梯度范数（Grad Norm）、Attention Logits 最大值与下游评测联立判读**：

| 异常类型 | Loss 波形特征 | Grad Norm 波形特征 | 底层动力学机制 | 标准处置手段 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 瞬态脏数据尖峰（快速恢复）** | 陡然跳升后 1–5 步迅速回落至原轨迹 | **同步或领先 1 步飙升**，被 Gradient Clipping 截断后立即回落 | 单 Batch 内出现极端异常文本（如超长乱码、32+ 重复 *n*-gram）导致交叉熵瞬时爆炸 | 若迅速回落可继续观察；前置加强数据清洗（如 OLMo 2 重复 *n*-gram 过滤）与序列级打乱 |
| **2. 数据–参数共振尖峰（慢速恢复 / PaLM 效应）** | 跳升后回落缓慢，拖尾持续数十至数百步 | 持续高位震荡多步，随后缓慢衰减 | 特定 Batch 与当前参数状态共振，污染了 AdamW 的二阶矩估计 $v_t$ 与一阶动量 $m_t$；由于 $\beta_2$ 惯性，异常动量需约 $\tau \approx \frac{1}{1-\beta_2}$ 步才被指数遗忘 | 回退至尖峰前 Checkpoint，**跳过问题区间**（PaLM 跳过 200–500 个 Batch，Falcon 跳过 1B Token），必要时临时收紧 Gradient Clipping |
| **3. 不可恢复尖峰 / 发散（Softmax 熵坍缩）** | 剧烈暴涨后无法回到原轨迹，进入更差平台甚至直接 `NaN` | 出现**阶梯式抬升、高频锯齿震荡**，往往伴随注意力 Logits 极大值失控增长 | 高学习率叠加深层注意力权重谱范数失控，导致 Softmax 饱和（注意力熵趋近 0）或输出 Logits 漂移，梯度彻底失真 | 仅跳过 Batch 往往很快复发；需**降低学习率**、**补加 QK-Norm**（Marin 团队证实可中途注入修复）或 **Z-loss** |
| **4. 分布式框架静默退化（如 Mystery #4）** | 平滑单调下降，无任何毛刺 | 稳定在常规区间，无尖峰 | 权重初始化对称退化、梯度的跨卡同步丢项或数据重复采样等逻辑 Bug | 仅靠 Loss 无法发现，必须依赖**早期下游评测对比基线中间 Checkpoint**；一经确认通常需**修复后推倒重来** |

---

### 3.3 数值精度深入解析：为什么 FP16 会崩，而 BF16 仍离不开 FP32 累加？

原书提到“尽管如今已无人用 FP16 训练大模型，但 BLOOM 的实战早已证明 FP16 相对 BF16 极不稳定”。要真正驾驭大规模混合精度训练，必须看清三种浮点格式的比特布局与舍入动力学：

| 浮点格式 | 总位宽 | 符号位 | 指数位 (Exponent) | 尾数位 (Mantissa) | 最大正规正数 | 最小正规正数 | 机器精度 $\epsilon_{\text{mach}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP32** | 32 bit | 1 | 8 | 23 | $\approx 3.40 \times 10^{38}$ | $\approx 1.18 \times 10^{-38}$ | $2^{-23} \approx 1.19 \times 10^{-7}$ |
| **FP16** | 16 bit | 1 | **5** | 10 | **$65504$** | **$6.10 \times 10^{-5}$** | $2^{-10} \approx 9.77 \times 10^{-4}$ |
| **BF16** | 16 bit | 1 | **8** | **7** | $\approx 3.40 \times 10^{38}$ | $\approx 1.18 \times 10^{-38}$ | **$2^{-7} \approx 7.81 \times 10^{-3}$** |

从上表可以直接读出两大核心硬件数值陷阱：

1. **FP16 的动态范围死穴（BLOOM 不稳根因）**：FP16 仅有 5 位指数，最大可表示数值仅 $65504$。在深层 Transformer 中，未经约束的注意力打分 $Q K^\top / \sqrt{d_k}$ 或反向传播梯度极易超过 $65504$ 直接溢出为 `Inf`/`NaN`，或者小于 $6.1 \times 10^{-5}$ 下溢归零。即便引入动态 Loss Scaling，在多卡同步与长程训练中依然频发阶跃式不稳定。
2. **BF16 的尾数“吞噬效应”（Swamping）——为何必须用 FP32 主权重与 FP32 累加**：BF16 完美继承了 FP32 的 8 位指数动态范围，彻底消灭了常规溢出；但代价是尾数被砍到了仅剩 **7 位**。对于任意量级为 $|w|$ 的权重，BF16 相邻两个可表示浮点数之间的最小间距（Unit in the Last Place）为：
   $$\text{ulp}_{\text{bf16}}(w) \approx 2^{-7} |w| \approx 7.81 \times 10^{-3} |w|$$
   采用最近偶数舍入时，只要单步参数更新量满足：
   $$|\Delta w| = \left|\eta \cdot \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}\right| < \frac{1}{2}\,\text{ulp}_{\text{bf16}}(w) \approx 2^{-8}|w| \approx 3.9 \times 10^{-3}|w|$$
   **如果直接在 BF16 权重上原地执行 `w -= lr * step`，这次更新会被硬件直接吞噬（四舍五入归零）！** 而在预训练中后期（尤其在学习率退火阶段），典型学习率 $\eta \sim 10^{-4}$ 到 $10^{-5}$，而权重 $|w| \sim 10^{-2}$ 到 $10^{-1}$，单步相对更新量 $|\Delta w|/|w|$ 普遍落在 $10^{-4} \sim 10^{-5}$ 区间，**远低于 BF16 的 $3.9 \times 10^{-3}$ 分辨门槛**。

因此，工业级稳定训练必须严格遵守 **BF16 计算 + FP32 状态累加** 铁律：
- **前向/反向矩阵乘（GEMM）**：在 Tensor Core 上以 BF16 输入、内部 FP32 累加（BF16 MMA Accumulator），兼顾峰值算力与点积精度；
- **Micro-batch 梯度累加与跨卡 All-Reduce**：在 FP32 缓冲区中完成归约，防止长链小梯度求和时的系统性舍入截断；
- **Master Weights 与 AdamW 状态（$m_t, v_t$）**：全程保持 FP32 存储与更新，仅在每步前向开始前将更新后的 FP32 权重截断投影为 BF16 副本。

---

### 3.4 稳定性防线工具箱的数学机理

结合 SmolLM3、OLMo 2、PaLM 与 Marin 的工业界前沿实践，事前加固手段背后的数学原理如下：

1. **Z-loss 正则化（抑制输出 Logits 漂移）**：
   标准交叉熵损失具有平移不变性：将所有词表 logits $z_v$ 同时加上一个大常数 $C$，Softmax 概率分布完全不变，但配分函数 $Z = \sum_{v=1}^{|V|} e^{z_v}$ 会呈指数暴涨并引发 BF16 数值失真。Z-loss 在交叉熵基础上附加惩罚项：
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + c_z \cdot (\log Z)^2 = \mathcal{L}_{\text{CE}} + c_z \left(\log \sum_{v=1}^{|V|} e^{z_v}\right)^2$$
   通常取 $c_z \approx 10^{-4}$。它迫使 $\log Z \approx 0$，在不改变相对概率分布与下游精度的前提下，将所有 logits 锚定在零点附近的安全数值带。
2. **QK-Norm（阻断深层注意力熵坍缩）**：
   在计算点积注意力前，对每个头的 Query 和 Key 施加 RMSNorm：
   $$\tilde{Q} = \text{RMSNorm}(Q), \qquad \tilde{K} = \text{RMSNorm}(K), \qquad A = \text{softmax}\!\left(\frac{\tilde{Q}\tilde{K}^\top}{\sqrt{d_k}}\right)$$
   由于 $\tilde{q}_i, \tilde{k}_j$ 的模长被严格约束，任意位置对的注意力打分 $\frac{\tilde{q}_i^\top \tilde{k}_j}{\sqrt{d_k}}$ 上界被锁定，彻底杜绝注意力权重退化成独热尖峰（熵坍缩）。正因这种结构性稳压作用，Marin 团队甚至在训练中途插入 QK-Norm 成功救活了即将发散的 32B 模型。
3. **Embedding 排除 Weight Decay + 简单正态初始化**：
   Embedding 矩阵更新极其稀疏（每步仅活跃词表中的部分行），施加 Weight Decay 会令低频词向量持续萎缩失真；而 OLMo 2 实证改用简单正态分布 $\mathcal{N}(0, 0.02^2)$ 替代深度缩放初始化，减少了深层残差支路的初始梯度方差不均。

<div markdown="1" class="algorithm">

**工程决策矩阵：何时推倒重来（Fix & Restart）vs 在线纠偏（Fix on the Fly）？**

- **必须推倒重来**：结构性/全局性缺陷导致模型能力上限受损或算力效率永久腰斩（如 SmolLM3 在 1T Token 处的 TP 同种子 Bug：一半参数冗余，继续跑完只会以近 2 倍成本产出 SmolLM2 水平的模型）。
- **优先在线纠偏**：局部偶发性波动或可逆退化（如单个坏数据 Batch 引起的慢恢复 Spike → 回退跳过 200–500 个 Batch；中后期注意力不稳 → 收紧 Grad Clip 或中途注入 QK-Norm；某领域能力落后 → 中期训练阶段响应式注入高质量数据）。

</div>

---

## 四、中期训练（Mid-Training）与长上下文扩展数学原理

现代预训练早已告别“一套数据配比跑到底、一个固定上下文训到底”的粗放模式。无论是 Qwen3（30T 4k 通用 + 5T 高质推理 + 数千亿 32k 长上下文）还是 SmolLM3，都通过**多阶段退火课程（Planned + Reactive）**与**后期渐进扩窗**来榨干算力红利。

### 4.1 SmolLM3 三阶段 11T 数据演进与 WSD 退火预算

{% embed embeds/e41_data-mixture-stages.html 450 SmolLM3 三阶段预训练（Stage 1 基础训练、Stage 2 高质量注入、Stage 3 退火阶段）的 Web、代码与数学数据配比演进 %}

| 训练阶段 | Token 预算 | 上下文长度 | 核心数据策略与代表数据集 | 工程目标 |
| :--- | :---: | :---: | :--- | :--- |
| **Stage 1：基础预训练** | **8T** | 4k | 网页（FineWeb-Edu、DCLM、FineWeb2、FineWeb2-HQ）+ 代码（The Stack v2、StarCoder2）+ 数学（FineMath3+、InfiWebMath3+） | 以高多样性大规模语料建立世界知识、语言建模与多语种底座 |
| **Stage 2：高质量注入** | **2T** | 4k | 引入高过滤门槛的 Stack-Edu、FineMath4+、InfiWebMath4+ 与 MegaMath（含 Qwen Q&A、合成改写与文本-代码交错块） | 在学习率尚处高平台期大幅拉升 STEM、代码与数学推理表征密度 |
| **Stage 3：退火与推理强化** | **1.1T** | 4k | 学习率衰减期进一步上采样高质量代码/数学，引入 OpenMathReasoning、OpenCodeReasoning、OpenMathInstruct（Q&A 换行拼接） | 借助退火期高塑形敏感度，将模型收敛至强推理与高指令跟随先验 |
| **Long-Context 扩窗（两段）** | **50B + 50B** | **32k → 64k** | 沿用 Stage 3 基线配比（天然含约 10% 长文档），进一步上采样数学/代码/推理 Q&A 并加入数十万 ChatML 样本；每阶段重开独立学习率调度 | 低成本激活长程依赖建模，同时保持短上下文精度无损 |

借助下方交互式实验室，你可以直观调节总 Token 预算、WSD 退火占比与全局 Batch Size，观察 SmolLM3 这类过训练（Over-trained）小模型的总步数与各阶段预算分配：

<div class="interactive-lab" data-widget="smol-wsd-calc"></div>

---

### 4.2 为什么长上下文必须留到后期扩展？——二次复杂度交叉点账本

对于隐藏维度为 $d$、序列长度为 $L$、Batch Size 为 $B$ 的标准 Transformer 层，其单层前向 FLOPs 主要由两部分构成：
- **线性投影与 FFN（线性复杂度 $O(L)$）**：Q/K/V/O 投影约 $8 B L d^2$，SwiGLU FFN（若中间宽度约 $3d\sim 4d$）约 $16 B L d^2 \sim 24 B L d^2$，合计约 $24 B L d^2$；
- **自注意力打分与加权求和（二次复杂度 $O(L^2)$）**：$Q K^\top$ 与 $A V$ 合计约 $4 B L^2 d$（因果掩码下实际有效计算减半，但内存访问与理论峰值对比同阶）。

两项算力开销相等的序列长度交叉点为：

$$4 B L^2 d = 24 B L d^2 \implies L_{\text{cross}} = 6 d$$

对于 SmolLM3-3B 这类隐藏维度 $d \approx 2048$ 的模型，$L_{\text{cross}} \approx 12\text{k}$：
- 在 **$L = 4\text{k}$** 时，自注意力仅占总计算量的小部分，集群绝大多数 FLOPs 都高效花在参数矩阵乘（GEMM）上；
- 当拉长到 **$L = 64\text{k}$** 时，$L^2$ 项较 4k 暴涨 $(64/4)^2 = 256$ 倍，单 Token 平均计算量剧增数倍且激活显存爆炸；
- 若直接用 128k 训满 11T Token，成本将不可承受。而采用 **11T @ 4k + 50B @ 32k + 50B @ 64k**（扩窗 Token 不到总训练量的 $1\%$），就能以极小边际算力解锁 64k 训练能力与 128k 推理外推能力。

---

### 4.3 RoPE 基频缩放（ABF）与 YaRN 外推的完整数学原理

长上下文扩展的核心难点在于：**旋转位置编码（RoPE）在训练长度之外会出现相位外推失真**。理解 SmolLM3 为何精确选择了 `4k → 32k (θ=2M) → 64k (θ=5M) → YaRN 128k`，需要直接拆解 RoPE 的频谱方程。

#### 1. RoPE 频谱与波长定义

在 RoPE 中，维度为 $d_{\text{head}}$ 的 Query/Key 向量被两两配对为 $d_{\text{head}}/2$ 个二维子空间。第 $j$ 对维度（$j \in \{0, 1, \dots, d_{\text{head}}/2 - 1\}$）的旋转角频率与对应波长分别为：

$$\theta_j = b^{-2j / d_{\text{head}}}, \qquad \lambda_j = \frac{2\pi}{\theta_j} = 2\pi \, b^{2j / d_{\text{head}}}$$

其中 $b$ 即 **RoPE 基频（Base Frequency，代码中常称 `rope_theta`）**。位置 $m$ 与位置 $n$ 的注意力内积只依赖相对位移 $\Delta = m - n$ 的旋转角 $\Delta \cdot \theta_j$：
- **$j$ 较小（高频维度）**：$\theta_j$ 较大、波长 $\lambda_j$ 很短，负责捕捉**局部近邻 Token 的精细相对位置**（例如算术进位、语法依存、代码括号匹配）。
- **$j$ 较大（低频维度）**：$\theta_j$ 极小、波长 $\lambda_j$ 很长，负责编码**跨越数万 Token 的宏观远程位置关系**。

#### 2. ABF（Adjusted Base Frequency）的频谱权衡：为什么 5M 赢了 10M？

当目标上下文 $L_{\text{target}}$ 远大于初始训练长度 $L_0 = 4\text{k}$ 时，若保持小基频 $b$ 不变，许多中低频维度的波长 $\lambda_j \ll L_{\text{target}}$，长距离相对位移会产生模型从未见过的多周期相位混叠，且 RoPE 固有的远程衰减特性会抑制远端注意力。

**ABF（调整基频）**通过大幅拉高 $b$（SmolLM3 在 32k 阶段调至 $b = 2\text{M}$，在 64k 阶段调至 $b = 5\text{M}$）：
- 对任意 $j > 0$，新波长 $\lambda'_j = 2\pi (b')^{2j/d_{\text{head}}}$ 被显著拉长，确保低频子空间能够平滑覆盖 32k/64k 全窗口而不发生剧烈相位折叠；
- **为什么 $b = 10\text{M}$ 会损伤 GSM8K？** 随着 $b$ 持续增大，除了 $j=0$ 外，几乎所有中高频维度的角速度 $\theta_j = b^{-2j/d_{\text{head}}}$ 都被进一步压扁。相邻几个 Token 之间的旋转角度差 $\Delta \theta_j$ 变得过于微小，**降低了模型对短距离精确相对位置的分辨率**。对于 GSM8K 这类高度依赖短程符号对齐与多步数字追踪的短上下文推理任务，分辨率下降直接导致掉点。**因此 $b = 5\text{M}$ 是 SmolLM3 在 RULER 长程检索与 GSM8K 短程推理之间的 Pareto 最优点**。

#### 3. YaRN（NTK-by-Parts + 温度缩放）为何能稳推至 128k，却在 256k 退化？

要在不付出 128k 训练代价的前提下让 64k 模型推理 128k，SmolLM3 引入了 **YaRN**。相比粗暴的线性位置插值（把所有维度频率统一除以缩放因子 $s = L_{\text{target}}/L_{\text{train}}$，会严重糊掉高频局部位置信息），YaRN 做了两项关键数学修正：

1. **按波长分段的 NTK-by-Parts 频谱插值**：定义训练长度与第 $j$ 维波长之比（即训练期内经历的完整周期数）$r(j) = L_{\text{train}} / \lambda_j$，设上下阈值 $\alpha, \beta$，构造平滑斜坡函数 $\gamma(r) \in [0, 1]$：
   $$\theta^{\text{YaRN}}_j = \big(1 - \gamma(r(j))\big) \frac{\theta_j}{s} + \gamma(r(j)) \, \theta_j$$
   - **高频维度（$r(j) > \beta$，$\gamma = 1$）**：完全不插值，原样保留短程高分辨率；
   - **低频维度（$r(j) < \alpha$，$\gamma = 0$）**：按 $1/s$ 线性缩放，消除长程外推相位越界；
   - **中频过渡带（$\alpha \le r(j) \le \beta$）**：平滑插值过渡，避免频谱断层。
2. **注意力温度缩放（Attention Temperature Scaling）**：当序列长度拉长 $s$ 倍时，参与 Softmax 竞争的 Key 数量暴增，注意力分布熵随之升高、关注点被稀释。YaRN 引入对数补偿因子直接缩放注意力打分：
   $$\text{Attn}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{t \sqrt{d_k}}\right) V, \qquad \sqrt{\frac{1}{t}} = 0.1 \ln(s) + 1$$

**实战边界结论**：虽然 YaRN 理论上支持 $s = 4$ 的四倍外推，但 SmolLM3 实测验证了两条关键规律：
- 同等目标 128k 下，从 **64k 外推（$s=2$）显著优于从 32k 外推（$s=4$）**；
- 强行从 64k 外推至 **256k（$s=4$）时 RULER 分数明显退化**，因此生产环境推荐安全上限为 **128k**。

---

### 4.4 长上下文扩窗中的三个反直觉实证发现

| 维度 | 传统直觉 / 常规做法 | SmolLM3 消融实证结论 | 工程成因解释 |
| :--- | :--- | :--- | :--- |
| **长上下文评测尺子** | 直接用 HELMET 测基座模型 | **放弃 HELMET，改用 RULER** | HELMET 在基座模型上随机种子方差极大（噪声淹没信号，Gao et al. 2025 建议叠 SFT 降方差）；RULER 在基座阶段即提供高信噪比 |
| **长文档强上采样** | 大幅上采样书籍、长文章与合成检索/FIM 文档 | **未超过 Stage 3 基线配比**（基线在 RULER 上已媲美 Llama 3.2 3B 与 Qwen2.5-3B） | ① Stage 3 基线配比天然包含约 **10% 的网页与代码长文档**；② 架构中采用的 **NoPE** 混合位置编码赋予了更强的原生长度泛化能力 |
| **滑动窗口注意力（SWA）** | 扩窗期引入 4k / 8k / 16k 局部窗口省算力 | **在 RULER 上全线弱于全注意力（Full Attention）** | 强长程检索（如大海捞针与跨段多跳聚合）高度依赖全局直连注意力通路 |

---

## 五、预训练马拉松全景总结与基座性能

当 11T 预训练与 64k 扩窗全部画上句号，SmolLM3-3B 交出了一份极具竞争力的基座答卷——在数学、代码、多语言与长上下文维度上稳稳立于 Qwen3 系列模型的 Pareto 前沿：

{% embed embeds/e42_base-model-performance.html 450 基座模型在 HellaSwag、ARC、WinoGrande、CommonsenseQA、MMLU-CF、MMLU Pro CF、PIQA、OpenBookQA、GSM8K、MATH、HumanEval+ 与 MBPP+ 上的综合胜率对比 %}

回望整场马拉松，真正的护城河并非某一条神奇的超参，而是**严密消融体系建立起来的“排障置信度”**：因为每一个架构与数据选择都经过独立验证，当 1T Token 处突发性能落后时，团队才能在 24 小时内精准锁死 TP 随机种子 Bug 而非陷入盲目猜忌。

基座模型只是上半场的终点——下一步，我们将进入同样充满工程暗礁的**后训练（Post-Training）**阶段，把高分基座打造成真正好用的对话助手与编程智能体。

---

### 综合架构与排障自测题

{% details 自测题 1：某 7B 模型在 64 节点上开训第 12 小时出现吞吐量周期性断崖暴跌，但 GPU 温度和 NCCL 延迟正常。请按最小验证成本设计排障步骤。 %}

**参考排障决策树**：
1. **对齐时间轴看系统 I/O**：检查磁盘读延迟（FSx/Lustre/NVMe iowait）与 CPU/内存监控（尤其 `/dev/shm` 与 RSS 走势）。若读延迟与吞吐骤降强相关 → 优先怀疑共享存储缓存驱逐（类 Mystery #1），尝试切本地 NVMe 验证。
2. **单节点最小复现**：若硬件与磁盘延迟均正常，立刻在 **1 个节点**上用完全相同的训练配置（保持 `train_steps` 不变）复现。若单节点依然复现 → 100% 排除跨机网络与坏卡 Straggler。
3. **控制总步数与 DataLoader 隔离**：将 `train_steps` 缩小 100 倍复测（类 Mystery #2）。若短步数下骤降消失或大幅减弱，则直接锁定 DataLoader 的全局索引/共享内存管理缺陷，切换至恒定内存映射（`mmap`）加载器（如 `TokenizedBytes`）或排查 worker CoW 泄漏。

{% enddetails %}

{% details 自测题 2：在训练中后期（学习率已衰减至 3e-5）突然出现一次 Loss Spike，且 10 步后仍未回落到尖峰前轨迹，同时观察到 Grad Norm 在尖峰前 50 步已呈现锯齿状爬升，输出 Logits 最大值逼近 80。应当只回退跳过 Batch 吗？ %}

**参考诊断与处置**：
**不能仅靠跳过 Batch！**
- 尖峰前 50 步 Grad Norm 已持续爬升且输出 Logits 逼近 80，这属于典型的 **Softmax 熵坍缩 / Logits 漂移型不可恢复发散前兆**，而非孤立的脏数据瞬态尖峰。
- 若仅回退跳过 200 个 Batch，参数仍处于高谱范数临界态，很快会在后续正常数据上再次爆发发散。
- **正确处置组合**：① 回退至 Grad Norm 开始爬升前的健康 Checkpoint；② 检查是否开启了 **Z-loss**（如未开启则补充 $c_z \approx 10^{-4}$ 锚定 logits）与 **QK-Norm**（可参考 Marin 实践尝试中途注入或核查注意力温度）；③ 适度下调当前学习率或收紧 Gradient Clipping 阈值，并持续监控最大 Logit 与注意力熵是否回归平稳。

{% enddetails %}

{% details 自测题 3：为什么 SmolLM3 将 RoPE 基频从 4k 时的默认值提升到 64k 时的 5M，但没有进一步提高到 10M？如果强行在 64k 模型上用 YaRN 外推至 256k，哪两类误差会同时恶化？ %}

**参考推导**：
1. **为何停在 5M 而非 10M**：由 $\theta_j = b^{-2j/d_{\text{head}}}$ 可知，拉高基频 $b$ 在拉长低频维度波长以覆盖 64k 窗口的同时，也会压低所有中高频维度的旋转角速度。当 $b$ 增至 10M 时，短距离相邻 Token 间的相位差过于平缓，削弱了模型对精细局部相对位置的分辨能力，从而在需要严密步进符号对齐的短上下文推理任务（如 GSM8K）上出现掉点。5M 是在 RULER 增益与短程任务零损伤之间的最佳平衡点。
2. **256k（$s=4$）外推退化的双重根源**：① **频谱失配累积**：当外推倍率 $s$ 从 2 放大到 4 时，低频维度压缩比例与中频过渡带插值误差显著扩大，偏离了模型在 64k 阶段学到的注意力相位分布；② **注意力分布稀释（Softmax 熵增）**：在 256k 序列中，25 万个无关干扰 Token 与极少数关键检索 Token 竞争 Softmax 归一化分母，单靠全局对数温度系数 $\sqrt{1/t} = 0.1\ln(s)+1$ 已难以完全补偿长程信噪比坍塌，导致 RULER 精准检索能力显著退化。

{% enddetails %}
