<div class="callout" markdown="1">

**本章学习目标（AI Infra 实战视角）**

如果说上一章聚焦于“单卡算得快、多卡连得快”，那么本章则直面大规模预训练最残酷的工程现实：**如何让 384 张（乃至数千张）GPU 连续数周稳定输出高 Goodput（有效训练吞吐）？** 我们将沿着三条主线展开系统级拆解：

1. **存储拓扑与 I/O 带宽预算**：剖析 PCIe/NVMe 局部性、GPUDirect Storage（GDS）DMA 通路、WekaFS / FSx for Lustre / S3 分层架构，并推导数据加载与异步 Checkpoint 的带宽预算模型。
2. **集群弹性、硬件故障分类与 Young–Daly 最优存档周期**：建立 GPU 硬件故障谱系（Xid 错误、HBM ECC、热降频、NCCL 超时），用数学方法推导集群 Goodput 公式与最优 Checkpoint 间隔 $T_c^*$。
3. **集群吞吐压榨与 3D 并行寻优**：从 $6ND$ 算力缩放、MFU 折损与阿姆达尔定律出发，完整还原 SmolLM3 3B 在 384 张 H100 上敲定 `DP=192, TP=2, PP=1, MBS=3, ZeRO-0` 的系统决策链路。

</div>

## 一、GPU 与存储系统通信：拓扑、GDS 与带宽预算

### 1.1 PCIe 存储拓扑与 GPUDirect Storage（GDS）数据通路

在 AWS P5（8 × H100 80GB）节点中，每张 GPU 在 PCIe 拓扑上均配对挂接一块 3.5 TB 本地 NVMe SSD（`lstopo` 显示经由 15.75 GB/s 的 PCIe Bridge 直连）。传统存储 I/O 与 **GPUDirect Storage（GDS）** 的本质区别，在于数据流是否必须绕行 CPU 主存（Host DRAM）的 Bounce Buffer：

| 传输模式 | 完整数据通路 | 关键开销与瓶颈 | 适用场景 |
| --- | --- | --- | --- |
| **`CPUONLY`** | NVMe / 网络存储 → DMA → Host DRAM（Page Cache / User Buffer） | 仅验证 CPU 侧存储上限，不涉及 GPU | 磁盘裸性能基线、后台异步落盘/上传 |
| **`CPU_GPU`** | 存储 → DMA → Host DRAM（Bounce Buffer）→ 二次 DMA 经 PCIe → GPU HBM | 两次 PCIe 穿越、占用 Host DRAM 带宽与 CPU 周期、IOPS 明显折损 | 未启用 GDS 时的常规 DataLoader / 异步 Checkpoint 读回 |
| **`GPU_DIRECT` (GDS)** | 存储控制器 / NIC → `libcufile` P2P DMA 经 PCIe Switch → GPU HBM | 彻底旁路 CPU Bounce Buffer，需驱动栈（`nvidia-fs` / `cufile.json` / RDMA PeerDirect）全链路就绪 | 多模态大对象流式读取、高吞吐直接加载 Checkpoint |

使用 `gdscheck.py -p` 可核查驱动配置状态：在 SmolLM3 集群中，尽管 `NVMe: Supported` 且 `Mellanox PeerDirect: Enabled`，但并行文件系统（WekaFS、Lustre）与用户态 RDMA（`libcufile_rdma.so`）均处于 `Unsupported / Not Loaded` 状态，且全集群未在 `/etc/cufile.json` 中启用生产级 GDS。因此实测中本地 NVMe 上 `GPU_DIRECT` 会退化回兼容路径（compatibility mode），性能反而低于 `CPUONLY`。

### 1.2 四层存储实测对比与 I/O 块大小权衡

节点上由 `lsblk --fs -M` 与 `df -h` 暴露出四层存储介质，各自承担完全不同的工程职责：

| 挂载点与设备 | 底层架构与容量 | 实测峰值吞吐 | 实测峰值 IOPS | 典型延迟 / 瓶颈特征 | 推荐职责 |
| --- | --- | --- | --- | --- | --- |
| **`/scratch` (`/dev/md0`)** | 8 × 3.5 TB 本地 NVMe SSD 组成 RAID 0（XFS，28 TB） | **26.59 GiB/s**（64 线程，1 MiB） | **337k IOPS**（64 KiB） | 峰值 IOPS 下仅 **190 μs**；节点级临时存储，节点销毁即丢失 | **高频本地 Checkpoint 缓冲**、本地数据缓存 |
| **`/fsx`** | **WekaFS** 并行文件系统（393 TB，因历史迁移沿用 `/fsx` 挂载名） | **4.21 GiB/s**（`CPUONLY`） | **51k IOPS**（`GPU_DIRECT`） | 跨节点共享；兼顾大带宽与元数据高并发 | 跨节点共享预处理数据集、中间产物与代码 |
| **`/admin`** | **Amazon FSx for Lustre**（4.5 TB） | **1.13 GiB/s**（`GPU_DIRECT`） | **17k IOPS**（`CPU_GPU`，为 `/root` 的 24×） | MDS（元数据服务器）与 OSS（对象存储服务器）分离；海量小文件下 MDS 易成瓶颈 | 管理脚本、轻量化共享配置与日志 |
| **`/root` (`/dev/root`)** | Amazon EBS（291 GB，ext4） | **~1.1 GiB/s** | **730 IOPS** | 随机小 I/O 能力极差 | 仅用于 OS 根文件系统与系统镜像 |

执行 `gdsio -f /<disk_path>/gds_test.dat -d 0 -w <n_threads> -s 10G -i <io_size> -x 1 -I 1 -T 10` 扫描线程数与块大小，可得到完整的吞吐量与 IOPS 热力图：

{% embed embeds/e86_gds-interactive-heatmaps.html 520 四层存储系统在不同并发线程数与 I/O 块大小下的 gdsio 基准热力图：直观展示吞吐量（GiB/s）与 IOPS 的剪刀差规律（注：当前集群尚未启用 GDS）。 %}

热力图背后遵循着存储系统的基本恒等式：

$$
\text{Bandwidth} = \text{IOPS} \times S_{\text{IO}}
$$

- **小块随机区（$S_{\text{IO}} = 64\text{ KiB} \sim 256\text{ KiB}$）**：受限于每次 I/O 的队列提交/中断固定延迟，IOPS 在 64 KiB 触顶（`/scratch` 达 337k IOPS，折合 $337{,}000 \times 64\text{ KiB} \approx 20.6\text{ GiB/s}$），尚未完全打满 8 盘 NVMe RAID 0 的 PCIe 聚合带宽。
- **大块顺序区（$S_{\text{IO}} = 1\text{ MiB} \sim 8\text{ MiB}$）**：固定操作开销被大块传输摊薄，在 64 线程、1 MiB 处打满峰值吞吐 **26.59 GiB/s**（对应约 27.2k IOPS）。因此大模型 Checkpoint 顺序落盘应优先选择 **1–8 MiB** 的块读写粒度。

### 1.3 存储带宽预算：数据加载 vs. 异步 Checkpoint 重叠

为什么文本预训练很少被数据加载卡死，却频频被 Checkpoint 拖垮？用带宽预算公式一算便知。

#### (1) 数据加载带宽预算（Data Loading）

设单节点拥有 $N_{\text{gpu}}$ 张卡，单卡训练吞吐为 $\text{TPS}_{\text{gpu}}$（tokens/s），每个 Token 在预分词二进制文件（如 uint16/uint32 mmap）中占 $b_{\text{tok}}$ 字节。则单节点持续读取带宽需求为：

$$
B_{\text{data, node}} = N_{\text{gpu}} \cdot \text{TPS}_{\text{gpu}} \cdot b_{\text{tok}}
$$

以 SmolLM3 3B 在单台 8 卡 H100 节点上运行为例（单卡约 $12{,}000\text{ tokens/s}$，$b_{\text{tok}} = 4\text{ B}$）：

$$
B_{\text{data, node}} = 8 \times 12{,}000 \times 4\text{ B/s} \approx 0.384\text{ MB/s}
$$

即便放大到 48 个节点（384 GPU），全集群顺序读取带宽也仅约 **18.4 MB/s**——对 WekaFS（单节点即可达 4.21 GiB/s）而言几乎可以忽略不计！**真正会打爆并行存储的数据加载陷阱并非顺序带宽，而是海量小文件导致的元数据 IOPS 风暴**（如在 Lustre 上直接打开数百万个独立 `.json`/`.parquet` 文件，导致 MDS 队列锁死）。工程标准解法是将语料预先打包为大尺寸连续二进制分片（shard，单文件 100 MB–1 GB）并通过顺序预取加载。

#### (2) Checkpoint 存储与带宽预算

相比数据加载，Checkpoint 是典型的**突发写入风暴（bursty write storm）**。在标准混合精度 AdamW 训练中（BF16 参数 2 B + FP32 主权重 4 B + FP32 一阶矩 $m$ 4 B + FP32 二阶矩 $v$ 4 B，共 **14 字节/参数**；若额外保存梯度则达 16–18 字节/参数），模型持久化状态总量约为：

$$
S_{\text{ckpt}} \approx 14 \cdot N_{\text{params}} \text{ (Bytes)}
$$

对于 SmolLM3（$N_{\text{params}} = 3 \times 10^9$），单份完整模型 + 优化器状态约 **42 GB**。在 `DP=192, TP=2, ZeRO-0` 布局下，仅需由 1 个 DP 副本（2 张卡，每张卡持有约 21 GB 分片）写出完整权重与优化器状态（注：若各 DP 副本的优化器状态因分布式随机数或 ZeRO 分片而各自保存，则跨节点总写盘量会成倍放大）。

对比不同存储层的**同步写盘阻塞时间**（假设单节点写出 42 GB 完整状态，或在更大模型如 70B 下单节点写出 245 GB 分片）：

| 写入目标 | 单节点实测带宽 | 42 GB（3B）理论写盘耗时 | 245 GB（70B 分片）理论写盘耗时 | 工程结论 |
| --- | --- | --- | --- | --- |
| **`/scratch`（本地 NVMe RAID 0）** | 26.59 GiB/s | **~1.6 s** | **~9.2 s** | 最优第一级持久化落盘目标 |
| **`/fsx`（WekaFS）** | 4.21 GiB/s | **~10.0 s** | **~58.2 s**（多节点并发还受集群总带宽争抢） | 适合跨节点共享，但高并发写易抖动 |
| **`/admin`（FSx Lustre）** | 1.13 GiB/s | **~37.2 s** | **~216.8 s** | 严禁用于高频大体积 Checkpoint |

#### (3) 两级异步 Checkpoint 重叠流水线（Async Checkpointing Overlap）

为了把训练步的停顿时间（stall time $\delta$）压到最低，现代训练框架（如 Nanotron / PyTorch DCP Async）将 Checkpoint 拆解为**可与计算重叠的两级流水线**：

1. **阶段 1（GPU HBM → Host Pinned DRAM，唯一阻塞 GPU 的窗口）**：训练步完成后，通过 `cudaMemcpyAsync` 将模型与优化器张量快照拷贝至锁页主机内存。在 AWS P5 的 PCIe Gen4 x8（实测 14.2 GB/s 单向带宽）上，单卡拷贝 21 GB（`TP=2` 分片）仅需：
   $$t_{\text{D2H}} = \frac{21\text{ GB}}{14.2\text{ GB/s}} \approx 1.48\text{ s}$$
   一旦 D2H 拷贝完成，**GPU 立即解锁并投入下一轮前向/反向计算**！
2. **阶段 2（后台 CPU 线程 → `/scratch` NVMe RAID → S3 异步分片上传）**：独立的后台进程将 Host DRAM 中的快照以 1–8 MiB 大块顺序写入 `/scratch`（耗时 ~1.6 s），再由后台守护进程异步上传至对象存储 S3（带完整性校验与原子 manifest 提交），校验通过后清理历史本地副本，保证本地磁盘仅常驻最新 1 份快照。

{% details 思考与推导：为什么“24 天 × 每 4 小时存一次”会撑爆共享存储，而分级卸载能彻底化解？ %}
**算一笔容量账：**
- 24 天 = 576 小时；每 4 小时保存 1 次 = **144 份** Checkpoint（若按 Nanotron 每 2 小时一次则高达 **288 份**）。
- 即使对于 3B 小模型（每份 ~42 GB），288 份也需要 **12.1 TB**；如果包含中间验证快照或多组消融实验并行，很容易在数周内耗尽 `/fsx` 的 131 TB 剩余共享空间；而对于 70B 模型（每份 ~980 GB），144 份更是高达 **141 TB**，单场训练即可瞬间打爆集群共享盘。
- **工程防线**：采用 `HBM → Pinned RAM → /scratch (仅留最新 1 份) → S3 (持久归档)` 的三级漏斗，并严格禁止在 Slurm 作业脚本末尾残留 `rm -rf $CHECKPOINT_PATH` 类清理命令（StarCoder-15B 的惨痛教训：此类命令在异常中断重排时不触发，却会在正常收尾的最后一刻删光所有成果）。
{% enddetails %}

### 1.4 端到端带宽层级全景

将上一章与本章实测的全部硬件带宽串联在一起，即可看到数据每远离 GPU 一步所付出的数量级代价：

- **GPU 内部 HBM3**：3,000 GB/s（3 TB/s）
- **节点内 GPU 间 NVLink**：786 GB/s（实测） / 900 GB/s（标称双向）
- **节点间点对点网络（EFA）**：~42–50 GB/s
- **本地 NVMe RAID 0 (`/scratch`)**：26.59 GiB/s
- **CPU–GPU PCIe Gen4 x8**：14.2 GB/s
- **网络并行存储 (`/fsx` WekaFS → `/admin` Lustre)**：4.21 GiB/s → 1.13 GiB/s

{% embed embeds/e87_aws-bandwidth-bottleneck.html 450 AWS P5 节点端到端互联与存储带宽层级实测全景：从 GPU 内部 HBM3（3 TB/s）到跨节点网络与共享文件系统（1.1 GiB/s）的逐级衰减 %}

理解这条跨越 3 个数量级的带宽悬崖后，我们就能更清晰地理解后续“弹性容错”与“并行布局”中的所有架构决策：**高频通信留在 NVLink 内，低频同步走 EFA，高频写盘落本地 NVMe，冷归档去 S3，并通过计算-通信重叠掩盖延迟。**

---

## 二、构建弹性训练系统：故障谱系、热降频与 Goodput 数学模型

当训练周期拉长至 4 周（384 张 H100 连续满载运转），硬件故障从“小概率黑天鹅”变成“必然发生的日常事件”。专业基础设施的核心指标不再是单步峰值 MFU，而是长期 **Effective Goodput（有效训练产出率）**。

### 2.1 LLM 集群硬件故障谱系（Failure Taxonomy）

在真实万卡/千卡与数百卡集群中，绝大部分非代码类中断可归入以下五类底层故障，工程团队必须为每一类配置对应的观测指标与自动处置动作：

| 故障类别 | 典型错误信号 / 遥测指标 | 底层物理与系统根因 | 检测手段与处置策略 |
| --- | --- | --- | --- |
| **NVIDIA Xid 硬件异常** | `Xid 31`（MMU 页错误）、`Xid 48`（双比特 ECC 不可纠正错误）、`Xid 63/64`（Row Remapping 耗尽）、`Xid 74`（NVLink 链路错）、`Xid 79`（GPU 掉卡 `Fallen off the bus`）、`Xid 94/95`（Contained/Uncontained ECC） | HBM 颗粒物理损坏、PCIe/NVLink 信号完整性劣化或供电异常 | 内核 `dmesg` + DCGM Exporter 实时采集；`Xid 48/64/74/79/95` 必须立即 `scontrol update State=DRAIN` 隔离节点并换机 |
| **HBM ECC 错误与坏行重映射** | SBE（单比特可纠正错误）突增、DBE（双比特错误）、`Page Retirement / Row Remap` 失败 | HBM3 堆栈高频高热下出现永久性位翻转 | 上线前执行 `dcgmi diag -r 2/3` 验证 `Page Retirement/Row Remap: Pass`；运行期监控 ECC 增长斜率提前预警 |
| **过热/功耗降频（Thermal / Power Throttling）** | `DCGM_FI_DEV_CLOCK_THROTTLE_REASONS != 0`（如 `HW_THERMAL_SLOWDOWN`、`SW_POWER_CAP`） | 机柜液冷/风道不均、导热界面老化或瞬时功耗触及 TDP 墙 | 压测阶段用 `gpu-fryer` + `dcgmi -r 3/4` 剔除热短板节点；运行期 Prometheus + Grafana + Slack 告警，发现持续降频即主动替换 |
| **NCCL / EFA 网络超时与闪断** | `Watchdog caught collective operation timeout`、`NCCL_TIMEOUT`、RDMA QP Retry Exceeded | 交换机光模块劣化、EFA 网卡抖动、路由拥塞或单节点挂死引发全局死锁 | 开启 NCCL 飞行记录器（Flight Recorder）定位首错 Rank；缩短无效等待超时并结合 Slurm `--requeue` 自动拉起 |
| **静默数据损坏（SDC）与性能灰故障** | 无报错退出，但 Loss 突发尖峰（Spike）或步耗时周期性拉长 | ALU/Tensor Core 极低概率计算错误或单卡频率卡死在低档位 | 开跑前全量跑 `gpu-fryer` 矩阵校验；锁定最高 GPU 时钟频率；固定 Slurm 节点预留以便追踪单机历史退化曲线 |

### 2.2 上线前体检（Pre-flight）与全周期可观测性

SmolLM3 团队在开跑前通过两道防线提前拦截了 **2 张隐患 GPU**：

1. **[GPU Fryer](https://github.com/huggingface/gpu-fryer)**：高强度矩阵算力拷机，专门逼出隐藏的过热降频、显存位翻转与性能掉队节点。
2. **[NVIDIA DCGM Diagnostics](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)**：分级覆盖硬件全链路诊断：
   - **`r1`（数秒）**：PCIe/NVLink 连通性、显存分配与带宽快检（适合每次作业启动前作为 Slurm Prolog 自动运行）；
   - **`r2`（< 2 分钟）**：增加基础诊断与定向压力测试（SmolLM3 实测验证了每卡 83.89 GB / 98.4% 显存分配以及 14.26 GB/s GPU→Host PCIe 带宽）；
   - **`r3`（< 30 分钟）**：增加定向功耗测试、NVBandwidth 与显存深压；
   - **`r4`（1–2 小时）**：全量测试含输入电流峰值（EDPp），适合新集群交付验收。

在运行期，SmolLM3 申请了**固定的 48 节点 Slurm 预留（reservation）**，避免作业重启时在健康与隐患节点间随机漂移，并部署 **DCGM → Prometheus → Grafana + Slack Bot** 闭环监控体系。

### 2.3 散热降频的木桶放大效应（Straggler Amplification）

单张 GPU 降频之所以致命，是因为同步数据并行（All-Reduce）与张量并行（All-Gather / Reduce-Scatter）属于**全局屏障同步（Global Barrier）**——所有正常卡必须在集合通信入口干等最慢的那一张卡：

![Grafana 监控面板实时捕捉的 GPU 集群过热降频事件：底部柱状图对应 DCGM_FI_DEV_CLOCK_THROTTLE_REASONS 非零时段。](/assets/images/image_27d1384e-bcac-80b1-9ffb-ec29d0021ccc.png)

在压力测试中，单张过热降频的 GPU 直接令 15–16 节点规模下的跨节点 All-Reduce 有效带宽从 **350 GB/s 暴跌至 100 GB/s**（损失 **71%** 的集群通信效率）：

{% embed embeds/e88_nccl-all-reduce-bandwidth-plot-throttling.html 450 压力测试期间跨节点 All-Reduce 带宽变化曲线：超过 14 节点后带宽从 350 GB/s 骤降至 100 GB/s，根因仅为单张 GPU 触发过热降频导致全局同步阻塞。 %}

<div class="callout" markdown="1">

**工程铁律：识别“灰故障（Gray Failure）”比处理“硬宕机”更重要**

一张彻底掉线（Xid 79）的 GPU 会触发作业立即崩溃并在数分钟内自动换机重启；而一张因散热不良持续降频 30% 的“慢卡”不会触发任何报错，却能让 384 张卡在不知不觉中白白损耗 30%–70% 的算力预算。务必将 `DCGM_FI_DEV_CLOCK_THROTTLE_REASONS` 与单步耗时分位数（p99 vs p50）纳入核心告警！

</div>

### 2.4 数学推导：Goodput 与 Young–Daly 最优 Checkpoint 间隔公式

Checkpoint 间隔 $T_c$ 到底该设 30 分钟、2 小时还是 4 小时？存得太勤，I/O 停顿浪费算力；存得太稀，一旦宕机回滚损失惨重。下面用严格的可靠性工程模型给出最优解。

#### Step 1：集群 MTBF 随节点数线性衰减

假设单节点硬件故障服从泊松过程，单节点失效率为 $\lambda_{\text{node}} = \frac{1}{\text{MTBF}_{\text{node}}}$。对于由 $M$ 个节点组成的同步训练作业（任意 1 个节点故障即导致全局中断），整作业的失效率与平均无故障时间（MTBF）为：

$$
\lambda_{\text{cluster}} = M \cdot \lambda_{\text{node}} \implies \text{MTBF}_{\text{cluster}} = \frac{\text{MTBF}_{\text{node}}}{M}
$$

这意味着当集群从 48 节点扩展到 512 节点（约 10.7×），整作业的 MTBF 会同比例缩短为原来的 $\frac{1}{10.7}$！

#### Step 2：总时间损耗函数与 Young–Daly 最优解

设：
- $T_c$：两次 Checkpoint 之间的有效训练间隔；
- $\delta$：单次 Checkpoint 阻塞训练主循环的同步停顿耗时（Sync 模式为整次写盘耗时，Async 模式仅为一阶段 D2H 拷贝耗时）；
- $R$：故障发生后的平均检测、重排（Slurm `--requeue`）、换机与加载恢复耗时；
- $\text{MTBF}$：整个训练作业的平均无故障时间（假设故障在 $[0, T_c]$ 内均匀出现，则单次故障平均回滚损失的训练进度为 $\frac{T_c}{2}$）。

在单位训练时间内，三项开销占比分别为：
1. **存档停顿开销**：$\frac{\delta}{T_c}$
2. **故障回滚重算开销**：$\frac{T_c / 2}{\text{MTBF}}$
3. **重启与恢复停机开销**：$\frac{R}{\text{MTBF}}$（与 $T_c$ 无关，取决于自动化恢复速度！）

因此，集群**有效训练产出率（Effective Goodput）**可表示为：

$$
\text{Goodput} = \text{MFU}_{\text{steady}} \times \underbrace{\left(1 - \frac{\delta}{T_c} - \frac{T_c}{2 \cdot \text{MTBF}} - \frac{R}{\text{MTBF}}\right)}_{\text{集群可用率 / 有效时间占比 } \eta_{\text{eff}}}
$$

对总损耗 $W(T_c) = \frac{\delta}{T_c} + \frac{T_c}{2 \cdot \text{MTBF}}$ 关于 $T_c$ 求一阶导数并令其为零：

$$
\frac{dW}{dT_c} = -\frac{\delta}{T_c^2} + \frac{1}{2 \cdot \text{MTBF}} = 0 \implies T_c^* = \sqrt{2 \, \delta \, \text{MTBF}}
$$

这正是经典的 **Young–Daly 最优 Checkpoint 周期公式**（考虑高阶项时 Daly 修正为 $T_c^* \approx \sqrt{2 \, \delta \, \text{MTBF}} - \delta$）。将 $T_c^*$ 代回损耗函数，可得存档与回滚合计的最小损耗占比为：

$$
W_{\min} = \sqrt{\frac{2\,\delta}{\text{MTBF}}}
$$

#### Step 3：量化对比——同步 vs. 异步 Checkpoint 与自动化恢复的威力

假设一个 48 节点集群 $\text{MTBF} = 48\text{ h}$（172,800 s），而一个 512 节点千卡集群 $\text{MTBF} = 4.5\text{ h}$（16,200 s），对比三种工程方案：

| 集群规模与方案 | 停顿 $\delta$ | 恢复 $R$ | 最优间隔 $T_c^* = \sqrt{2\delta\,\text{MTBF}}$ | 最小存档+回滚损耗 $W_{\min}$ | 重启损耗 $R/\text{MTBF}$ | 有效时间占比 $\eta_{\text{eff}}$ |
| --- | --- | --- | --- | --- | --- | --- |
| **48 节点 · 同步落盘 + 人工值班重启** | 120 s | 3,600 s（1 h） | 6,440 s（~1.8 h） | 3.73% | 2.08% | **94.2%** |
| **48 节点 · 异步落盘 + Slurm `--requeue`** | 3 s | 300 s（5 min） | 1,018 s（~17 min） | **0.59%** | **0.17%** | **99.2%** |
| **512 节点 · 同步落盘 + 人工值班重启** | 240 s | 3,600 s（1 h） | 2,789 s（~46 min） | 17.2% | 22.2% | **60.6%（灾难级）** |
| **512 节点 · 异步落盘 + 自动换机重排** | 5 s | 300 s（5 min） | 402 s（~6.7 min） | **2.48%** | **1.85%** | **95.7%** |

{% details 工程洞察：为什么 SmolLM3 最终选择 2 小时（Nanotron）/ 4 小时而不是 17 分钟保存一次？ %}
Young–Daly 公式给出了纯算力损耗最小时的理论下界，但在真实生产集群中还有三项隐性约束：
1. **S3 后台上传带宽与对象存储成本**：如果每 17 分钟产生一份 42 GB 快照并全量推送至 S3，不仅持续占用节点出网带宽，24 天累计上传量将突破 **85 TB**；
2. **自动化评测（LightEval）吞吐约束**：SmolLM3 每保存一个 Checkpoint 都会自动触发集群上的 LightEval 评测作业并上报至 W&B / Trackio，2–4 小时的间隔恰好匹配平滑观测学习曲线的理想时间粒度；
3. **有效时间平坦区**：当异步 $\delta = 3\text{ s}$ 且 $\text{MTBF} = 48\text{ h}$ 时，即使将 $T_c$ 放宽至 2 小时（7,200 s），总损耗仅从 0.59% 微增至 $\frac{3}{7200} + \frac{7200}{345600} \approx 2.1\%$，依然保持极高的 $\eta_{\text{eff}} \approx 97.7\%$，从而在算力效率、存储预算与评测频率之间取得最佳平衡。
{% enddetails %}

---

## 三、集群吞吐压榨：GPU 规划、阿姆达尔定律与 3D 并行寻优

### 3.1 算力预算与 MFU 真实折损核算

对于稠密解码器 Transformer（参数量 $N$，训练总 Token 数 $D$），单 Token 前向传播约消耗 $2N$ FLOPs（每个参数一次乘加），反向传播计算激活梯度与权重梯度约消耗 $4N$ FLOPs，合计标准近似为：

$$
C \approx 6 N D
$$

代入 SmolLM3 规格（$N = 3 \times 10^9$，$D = 11 \times 10^{12}$）：

$$
C = 6 \times (3 \times 10^9) \times (11 \times 10^{12}) = 1.98 \times 10^{23}\text{ FLOPs}
$$

**关键工程修正：为什么单卡峰值按 720 TFLOP/s 而非 989 TFLOP/s 估算？**
H100 SXM 的 BF16 稠密理论峰值标称为 989 TFLOP/s，但在 700 W TDP 功耗墙下，真实持续矩阵乘算力会因供电与降频特性发生明显折损（Horace He 的功耗降频分析揭示了这一现象）。SmolLM3 团队结合实测与历史经验，取 **720 TFLOP/s** 为基准峰值、**30%** 为 3B 模型的预期 MFU（小模型算术强度偏低且通信占比更高，MFU 普遍低于 70B 大模型的 45%–55%），得出单卡有效吞吐与 4 周（$4 \times 604{,}800 = 2{,}419{,}200\text{ s}$）所需 GPU 数：

$$
\text{Effective Throughput} = 720 \times 10^{12} \times 0.30 = 216\text{ TFLOP/s}
$$

$$
N_{\text{GPU}} = \frac{1.98 \times 10^{23}}{216 \times 10^{12} \times 2{,}419{,}200} \approx 379\text{ GPUs} \longrightarrow \text{锁定 } 384\text{ 张 H100（48 节点）}
$$

取 384（$2^7 \times 3$）不仅为硬件故障重启留出了余量，更在数学上为 $\text{DP} \times \text{TP} \times \text{PP}$ 提供了极其丰富的 2 与 3 的因子组合。

### 3.2 阿姆达尔定律与通信-计算重叠边界

为什么盲目堆叠 GPU 反而可能让 3B 模型越跑越慢？根据**阿姆达尔定律（Amdahl's Law）**，若单步训练中无法与计算重叠的串行通信占比为 $s$，则 $P$ 张卡的加速比存在刚性天花板：

$$
S(P) = \frac{1}{s + \frac{1 - s}{P}} < \frac{1}{s}
$$

{% embed embeds/e89_amdahl-law-gpu-scaling.html 450 分布式 LLM 训练中的 GPU 扩展曲线与阿姆达尔定律：展示不同通信串行占比下，加速比如何迅速逼近理论天花板。 %}

进一步从底层**通信-计算比（Communication-to-Computation Ratio）**推导其物理机制。在纯数据并行（DP）下，Ring All-Reduce 同步全部 $N$ 个参数梯度（设以 BF16 通信，每参数 2 B）时，每张卡的跨节点总通信字节量为：

$$
V_{\text{AR}} = 2 \cdot \frac{\text{DP} - 1}{\text{DP}} \cdot (2 N) \approx 4 N \text{ (Bytes)}
$$

设跨节点有效集合通信带宽为 $B_{\text{net}}$，单卡在一次优化器步中处理 $B_{\text{tok, gpu}}$ 个 Token，反向传播计算耗时近似为 $t_{\text{bwd}} \approx \frac{4 N \cdot B_{\text{tok, gpu}}}{F_{\text{eff}}}$。要让梯度 All-Reduce 完全隐藏在反向传播计算中（$t_{\text{comm}} \le t_{\text{bwd}}$），单卡至少需承担的 Token 数为：

$$
\frac{4 N}{B_{\text{net}}} \le \frac{4 N \cdot B_{\text{tok, gpu}}}{F_{\text{eff}}} \implies B_{\text{tok, gpu}} \ge \frac{F_{\text{eff}}}{B_{\text{net}}}
$$

注意参数量 $N$ 在不等式两侧竟恰好消去！代入 AWS P5 实测数值（$F_{\text{eff}} \approx 216\text{ TFLOP/s}$，$B_{\text{net}} \approx 42\text{ GB/s}$）：

$$
B_{\text{tok, gpu}} \ge \frac{216 \times 10^{12}}{42 \times 10^{9}} \approx 5{,}143\text{ tokens/GPU}
$$

这在数学上完美解释了 SmolLM3 的**弱扩展（Weak Scaling）设计**：在 384 张卡上维持全局批量约 2M–2.36M Token，使平均每卡处理约 **6k–8k Token**（高于 ~5.1k 的重叠临界值）。如果保持全局 Batch Size 固定（强扩展）继续翻倍 GPU 到 768 张，每卡 Token 数跌至 ~3k，通信将彻底突破计算遮掩窗口并迅速暴露为显著的串行瓶颈！

### 3.3 显存建模与 3D 并行配置三步寻优

遵循 Ultra-Scale Playbook 的三步法，我们完整拆解 SmolLM3 3B 的并行寻优过程：

#### 第一步：单卡显存时间线建模（Memory Fitting）

利用 Nanotron 的 `predict_memory` 工具，可以看到单卡训练 3B 模型在 H100 80 GB 显存上的动态峰值：

{% embed embeds/e90_d3-memory-analysis.html 450 基于 Nanotron predict_memory 工具绘制的单卡 H100（80 GB）显存占用时间线分析：模型权重、优化器状态、梯度与前向激活值的叠加峰值已逼近 80 GB 红线。 %}

定量拆解单卡显存组成（$N = 3\text{B}$，混合精度 AdamW）：
- **静态状态（Static Memory）**：BF16 权重（6 GB）+ BF16/FP32 梯度（6–12 GB）+ FP32 优化器状态（主权重 12 GB + $m$ 12 GB + $v$ 12 GB = 36 GB）≈ **48–54 GB**；
- **动态激活值（Activations）**：在 `SEQLEN=4,096` 与较高 `MBS` 下，加上 PyTorch CUDA 显存分配器碎片与临时通信 Buffer，总占用迅速逼近甚至击穿 **80 GB** 红线。

因此，必须借助至少一种模型/状态切分手段释放单卡显存余量，以换取更大的 `MBS`（提高 Tensor Core 利用率）。

#### 第二步：联合约束方程

系统求解空间由两个硬方程唯一限定：

$$
\begin{cases}
\text{GBS} = \text{DP} \times \text{MBS} \times \text{GRAD\_ACC} \times \text{SEQLEN} \approx 2\text{M tokens} \quad (\text{SEQLEN} = 4{,}096) \\
\text{DP} \times \text{TP} \times \text{PP} = 384 = 2^7 \times 3
\end{cases}
$$

由于 SmolLM3 是稠密模型（无需 EP）且第一阶段长度 4,096（无需 CP），搜索变量收敛为：`DP (+ ZeRO-0/1/3)`、`TP ∈ {1,2,3,4,6,8}`（严格约束在单节点 NVLink 内）、`PP ∈ [1..48]`、`MBS ∈ {2,3,4,5}`、激活重计算与内核优化（CUDA Graphs）。

#### 第三步：维度消融与最终最优配置

通过各跑 5 步并以 **tokens/sec/GPU** 作为唯一黄金指标（记录于 W&B / Trackio），各并行维度的实测取舍如下：

| 候选并行维度 | 显存收益 | 通信与调度代价 | SmolLM3 3B（384 × H100）实测结论 |
| --- | --- | --- | --- |
| **TP（张量并行）** | 按 $1/\text{TP}$ 均匀切分权重、优化器与部分激活 | 每层前向/反向需 2 次 All-Reduce / Reduce-Scatter + All-Gather，极度依赖高带宽 | **采用 `TP = 2`**：锁定节点内 900 GB/s NVLink，静态显存直接减半（~54 GB → ~27 GB），释放空间把 `MBS` 拉到 3 |
| **PP（流水线并行）** | 按 $1/\text{PP}$ 切分模型层数 | 产生流水线气泡占比 $\frac{\text{PP}-1}{m+\text{PP}-1}$（此处 `GRAD_ACC=1` 气泡极大！）且跨节点点对点同步频繁 | **淘汰（`PP = 1`）**：3B 模型层数少、计算短，加之当时缺少 Zero-Bubble 高阶调度，PP 严重拖累吞吐 |
| **ZeRO-1 / ZeRO-3** | 按 $1/\text{DP}$ 切分优化器状态（ZeRO-1）乃至权重/梯度（ZeRO-3） | 在 384 张卡上引入跨节点 EFA 的额外 All-Gather 与 Reduce-Scatter 跳数（且当时 Nanotron 尚未支持 ZeRO-3） | **淘汰（采用 `ZeRO-0`）**：`TP = 2` 已解开显存锁，启用 ZeRO 反而让 EFA 通信开销反噬吞吐 |
| **DP（数据并行）** | 无显存切分 | 仅在反向末尾跨节点做一次梯度 All-Reduce，极易与反向计算重叠 | **采用 `DP = 192`**：最大化数据并行副本数，匹配 48 节点 EFA 网络特征 |

最终落地配置（详见 [`stage1_8T.yaml`](https://github.com/huggingface/smollm/blob/main/text/pretraining/smollm3/stage1_8T.yaml)）：

$$
\text{DP} = 192,\quad \text{TP} = 2,\quad \text{PP} = 1,\quad \text{MBS} = 3,\quad \text{GRAD\_ACC} = 1,\quad \text{ZeRO-0}
$$

$$
\text{GBS} = 192 \times 3 \times 1 \times 4{,}096 = 2{,}359{,}296 \approx 2.3\text{M tokens}
$$

{% details 自测思考题：如果要把这套 384 × H100 集群用于训练 30B（10 倍参数量）模型，并行策略必须如何调整？ %}
1. **单卡静态显存暴涨 10×**：30B 模型静态状态高达 ~480–540 GB，`TP = 2`（仍需 240+ GB）完全装不下，必须先将 **`TP` 拉满至单节点上限 `TP = 8`**（静态显存降至 ~60–68 GB/卡），依然极度吃紧；
2. **启用 `ZeRO-1`（甚至 `ZeRO-2`）分片优化器状态**：在 `DP = 48` 上对优化器状态分片，将单卡优化器显存从 ~45 GB 压缩至 ~1 GB，彻底解放显存；此时由于模型计算量放大 10×，反向传播时间大幅拉长，跨节点 EFA 上的 All-Gather 通信比 3B 模型容易隐藏得多；
3. **权衡 `PP` 与选择性激活重计算（Selective Activation Checkpointing）**：若在长上下文阶段（如 64k）激活值依然爆显存，可引入 **Context Parallelism（CP）**（Ring Attention）与选择性激活重计算，而非贸然在 `GRAD_ACC` 很小时引入高气泡 `PP`。
{% enddetails %}

<div class="callout" markdown="1">

**基础设施篇核心收官清单**

1. **存储分层**：热 Checkpoint 落本地 NVMe RAID 0（`/scratch`，1–8 MiB 块写），通过异步 D2H + 后台线程卸载至 S3，共享语料放并行文件系统（WekaFS）并打包大 Shard 规避小文件 IOPS 陷阱。
2. **故障零盲区**：开跑前 `gpu-fryer` + `dcgmi diag -r 2/3` 剔除病卡；运行期锁定节点预留，用 Prometheus + Grafana + Slack 死盯 `DCGM_FI_DEV_CLOCK_THROTTLE_REASONS` 与 Xid/ECC；用 `SBATCH --requeue` + 自动化 LightEval 把重启与评测成本压至最低。
3. **吞吐寻优有章法**：先算 $6ND$ 与真实 MFU 定卡数，再用弱扩展守住通信-计算重叠红线（$B_{\text{tok, gpu}} \ge F_{\text{eff}} / B_{\text{net}}$），最后按“放进显存 → 凑齐 GBS → 贴合 NVLink/EFA 双层拓扑寻优”三步锁定最优 3D 并行组合。

</div>
