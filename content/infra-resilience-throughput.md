## GPU 与存储系统通信

<div class="callout" markdown="1">

**核心摘要（TL;DR）：** GPU 与存储系统之间的 I/O 会通过数据加载与 Checkpoint 持久化直接影响训练效率。GPUDirect Storage（GDS）允许数据绕过 CPU 在 GPU 显存与存储设备之间直接传输，从而获得更优性能。即便在我们的集群中尚未启用 GDS，本地 NVMe RAID 阵列（8 × 3.5 TB 组成 RAID 0）依然能提供 **26.59 GiB/s** 带宽与 **337k IOPS**（比网络存储快 **6.3×**），非常适合用于存放 Checkpoint。

</div>

GPU 与存储系统之间的互联常被忽视，但它对训练效率有着举足轻重的影响。在训练过程中，GPU 需要持续从存储系统读取训练数据，并周期性地将模型状态写回存储系统（即 **Checkpointing**）。对于现代大规模训练任务而言，如果未能妥善优化这些 I/O 操作，它们很快就会演变为性能瓶颈。

### 理解存储拓扑

GPU 与存储设备之间的物理连接遵循着与 GPU 互联类似的层级拓扑结构。存储设备通过 PCIe 桥接器接入系统，厘清这一拓扑有助于解释实测性能表现与潜在瓶颈。

通过 `lstopo` 查看系统拓扑，我们可以看到 NVMe 固态硬盘是如何接入系统的。在我们的 AWS P5 实例中，每张 GPU 对应配备一块 NVMe SSD：

```text
PCIBridge L#13 (busid=0000:46:01.5 id=1d0f:0200 class=0604(PCIBridge) link=15.75GB/s buses=0000:[54-54] PCIVendor="Amazon.com, Inc.")
PCI L#11 (busid=0000:54:00.0 id=1d0f:cd01 class=0108(NVMExp) link=15.75GB/s PCISlot=87-1 PCIVendor="Amazon.com, Inc." PCIDevice="NVMe SSD Controller")
    Block(Disk) L#9 (Size=3710937500 SectorSize=512 LinuxDeviceID=259:2 Model="Amazon EC2 NVMe Instance Storage" Revision=0 SerialNumber=AWS110C9F44F9A530351) "nvme1n1"
```

一个很自然的问题是：GPU 能否在不经过 CPU 干预的情况下直接访问 NVMe 硬盘？答案是肯定的——通过 **GPUDirect Storage（GDS）** 即可实现。

GPUDirect Storage 属于 NVIDIA [GPUDirect](https://developer.nvidia.com/gpudirect) 技术家族，它在存储系统（本地 NVMe 或远程 NVMe-oF）与 GPU 显存之间建立了一条直接数据通路。借助靠近存储控制器的直接内存访问（DMA）引擎将数据直接搬运进出 GPU 显存，GDS 消除了经由 CPU 中转缓冲区（bounce buffer）的不必要内存拷贝。这不仅能降低 CPU 开销、缩减访问延迟，还能显著提升数据密集型负载（如大规模多模态数据集训练）的 I/O 性能。

要验证系统上是否正确配置了 GPUDirect Storage，可以检查 GDS 配置文件并运行官方诊断工具：

```bash
$ /usr/local/cuda/gds/tools/gdscheck.py -p
 =====================
 DRIVER CONFIGURATION:
 =====================
 NVMe               : Supported   
 NVMeOF             : Unsupported
 SCSI               : Unsupported
 ScaleFlux CSD      : Unsupported
 NVMesh             : Unsupported
 DDN EXAScaler      : Unsupported
 IBM Spectrum Scale : Unsupported
 NFS                : Unsupported
 BeeGFS             : Unsupported
 WekaFS             : Unsupported
 Userspace RDMA     : Unsupported
 --Mellanox PeerDirect : Enabled
 --rdma library        : Not Loaded (libcufile_rdma.so)
 --rdma devices        : Not configured
 --rdma_device_status  : Up: 0 Down: 0
 =====================
```

其中 `NVMe: Supported` 一行表明，当前 GDS 已配置为支持 NVMe 硬盘，而其余项的 `Unsupported` 标志则说明尚未针对其他存储类型启用 GDS。如果 GDS 未针对你的存储类型完成正确配置，请参考 [NVIDIA GPUDirect Storage 基准测试与配置指南](https://docs.nvidia.com/gpudirect-storage/configuration-guide/index.html) 修改 `/etc/cufile.json` 配置文件。

### 块存储设备

要了解系统上可用的块存储设备，可以运行 `lsblk` 命令：

```text
$ lsblk --fs -M
    NAME        FSTYPE            LABEL                   UUID                                 FSAVAIL FSUSE% MOUNTPOINT
...
    nvme0n1
    └─nvme0n1p1 ext4              cloudimg-rootfs         24ec7991-cb5c-4fab-99e5-52c45690ba30  189.7G    35% /
┌┈▶ nvme1n1     linux_raid_member ip-26-0-164-236:MY_RAID d0795631-71f0-37e5-133b-e748befec126
├┈▶ nvme2n1     linux_raid_member ip-26-0-164-236:MY_RAID d0795631-71f0-37e5-133b-e748befec126
├┈▶ nvme3n1     linux_raid_member ip-26-0-164-236:MY_RAID d0795631-71f0-37e5-133b-e748befec126
├┈▶ nvme8n1     linux_raid_member ip-26-0-164-236:MY_RAID d0795631-71f0-37e5-133b-e748befec126
├┈▶ nvme5n1     linux_raid_member ip-26-0-164-236:MY_RAID d0795631-71f0-37e5-133b-e748befec126
├┈▶ nvme4n1     linux_raid_member ip-26-0-164-236:MY_RAID d0795631-71f0-37e5-133b-e748befec126
├┈▶ nvme6n1     linux_raid_member ip-26-0-164-236:MY_RAID d0795631-71f0-37e5-133b-e748befec126
└┬▶ nvme7n1     linux_raid_member ip-26-0-164-236:MY_RAID d0795631-71f0-37e5-133b-e748befec126
 └┈┈md0         xfs                                       dddb6849-e5b5-4828-9034-96da65da27f0   27.5T     1% /scratch
```

上述输出展示了系统上的块设备层级结构，核心信息如下：

- `nvme0n1p1` 是挂载于 `/` 的根文件系统（Amazon EBS<d-footnote>[Amazon Elastic Block Store (EBS)](https://aws.amazon.com/ebs/) 是专为 Amazon EC2 实例设计的高性能、可扩展块存储服务。</d-footnote>），总容量 291 GB，当前已使用 35%。
- 八块 NVMe 固态硬盘（`nvme1n1` 至 `nvme8n1`）被组建成名为 `MY_RAID` 的 RAID 阵列。
- 该 RAID 阵列以 `/dev/md0` 的形式暴露给操作系统，采用 XFS 文件系统格式化，并挂载在 `/scratch`，提供 28 TB 可用空间（8 × 3.5 TB）。

输出中的箭头（`┈▶`）表示多块 NVMe 设备共同作为同一 RAID 阵列的成员盘，最终合并为单一逻辑设备 `md0`。

### 网络存储

除了本地 NVMe 存储之外，节点还挂载了网络附属存储系统：

```text
$ df -h
Filesystem                                         Size  Used Avail Use% Mounted on
/dev/root                                          291G  101G  190G  35% /
weka-hopper.hpc.internal.huggingface.tech/default  393T  263T  131T  67% /fsx
10.53.83.155@tcp:/fg7ntbev                         4.5T  2.9T  1.7T  63% /admin
/dev/md0                                            28T  206G   28T   1% /scratch
```

从输出可以看出：

- `/dev/root`（291 GB Amazon EBS）为根文件系统，已使用 35%。
- `/fsx`（393 TB WekaFS）<d-footnote>需要注意的是，在我们的集群中，`/fsx` 实际上底层运行的是 WekaFS 而非 Amazon FSx。当年我们从 FSx 迁移到 WekaFS 时，为了兼容已有路径习惯，保留了原有的挂载点名称。</d-footnote>已使用 67%，剩余 131 TB 可用。
- `/admin`（4.5 TB FSx for Lustre）已使用 63%，剩余 1.7 TB 可用。
- `/dev/md0`（28 TB 本地 NVMe RAID）挂载于 `/scratch`，仅使用了 1%，仍有 28 TB 可用。这就是由 8 × 3.5 TB NVMe 实例存储 SSD 组成的本地 RAID 阵列。

本地 NVMe RAID 阵列（`/scratch`）提供最快的 I/O 性能，而网络文件系统则提供更大的共享存储容量。

<div class="callout" markdown="1">

**存储技术速览**

- **RAID（独立磁盘冗余阵列，Redundant Array of Independent Disks）：** 通过数据条带化（striping）、校验（parity）或镜像（mirroring）将多块硬盘组合在一起，以提升读写性能或可靠性。
- **NVMe（非易失性内存主机控制器接口规范，Non-Volatile Memory Express）：** 专为固态硬盘设计的高性能存储协议，直接通过 PCIe 总线互联，相比 SATA/SAS 具备更高吞吐量与更低延迟。
- **WekaFS：** 面向 AI/ML 负载打造的高性能并行文件系统，可在多节点间提供低延迟访问与高聚合吞吐。
- **FSx for Lustre：** 面向高性能计算（HPC）的并行文件系统，将元数据服务（MDS）与对象数据服务（OSS）分离部署到不同服务器以实现并行访问。它对大文件读写非常高效，但在面对包含海量小文件的元数据密集型 AI/ML 负载时往往力不从心。

</div>

### 存储带宽基准测试

为了摸清各个存储系统的性能特征，我们可以使用 GPUDirect Storage 自带工具对其读写速度进行基准测试。下面是一条用于测试不同参数组合的基准测试命令：

```bash
gdsio -f /<disk_path>/gds_test.dat -d 0 -w <n_threads> -s 10G -i <io_size> -x 1 -I 1 -T 10
```

该基准测试从吞吐量（throughput）、延迟（latency）与 IOPS 三个维度评估存储系统，同时重点考察以下两方面特性：

- **可扩展性（Scalability）：** 性能随线程数与单次 I/O 块大小（I/O size）的变化规律，有助于针对不同访问模式找到最优配置：
  - 较小的 I/O 块大小（64 KiB 至 256 KiB）通常能够最大化 IOPS，但可能无法打满链路带宽。
  - 较大的 I/O 块大小（2 MiB 至 8 MiB）通常能够最大化顺序吞吐量，但会降低 IOPS。
  - 线程数同时影响两项指标：增加并发线程可在触及硬件上限前同步提升总 IOPS 与聚合吞吐量。
- **传输路径效率（Transfer method efficiency）：** 通过对比 `GPU_DIRECT`、`CPU_GPU` 与 `CPUONLY` 三种模式，量化绕过 CPU 内存所带来的收益：
  - **`GPU_DIRECT`**：借助 RDMA / DMA 将数据直接传入 GPU 显存，彻底绕过 CPU（延迟最低、效率最高，小块随机操作下 IOPS 表现最佳）。
  - **`CPU_GPU`**：传统传输路径，数据先读入 CPU 主存，再经 PCIe 拷贝至 GPU（引入 CPU 开销与主存带宽竞争，拉低有效 IOPS）。
  - **`CPUONLY`**：不涉及 GPU 的纯 CPU I/O 基线。

<div class="callout" markdown="1">

**什么是 IOPS？**

IOPS（每秒输入/输出操作数）衡量存储系统每秒能够完成的独立 I/O 请求数量，可依据 `gdsio` 输出按 `ops / total_time` 计算。IOPS 在以下场景尤为关键：

- 采用小块 I/O 的随机访问模式；
- 包含海量小文件或离散数据读取的工作负载；
- 类似数据库的操作，其中单次操作延迟比原始顺序带宽更重要。

更高的 IOPS 意味着存储系统能够更从容地应对高并发、细粒度的数据访问。

</div>

{% embed embeds/e86_gds-interactive-heatmaps.html 520 不同线程数与 I/O 块大小组合下各存储系统的基准测试对比。热力图直观呈现了吞吐量（GiB/s）与 IOPS 的分布规律，揭示了每一层级存储的最优配置。注：当前集群配置尚未启用 GPUDirect Storage（GDS）。 %}

基准测试揭示了四套存储系统之间悬殊的性能差距：

- **`/scratch`（本地 NVMe RAID）** 以 **26.59 GiB/s** 吞吐量和 **337k IOPS** 独占鳌头，吞吐量达到 `/fsx` 的 **6.3×**，IOPS 更是高达 **6.6×**。这套由 8 × 3.5 TB NVMe SSD 构成的本地 RAID 阵列同时拥有最低延迟（峰值 IOPS 下仅 190 μs），且随线程数扩展性极佳，在 64 线程、1 MiB I/O 块大小下达到峰值吞吐量。
- **`/fsx`（WekaFS）** 提供了稳健的网络存储性能——**4.21 GiB/s** 吞吐量与 **51k IOPS**，是需要跨节点共享且对性能有一定要求的数据的最佳归宿。`/fsx` 在 `CPUONLY` 模式下达到最高吞吐（4.21 GiB/s），而在 `GPU_DIRECT` 模式下取得最高 IOPS（51k）。
- **`/admin`（FSx Lustre）** 与 **`/root`（EBS）** 的顺序吞吐量较为接近，均在 **1.1 GiB/s** 左右，但在 IOPS 能力上差异显著。`/admin` 在 `GPU_DIRECT` 模式下达到 1.13 GiB/s 峰值吞吐，在 `CPU_GPU` 模式下取得 17k 峰值 IOPS（是 `/root` 的 **24×**），因而更适合包含大量小 I/O 操作的负载。而 `/root` 极低的 IOPS（仅 730）也印证了它只适合处理大块顺序读写。

需要注意的是，由于当前集群中尚未启用 GPUDirect Storage，因此在本地 NVMe 存储（`/scratch` 与 `/root`）上，`GPU_DIRECT` 模式反而跑输了 `CPUONLY` 传输。一旦正确配置 GDS，预计 `GPU_DIRECT` 在 GPU 直连存储路径上将展现出显著优势，尤其是在高性能 NVMe 阵列上。

纵观所有存储类型，最大吞吐量均出现在 1 MiB I/O 块大小处，而最大 IOPS 则出现在测试的最小块大小（64 KiB）处。这一经典的权衡意味着我们需要根据负载特征在原始带宽（大块 I/O）与操作并发度（小块 I/O）之间做出取舍。对于读写大体积 Checkpoint 文件的机器学习训练任务而言，在 `/scratch` 上使用 1–8 MiB 的 I/O 块大小可获得最优性能。

### 带宽层级总结

至此，你应该已经对整个存储层级以及训练基础设施各组件之间的协同关系建立了全面认知。而我们最希望你记住的核心洞见在于：**识别真正的瓶颈，是区分理论纸上谈兵与实战工程优化的分水岭。**

在基础设施两章中，我们实测了计算栈每一层的真实带宽：单张 GPU 内部的 **HBM3 为 3 TB/s**，节点内 GPU 间的 **NVLink 为 786 GB/s**，CPU–GPU 间的 **PCIe Gen4 x8 为 14.2 GB/s**，跨节点点对点网络为 **42 GB/s**，而存储系统则从 **26.59 GiB/s**（本地 NVMe）一路下降至 **1.1 GiB/s**（共享文件系统）。这些实测数据清晰地指出了训练流水线会在哪里减速，也是冲刺高 MFU（模型浮点算力利用率）的必备前提。

然而，孤立地看原始带宽数值并不能说明全部问题。现代分布式训练系统能够将**计算与通信重叠（overlap computation with communication）**，把通信开销有效隐藏在计算操作背后。即便底层互联带宽偏慢，这种并行掩盖策略依然能极大缓解瓶颈。关于计算与通信重叠以最大化吞吐量的深度策略，请参阅 [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)。

下图将我们全部实测数据浓缩于一张全景视图中，直观展现了随着数据离 GPU 越来越远，可用带宽如何断崖式衰减：

{% embed embeds/e87_aws-bandwidth-bottleneck.html 450 AWS P5 节点端到端互联与存储带宽层级实测全景：从 GPU 内部 HBM3（3 TB/s）到跨节点网络及共享文件系统（1.1 GiB/s）的逐级衰减 %}

既然我们已经掌握了定位软硬件配置瓶颈的方法，接下来就让我们更进一步，看看如何打造一套能够连续稳定运行数月的弹性训练系统。

## 构建弹性训练系统

拥有高速硬件只是搭建稳定可靠的 LLM 训练基础设施的底线要求。要想从训练新手蜕变为工程专家，就必须把目光投向裸机算力之外，重点打磨那些看似不起眼、却决定着整个训练过程是否顺畅、停机时间能否压到最低的关键基础设施环节。

在本节中，我们将把重心从软硬件性能优化转向**生产就绪度（production readiness）**：构建一套足以扛住不可避免的硬件故障、自动化程度高到无需人工全天候盯屏、且在意外发生时能够灵活应对的弹性系统。

### 节点健康监控与替换

拥有足够多的高速 GPU 固然重要，但考虑到 LLM 预训练动辄持续数周甚至数月，而非一两天就能收工，持续追踪 GPU 的长期健康状态就变得至关重要。许多通过了初始基准测试的 GPU，在长时间高负载运行后依然可能出现过热降频（thermal throttling）、显存错误或性能退化。下面我们分享团队应对这一挑战的方法与工具链。

在正式启动 SmolLM3 之前，我们对集群执行了全面的 GPU 诊断。我们运行了内部开发的压测工具 [GPU Fryer](https://github.com/huggingface/gpu-fryer)，用于在高负载下筛查 GPU 的过热降频、显存错误与性能异常；同时运行了业界广泛采用的 [NVIDIA DCGM Diagnostics](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)，通过覆盖计算单元、PCIe 连通性、显存完整性与热稳定性的深度诊断测试，验证 GPU 硬件健康度、监控性能并定位故障或供电异常的根因。这些上线前的“体检”直接帮我们提前揪出了两张存在隐患的故障 GPU，避免了它们在正式训练中途引发事故。

下表列出了 DCGM Diagnostics 各测试等级所覆盖的项目：

| 测试等级 | 耗时 | 核心检测项目 |
| --- | --- | --- |
| r1（短测） | 数秒 | PCIe/NVLink、GPU 显存、显存带宽 |
| r2（中测） | < 2 分钟 | 包含 r1 + 基础诊断、定向压力测试（Targeted Stress） |
| r3（长测） | < 30 分钟 | 包含 r2 + 定向功耗测试（Targeted Power）、NVBandwidth、显存压测 |
| r4（超长测） | 1–2 小时 | 包含 r3 + 输入 EDPp 峰值电流测试（全量测试） |

*资料来源：[NVIDIA DCGM Diagnostics 官方文档](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html#run-levels-and-tests)*

以下是我们在集群节点上执行 `r2` 诊断的一个输出示例：

```text
$ dcgmi diag -r 2 -v -d VERB
Successfully ran diagnostic for group.
+---------------------------+------------------------------------------------+
| Diagnostic | Result |
+===========================+================================================+
| -----  Metadata  ----------+------------------------------------------------ |
| DCGM Version | 3.3.1 |
| Driver Version Detected | 575.57.08 |
| GPU Device IDs Detected | 2330,2330,2330,2330,2330,2330,2330,2330 |
| -----  Deployment  --------+------------------------------------------------ |
| Denylist | Pass |
| NVML Library | Pass |
| CUDA Main Library | Pass |
| Permissions and OS Blocks | Pass |
| Persistence Mode | Pass |
| Environment Variables | Pass |
| Page Retirement/Row Remap | Pass |
| Graphics Processes | Pass |
| Inforom | Pass |

+-----  Integration  -------+------------------------------------------------+
| PCIe | Pass - All |
| Info | GPU 0 GPU to Host bandwidth:  14.26 GB/s, GPU |
| 0 Host to GPU bandwidth:  8.66 GB/s, GPU 0 b |
| idirectional bandwidth: 10.91 GB/s, GPU 0 GPU |
| to Host latency:  2.085 us, GPU 0 Host to GP |
| U latency:  2.484 us, GPU 0 bidirectional lat |
| ency:  3.813 us |

...
+-----  Hardware  ----------+------------------------------------------------+
| GPU Memory | Pass - All |
| Info | GPU 0 Allocated 83892938283 bytes (98.4%) |
| Info | GPU 1 Allocated 83892938283 bytes (98.4%) |
| Info | GPU 2 Allocated 83892938283 bytes (98.4%) |
| Info | GPU 3 Allocated 83892938283 bytes (98.4%) |
| Info | GPU 4 Allocated 83892938283 bytes (98.4%) |
| Info | GPU 5 Allocated 83892938283 bytes (98.4%) |
| Info | GPU 6 Allocated 83892938283 bytes (98.4%) |
| Info | GPU 7 Allocated 83892938283 bytes (98.4%) |

+-----  Stress  ------------+------------------------------------------------+
```

正如我们在[《预训练马拉松》](../training-marathon/)一章所述，SmolLM3 运行在 Slurm 管理的集群上，我们在整个训练周期内申请了一组**固定的 48 节点资源预留（reservation）**。这种配置使我们能够持续追踪同一批物理节点随时间推移的健康状况与性能变化。训练期间，我们**持续监控**所有节点的关键遥测指标，包括 GPU 温度、显存占用、计算利用率以及吞吐量波动。我们通过 [Prometheus](https://prometheus.io/) 采集全部 GPU 的 [DCGM](https://github.com/NVIDIA/DCGM) 指标，并在 [Grafana](https://grafana.com/) 仪表盘中进行实时可视化（关于在 AWS 基础设施上部署 Prometheus 与 Grafana 监控 GPU 的详细步骤，可参考 [awsome-distributed-training 仓库中的配置示例](https://github.com/aws-samples/awsome-distributed-training/tree/3ae961d022399021cc4053c3ba19b182ca6b8dc8/4.validation_and_observability/4.prometheus-grafana)）。一旦任意节点出现可疑异常，Slack 机器人就会立即推送告警，使我们能在故障彻底拖垮整场训练之前主动替换问题硬件。

正是这套多层次防护体系，将难以避免的硬件故障转化为了完全可控的短暂中断。

#### 散热现实检验：当 GPU 降频时

厂商宣传规格总是默认理想散热条件，但现实机房环境要复杂得多。一旦温度超标，GPU 会自动降低时钟频率以自保，即便在设计精良的系统中，其持续算力也往往低于理论峰值。

我们通过监控 DCGM 的 `DCGM_FI_DEV_CLOCK_THROTTLE_REASONS` 指标来捕捉过热降频事件。只要该指标出现非零值，就说明 GPU 正在因过热而自动降频。下面的监控面板展示了降频事件在真实集群中的呈现形态：

![该 Grafana 监控面板展示了我们 GPU 集群中的过热降频事件。底部面板的柱状条清晰标出了 GPU 因温度过高而自动降低时钟频率的时间点。](/assets/images/image_27d1384e-bcac-80b1-9ffb-ec29d0021ccc.png)

过热降频造成的伤害绝不仅限于受影响的那一张卡，而是会沿着分布式同步链路向全集群级联放大。在压力测试中，我们亲眼目睹了单台降频节点如何重创整个集群的集合通信性能：

{% embed embeds/e88_nccl-all-reduce-bandwidth-plot-throttling.html 450 压力测试期间跨节点 All-Reduce 带宽随节点数扩展的变化曲线。14 节点之后的断崖式暴跌（从 350 GB/s 跌至 100 GB/s）是由单张发生过热降频的 GPU 引起的，充分说明一个慢节点就能扼住整个分布式训练流水线的咽喉。 %}

这张图展示了节点规模从 1 扩展到 16 时 All-Reduce 带宽的变化情况。请注意在超过 14 个节点后出现的断崖式暴跌——带宽从 350 GB/s 骤降至 100 GB/s，而我们的预期本应维持在 300 GB/s 以上。这并非网络故障：仅仅是一台发生过热降频的节点变成了木桶短板，迫使所有其他节点在梯度同步阶段原地空等。在分布式训练中，你的整体速度永远取决于最慢的那台节点。

<div class="callout" markdown="1">

**关键教训：** 在投入长期大规模训练之前，务必使用前文提到的压测工具对硬件进行充分拷机，提前暴露散热与供电短板。训练期间持续借助 DCGM 遥测监控温度，并针对真实环境的散热边界做好性能预期。同时建议确认所有 GPU 的时钟频率已锁定在最高性能档位。如果你想深入了解为何 GPU 会因功耗墙约束而无法持续维持标称算力，强烈推荐阅读 Horace He 关于[功耗降频（power throttling）的深度分析](https://www.thonking.ai/p/strangely-matrix-multiplications)。

</div>

### Checkpoint 管理

Checkpoint 是漫长训练过程中的安全网。我们定期保存 Checkpoint 主要出于三个现实原因：故障恢复、通过定期评测监控训练进展，以及向开源社区分享中间权重供学术研究。其中，故障恢复最为核心——一旦训练崩溃，我们希望从最近一次保存的 Checkpoint 立即重启，从而确保最多只损失一个保存周期的算力（例如，每 4 小时保存一次，则立即恢复时最多损失 4 小时进度）。

<div class="callout" markdown="1">

**自动化你的断点续训流程：** 尽可能将恢复流程全自动化。例如在 Slurm 集群上，只需在作业脚本中添加 `SBATCH --requeue`，作业在异常退出后便能自动重新排队并从最新 Checkpoint 续训。这样就避免了苦等值班人员发现故障再手动重启所浪费的宝贵机时。

</div>

在落地断点续训机制时，有两项至关重要的工程细节必须牢记：

- **后台异步保存：** Checkpoint 写入应当在后台执行，尽量避免阻塞主训练循环、拖累训练吞吐量。
- **严控存储空间：** 在长达 24 天的训练中，若每 4 小时保存一次，累计将产生约 144 份 Checkpoint。加上庞大的模型参数与优化器状态，磁盘空间会被迅速吃光。我们的做法是：本地集群存储中始终只保留**最新的一份** Checkpoint，其余历史副本全部卸载至 S3，防止撑爆本地共享存储。

#### 一段惨痛的历史教训

在我们首次开展大规模训练（StarCoder-15B）时，整个过程经历了多次故障重启，原本一直顺风顺水。然而就在训练收官的最后一天，我们惊恐地发现整个 Checkpoint 目录竟被清空了——罪魁祸首是早期吞吐量测试脚本末尾遗留的一行 `rm -rf $CHECKPOINT_PATH`。这行破坏性命令只有在 Slurm 作业正常跑完全程退出时才会被触发，而在之前所有异常重启中恰好都未曾执行到脚本末尾！

万幸的是，我们手里还保留着前一天的备份 Checkpoint，最终只损失了一天的重训时间。这次教训刻骨铭心：绝对不要在生产脚本中残留任何破坏性清理命令；而且应当在 Checkpoint 保存完成后立即触发自动化异地备份，切忌依赖人工介入。

在当前的 Nanotron 训练流水线中，我们每 2 小时在本地保存一次 Checkpoint，随后立即异步上传至 S3，待远端备份校验完成后再删除本地副本。作业重启恢复时，若本地找不到最新 Checkpoint，则自动从 S3 拉取。这套机制既节省了昂贵的本地高速存储空间，又保障了多副本安全性与快速恢复能力。

### 自动化评测

手工跑评测很快就会变成团队的效率黑洞。评测看起来似乎很简单，但一旦需要高频重复执行——为每一次实验运行全部基准测试、汇总分数并绘制曲线——累积下来的人力与时间开销会极其惊人。破局之道只有一个：**从一开始就把评测彻底自动化！**

在 SmolLM3 训练中，我们使用 [LightEval](https://github.com/huggingface/lighteval) 对 Nanotron 产出的 Checkpoint 执行评测。每当集群保存一份新 Checkpoint，就会自动触发一个独立的评测作业，评测结果直接上报至 Weights & Biases 或 [Trackio](https://github.com/gradio-app/trackio)。我们只需打开仪表盘，就能实时观察各项能力曲线的演进。这不仅省下了海量人工成本，还确保了整场训练过程中评测口径的严格一致。

*如果你的训练体系中只来得及自动化一件事，请务必先自动化评测。*

最后，让我们来看看如何优化训练并行布局，将集群吞吐量压榨到极致。

## 优化训练吞吐量

基础设施层面的最后一项关键决策是优化训练并行布局（training layout），即如何将模型与数据合理切分并映射到可用 GPU 上。这首先引出了一个绕不开的现实问题……

### 我们需要多少张 GPU？

在分析了这么多硬件参数与基准数据之后，你最终仍需回答一个最实际的问题：到底应该租用或采购多少张 GPU？

确定恰当的 GPU 规模，本质上是在训练耗时、资金成本与扩展效率之间寻找平衡。下面分享我们采用的估算框架。

**基础规模估算公式：**

$$
\text{GPU 数量} = \frac{\text{所需总计算量（Total FLOPs）}}{\text{单卡有效吞吐量} \times \text{目标训练时长}}
$$

该公式将规划问题拆解为三个核心要素：

- **所需总计算量（Total FLOPs）：** 训练目标模型所需的浮点运算总量（取决于模型参数量、训练 Token 总数与架构设计）；
- **单卡有效吞吐量（Per-GPU throughput）：** 每张 GPU 在真实训练中实际能交付的每秒浮点运算数（注意：切勿直接套用厂商理论峰值！）；
- **目标训练时长（Target training time）：** 团队愿意为完成本轮训练等待的时间窗口。

其中的核心洞见是：你必须基于**真实可达的有效吞吐量**做规划，而不是依赖宣传手册上的理论峰值。这意味着必须引入 **MFU（Model FLOPs Utilization，模型浮点算力利用率）**——即实际训练中发挥出的算力占硬件理论峰值的百分比。

以 SmolLM3 为例，我们的核算过程如下：

- **模型规模：** 3B 参数；
- **训练数据量：** 11T Token；
- **目标训练时长：** 约 4 周；
- **预期 MFU：** 30%（参考同量级模型的历史实验数据）。

首先，利用 Transformer 预训练的标准近似公式——每个 Token 消耗 **$6N$ FLOPs**（其中 $N$ 为模型参数量）——计算所需总计算量：

$$
\text{Total FLOPs} = 6 \times 3 \times 10^9 \text{ params} \times 11 \times 10^{12} \text{ tokens} = 1.98 \times 10^{23} \text{ FLOPs}
$$

结合 30% 的预期 MFU，单卡有效吞吐量为：

$$
\text{有效吞吐量} = 720 \times 10^{12} \text{ FLOPs/s} \times 0.30 = 216 \times 10^{12} \text{ FLOPs/s}
$$

将其代入基础规模估算公式，即可得到所需 GPU 数量：

$$
\text{GPU 数量} = \frac{1.98 \times 10^{23} \text{ FLOPs}}{216 \times 10^{12} \text{ FLOPs/s} \times 4 \text{ 周} \times 604{,}800 \text{ 秒/周}}
$$

$$
= \frac{1.98 \times 10^{23}}{5.23 \times 10^{20}} \approx 379 \text{ 张 GPU}
$$

上述测算指向 375–400 张 H100，最终我们锁定了 **384 张 H100**（48 节点 × 8 卡）。这一数字不仅高度契合我们的多维并行切分策略，还为四周的训练周期预留了一定缓冲余量，以应对节点故障与作业重启等意外情况。

#### 为什么 GPU 越多不一定越快：阿姆达尔定律实战

这里有一条反直觉的工程真相：**盲目增加 GPU 数量，有时反而会让训练变慢。** 这正是[阿姆达尔定律（Amdahl's Law）](https://en.wikipedia.org/wiki/Amdahl%27s_law)在发挥作用。

阿姆达尔定律指出，并行化所能带来的加速比，从根本上受限于工作负载中无法被并行化的串行部分。在 LLM 分布式训练中，这部分“串行开销”主要体现为**通信开销**——即跨 GPU 同步梯度、权重与激活值所消耗的、[无法被完全并行消除的时间](https://acenet-arc.github.io/ACENET_Summer_School_General/05-performance/index.html)。

其数学表达为：

$$
\text{最大加速比} = \frac{1}{\text{串行占比} + \frac{\text{并行占比}}{\text{处理器数量}}}
$$

{% embed embeds/e89_amdahl-law-gpu-scaling.html 450 分布式 LLM 训练中的 GPU 扩展曲线与阿姆达尔定律（Amdahl's Law）：不同通信串行占比下的理论加速比天花板 %}

对于像我们这样的 3B 小模型，如果通信耗时占到每一步训练时间的 10%，那么无论你再堆叠多少张 GPU，理论加速比也永远不可能突破 10×。更糟糕的是，随着 GPU 数量持续增加，通信占比往往还会**不降反升**，原因在于：

- 更多 GPU 意味着更多节点参与 All-Reduce，同步链路更长；
- 跨节点网络延迟与带宽逐渐沦为全局瓶颈；
- 小模型单步计算时间极短，难以把通信开销隐藏在计算背后。

在 SmolLM3 中，我们遵循了**弱扩展（weak scaling）**原则：全局批量大小（Global Batch Size）随 GPU 数量同步扩展，保持平均每张 GPU 承担约 8k Token 的全局负载。这样既将通信与计算之比控制在合理区间，又实现了集群吞吐量的最大化。

### 寻找最优并行配置

拿到了 GPU 资源之后，下一个挑战就是如何配置并行策略以跑出高效率。

我们遵循了 [Ultra-Scale Playbook 中寻找最优训练配置的方法论](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=step_1%3A_fitting_a_training_step_in_memory)<d-footnote>关于各类并行策略（数据并行 DP、张量并行 TP、流水线并行 PP、ZeRO 等）的详尽原理解析，请允许我们再次强烈安利 [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)（此处应有 Bernie Sanders 经典劝读表情包）。</d-footnote>。该方法论将配置寻优拆解为三个依次递进的步骤：首先确保单步训练能装进显存，其次凑出目标全局批量大小，最后再针对最大吞吐量进行精细调优。下面完整还原我们在 SmolLM3 上的落地过程。

#### 第一步：让单步训练装入显存

第一个问题非常直接：SmolLM3 3B 模型能否直接塞进单张 H100 的 80 GB 显存中？为此，我们借助了 [Nanotron 的 `predict_memory` 工具](https://huggingface.co/spaces/nanotron/predict_memory)，它能够精确估算模型参数、优化器状态、梯度以及前向激活值的显存占用曲线。

{% embed embeds/e90_d3-memory-analysis.html 450 基于 Nanotron predict_memory 工具绘制的单卡 H100（80 GB）显存占用时间线分析 %}

分析结果显示，单卡显存占用已逼近 80 GB 红线。这意味着我们必须引入某种能够削减单卡显存足迹的并行策略——无论是张量并行（将单层权重切分到多卡）、流水线并行（将模型按层深度切分到多卡），还是 ZeRO 优化器状态分片（将优化器状态分散存储）。如果不启用其中至少一种策略，我们将无法高效训练，甚至根本无法启动训练。

#### 第二步：达到目标全局批量大小

确认借助并行策略可以放进显存后，接下来需要求解如何凑出约 **200 万 Token** 的目标全局批量大小（Global Batch Size，GBS）。这一约束给出了我们的第一个方程：

$$
\text{GBS} = \text{DP} \times \text{MBS} \times \text{GRAD\_ACC} \times \text{SEQLEN} \approx 2\text{M tokens}
$$

其中各项含义如下：

- **DP（Data Parallelism，数据并行度）：** 数据并行模型副本的数量；
- **MBS（Micro-Batch Size，微批量大小）：** 单卡在单个微步中处理的序列条数（决定单微步 Token 数）；
- **GRAD_ACC（Gradient Accumulation，梯度累积步数）：** 每次优化器参数更新前执行的前向/反向传播次数；
- **SEQLEN（Sequence Length，序列长度）：** 每条样本包含的 Token 数量（第一阶段预训练为 4,096）。

同时，384 张 H100 带来了硬性的硬件拓扑约束：

$$
\text{DP} \times \text{TP} \times \text{PP} = 384 = 2^7 \times 3
$$

其中：

- **TP（Tensor Parallelism，张量并行度）：** 用于在单层内部切分权重矩阵的 GPU 数量；
- **PP（Pipeline Parallelism，流水线并行度）：** 用于沿模型深度划分流水线阶段的 GPU 数量。

以上两个方程共同界定了我们的并行配置搜索空间。

#### 第三步：最大化训练吞吐量

明确约束边界后，我们的目标是在搜索空间内找出能让训练吞吐量最大化的并行组合。搜索空间由硬件互联拓扑与模型架构共同塑造。

如前文所述，我们的硬件平台存在两种截然不同的互联层级：节点内高达 **900 GB/s 的 NVLink**，以及节点间约 **50 GB/s 的 EFA 网络**。这种鲜明的双层带宽差异自然引导我们采用至少两种并行维度的组合，以匹配不同的网络特性。

从模型架构来看，SmolLM3 的结构进一步收敛了可选项：由于它不是混合专家（MoE）模型，因此无需**专家并行（Expert Parallelism，EP）**；同时，第一阶段采用 4,096 的序列长度，也暂不需要**上下文并行（Context Parallelism，CP）**。因此，我们只需聚焦于三个核心并行维度：**数据并行（DP）**、**张量并行（TP）**与**流水线并行（PP）**。

在第二步约束下，我们需要对以下超参数展开扫描：

- **DP 与 ZeRO 变体**（ZeRO-0、ZeRO-1、ZeRO-3）：取值范围 1 至 384，受限于 2 和/或 3 的倍数；
- **TP**（1, 2, 3, 4, 6, 8）：严格限制在单节点内部，以充分榨干 NVLink 的超高带宽；
- **PP**（1..48）：沿深度跨 GPU 切分模型层；
- **MBS**（2, 3, 4, 5）：根据并行策略省出的显存余量，尽可能调大 MBS 以提高 Tensor Core 利用率；
- **激活重计算（Activation checkpointing）**（none、selective、full）：以额外计算换取更低的显存占用与通信开销；
- **算子与内核优化（Kernel optimizations）**：在可用之处启用 CUDA Graphs 与融合优化内核。

虽然完整笛卡尔积组合看似庞大，但一个高效的工程实践是：先针对各个维度独立做快速基准测试，果断淘汰会显著拖垮吞吐量的方案。核心原则在于，并非所有并行策略都生而平等——在特定规模下，某些策略引入的通信开销会远超其显存收益。

在我们的 3B 模型场景下，**流水线并行（PP）**表现欠佳：PP 需要在跨节点边界进行频繁的流水线气泡（pipeline bubble）同步，对于相对较小的 3B 模型而言，其通信开销彻底抵消了潜在收益；加之当时我们尚未集成能够完全消除气泡的高阶流水线调度算法，进一步限制了 PP 的实用性。同理，高于 0 级的 **ZeRO** 引入了大量跨节点 All-Gather 与 Reduce-Scatter 操作，对吞吐量的损伤大于显存节省带来的好处。这些前期探针测试帮我们大幅收窄了搜索空间，得以集中精力评估“数据并行 + 轻量张量并行”的组合。

对于每组候选配置，我们均在集群上运行 5 个迭代步并记录核心目标指标——**单卡每秒处理的 Token 数（tokens/sec/GPU）**，同时借助 Weights & Biases 和 Trackio 统一记录吞吐与配置参数，以便直观对比不同并行方案。

在 Nanotron 上完成系统化的基准扫描后，我们最终敲定了以下配置：

- **DP = 192：** 利用跨节点 EFA 带宽进行数据并行梯度同步，即 192 个独立模型副本并行处理不同批次的数据；
- **TP = 2：** 将张量并行通信严格约束在单节点内部，把每层权重矩阵切分到相邻两张 GPU 上，充分借力 NVLink 高带宽完成前向与反向通信；
- **MBS = 3：** 在显存占用与计算效率之间取得理想平衡——更大的微批量虽能进一步拉高 Tensor Core 利用率，但此时我们已逼近显存上限；
- **ZeRO-0：** 不启用优化器状态分片。尽管 ZeRO-1 或 ZeRO-3 能够削减单卡显存，但在 384 张 GPU 上收集与分散优化器状态带来的通信开销会显著拉低吞吐量。<d-footnote>上述许多并行决策都受到实验当时底层训练库成熟度的影响。例如，当时 Nanotron 尚未支持 ZeRO-3，我们也缺少可消除流水线气泡的高级 PP 调度策略。随着框架不断演进，这些工程权衡可能会发生变化——非常欢迎社区贡献 PR！</d-footnote>

最终，这套配置在 384 张 H100 集群上实现了约 200 万 Token 的目标全局批量大小（$192 \times 3 \times 1 \times 4{,}096 \approx 2.3\text{M}$），同时将训练吞吐量推至最优。完整训练配置可参阅 [`stage1_8T.yaml`](https://github.com/huggingface/smollm/blob/main/text/pretraining/smollm3/stage1_8T.yaml)。

至此，我们的集群基础设施实战之旅告一段落。接下来，让我们退后一步，站在全局视角复盘整本手册的脉络：我们走过了哪些关键节点、收获了哪些核心教训，以及开源大模型的未来将走向何方。
