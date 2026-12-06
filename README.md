# The Smol Training Playbook（中文双版本）

Hugging Face [The Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) 的中文双版本静态学习站，完整覆盖 SmolLM3 11T Token 预训练、后训练（SFT / APO / GRPO）与 H100 集群基础设施实战经验，并完整保留原版全部 90 个交互式 D3/SVG 图表与 21 张技术架构图。

## 在线阅读

- 交互精学版：https://seanium.github.io/smol-training-playbook-cn/guide/
- 完整译文版：https://seanium.github.io/smol-training-playbook-cn/

## 站点内容

全站共 11 章（双版本共 22 页），逐章覆盖：

- Part 0：总览与训练决策指南针
- Part 1：小规模消融实验、训练框架选型与评测基线
- Part 2：模型架构设计 I（MHA/GQA/MLA、RoPE/NoPE、Document Masking 与 MoE）
- Part 3：模型架构设计 II（Tokenizer、Embedding 绑定、AdamW/Muon、WSD 与 Scaling Laws）
- Part 4：预训练数据策展与 SmolLM3 11T 三阶段退火配方
- Part 5：预训练马拉松、Loss Spike / TP Bug 排障与 Mid-Training 长上下文扩展
- Part 6：后训练 I（评测体系、`/think` 模板、Sequence Packing 与 SFT 消融）
- Part 7：后训练 II（偏好优化 DPO/APO 与在线强化学习 GRPO）
- Part 8：基础设施 I（H100 SM/HBM/Roofline、NVLink/PCIe 与 EFA/NCCL 网络）
- Part 9：基础设施 II（FSx/GDS 存储、集群故障恢复与吞吐优化）
- Part 10：总结复盘与原书完整参考文献索引

## 本地构建

```bash
npm install
npm run build
```

静态输出目录为 `docs/`，可直接通过 GitHub Pages 部署。
