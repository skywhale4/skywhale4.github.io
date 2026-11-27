---
title: "DeepSeek V4.1 Flash 为什么解耦 prefill 与 decode"
date: 2026-11-02
zhihu: https://zhuanlan.zhihu.com/p/2100647303631718049
---

# DeepSeek V4.1 Flash 为什么解耦 prefill 与 decode

继续学习 DeepSeek-V4.1-Flash 的模型架构！

DeepSeek V4.1 Flash 的 CED 架构让 prefill 的大多数输入 token 只需完整计算前 20 层 causal encoder，while，decode 的每个新输入 token 仍需经过 encoder 和 decoder 共 40 层。前者主要激活约 8B 参数，后者激活约 16B 参数。

因此，长输入的 prefill 计算近乎减半。

### 1 推理的成本与 RL 的效率

强化学习（RL）需要让当前**策略模型**生成回答，或与环境交互，采集轨迹。这个过程称为 rollout。轨迹经过奖励评估，再用于更新策略模型的参数。

在固定预算下，降低轨迹采集成本，可以支持更多任务、更多候选回答，或者更长的交互。

**较低的 rollout 成本能支持更多 RL 探索，是 Flash 这类模型近期能快速进步的一个原因。**

多轮智能体的 rollout 包含多次 prefill 和 decode。**降低 prefill 的计算量是提高 rollout 效率的一个途径。**

附：通常认为 prefill 是计算受限，decode 是带宽受限。

### 2 YOCO：让 prefill 提前结束

YOCO（You Only Cache Once）把网络分成前后两段。前段 self-decoder 处理输入，并从 self-decoder 最终输出生成一份全局 KV；后段 cross-decoder 的所有层共享读取它。前段各层只维护固定大小的状态或有界窗口 KV。

![](/images/2026-11-02-deepseek-v4-1-pd-disaggregation/01.jpg)

后段不再为历史 token 生成各层自己的 KV。**prompt 的绝大部分 token 算完前半段，就可以结束 prefill**；只需让提示的末位置继续经过后半段，得到首个输出 token 的预测。decode 时，每个新输入 token 仍经过前后两段。

### 3 CED：降低计算与存储成本

### 3.1 prefill 少算后半段

CED（Causal Encoder-Decoder）延续了 YOCO 让大多数提示 token 只算前半段的思路。V4.1 Flash 将 40 层网络分为 20 层 encoder 和 20 层 decoder，后段的全局 KV 直接从 encoder 输出生成。

与 YOCO 不同，CED 的 decoder 仍保留各层自己的滑窗注意力（SWA）KV，因此 prefill 还会让提示末尾最多 128 个 token 的 encoder 输出经过 decoder。

![](/images/2026-11-02-deepseek-v4-1-pd-disaggregation/02.jpg)

### 3.2 Sparse 看全局，Sliding Window 看最近

在 V4.1 Flash 中，CSA2（Compressed Sparse Attention 2）将两种注意力结合：

- Sparse Attention 从全局历史中选择少量相关的 KV 条目，获取远处的信息。
- Sliding Window Attention（SWA）关注最近的一段 token，保留局部细节。

![](/images/2026-11-02-deepseek-v4-1-pd-disaggregation/03.jpg)

固定 Top-K 和窗口大小时，**两者的主注意力计算都是线性代价 O(n)**：每个 Query 只处理有限数量的位置，处理 n 个 token 的成本随 n 线性增长。

Indexer 负责筛选：用低维表征对历史条目做轻量评分，再将选中的条目交给主注意力。它对整段序列的全局评分仍有 O(n²) 项，但表征更小，也不做 V 的加权汇总。

### 3.3 跨层共享 KV，减少存储

CSA2 还让多层共享同一份全局 KV。整个语言主干共维护 4 份：encoder 有 3 份供多层共享，decoder 的 20 层共享 1 份。

所有 40 层仍各自维护局部 SWA KV，固定窗口使局部存储有界。**长上下文下，KV 存储的大头是这 4 份全局 KV，总空间随上下文长度按 O(n) 增长**。除了跨层共享，encoder 每 2 个 token 压成 1 个全局条目，再结合 FP4 主 KV 存储，进一步降低每 token 的缓存占用。

沿 sequence 和 layer 等维度，降低 KV Cache 等状态的存储与计算开销，可以压低 rollout 成本，让同样的预算支持更多轨迹采样与训练迭代。这些架构与 infra 层面的优化，最终服务于一个目标：**在有限的算力与时间约束下，尽可能提升模型的智能表现。**

### 4 参考资料

1. [DeepSeek-V4.1-Flash 技术报告](https://arxiv.org/abs/2609.19969)：第 1 节、第 2.2 节 CED、第 2.3 节 CSA2、第 3.2 节缓存管理与 SWA Bounded Replay、第 4.2.1 节模型配置。
2. [You Only Cache Once: Decoder-Decoder Architectures for Language Models](https://arxiv.org/abs/2405.05254)：第 2 节两段架构与推理、第 3 节 gRet/SWA、第 4.1 节 YOCO-3B。
