---
title: "AI Infra 中的量化：几个基本概念和几种做法"
date: 2026-11-12
zhihu: https://zhuanlan.zhihu.com/p/2104267133400228619
---

# AI Infra 中的量化：几个基本概念和几种做法

看 DeepSeek-V4.1-Flash 的技术报告时，注意到 main KV Cache 用 FP4 做了量化。“量化”这个词挺有意思，在金融和 AI Infra 里都能听到，英文却不是同一个词。金融里的量化交易是 quantitative trading，用数学模型和数据制定交易策略。AI Infra 里的量化是 quantization，用更少的位数存和算。

**本文内容包含 AI 生成。**

### 1 梳理量化涉及到的概念

分成三组：

![](/images/2026-11-12-ai-infra-quantization/01.jpg)

PTQ 全称 Post-Training Quantization，训练后量化。从已有模型出发，确定量化参数，也可以做缩放、旋转和误差补偿。后面第 3—5 节的 SmoothQuant、GPTQ、QuaRot 都属于这条路线。

QAT 全称 Quantization-Aware Training，量化感知训练。在训练中引入量化误差，通过参数更新让模型适应它。第 2 节会讲到的 Jacob 等人的方案，就在训练前向中加入量化再反量化，叫 fake quantization（模拟量化）。

![](/images/2026-11-12-ai-infra-quantization/02.jpg)

“校准”（Calibration）是用一批代表性输入统计激活幅值、特征相关性等信息，为量化选择参数。它只是在观察数据，模型参数不变；QAT 会更新参数去适应误差。

论文里常用 W4A16 这样的写法记位数：W 后面是权重的位数，A 后面是激活的位数。W4A16 就是权重压到 4 位、激活保持 16 位。

### 2 用有限格点表示权重和激活

权重（weight）是训练学出来的参数；激活（activation）是模型处理当前输入时算出来的中间数值，也就是每一层的输入。这两样相乘，就是神经网络的主要计算。一个线性层写成形状是：

![](/images/2026-11-12-ai-infra-quantization/03.jpg)

图里的一行是一个 token 的向量，一列是同一个特征维度在所有 token 上的取值。token 是模型处理文本的最小单位，大致是一个词或词的一部分。这个向量叫 hidden state，它的长度就是 hidden_dimension。

权重和激活都可以量化。W8A8 就是权重和激活各 8 位。KV Cache 是注意力计算时缓存下来的 Key/Value，本质也是激活，可以单独量化。

Jacob 等人 2017 年在 Google 发表了 *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*，目标是在手机等设备上只用整数运算做推理。它采用仿射量化。仿射（affine）就是线性变换再加一个平移，这里的平移由 zero-point 提供：

![](/images/2026-11-12-ai-infra-quantization/04.jpg)

这里用 uint8 的 0—255 共 256 个编码。scale 是相邻格点的实数间隔，zero-point 是实数零对应的整数。round 把连续数值落到最近的格点上，clamp 把越界的值截到端点。信息就是在这一步丢的。

我一开始把 zero-point 当成了层里的 bias。不是一回事：zero-point 是量化参数，作用只是让实数 0 正好落在某个格点上；bias 是训练出来的常数，每个输出通道加一个，Jacob 的方案里用 int32 存，跟格点无关。

对称量化（absmax）更简单：取一组数里最大的绝对值，INT8 下步长 = 最大绝对值 / 127。这一组数共用同一个步长，所以好不好量化，要看组内数值之间的相对大小。对比两组数：

![](/images/2026-11-12-ai-infra-quantization/05.jpg)

第二组里，−60 把步长撑大了 120 倍。三个小值只能落在 −0.47、0、0.47 这三个格点上。这种比同组其他数大得多的少数值，叫 outlier（离群值）。

起作用的不是绝对大小，而是**组内最大值与普通值的比例**。整组数同乘 100，步长也同乘 100，量化结果完全一样。好量化的分布，是一组数大小差不多；难量化的分布，是绝大多数数挤在零附近，少数几个特别大。

LLM 的激活恰好是后一种，而且大值总出现在固定的几个特征维度上。上面“难量化”那组数，就是下图 token_0 那一行：

![](/images/2026-11-12-ai-infra-quantization/06.jpg)

每个 token 里都有这么一个大值，每一行的步长都被撑大。后面几节就是在处理这个矛盾：

- 大值单独算：LLM.int8()，第 3 节
- 大值挪给权重：SmoothQuant，第 3 节
- 大值摊到各维度：QuaRot，第 5 节
- 把组分小：FP4，第 6 节

第 4 节的 GPTQ 换了个角度：不改分布，量化后用其他权重把误差补回来。

### 3 离群特征：绕开，或者转移

两种做法对付的都是第 2 节那一列 −60。

LLM.int8() 出自 Dettmers 等人 2022 年的 *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*，名字就是“给大语言模型用的 int8”。SmoothQuant 出自 Xiao 等人同年的 *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*，Smooth 指把激活里突出的大值“抹平”。

LLM.int8() 选择绕开。它的激活每行一个 scale，权重每列一个 scale，分别对应每个 token 和每个输出维度。（PyTorch 的 nn.Linear 把权重存成 [output_dimension, hidden_dimension]，是论文 W 的转置，所以论文说的“列”在代码里是权重的行。）但 scale 分得再细，离群特征也出现在每一行里，每个 token 的步长照样被撑大。

所以 LLM.int8() 把这一列，连同权重里对应的那一行，拿出来不做量化，用 FP16 算；其余部分用 INT8 算，最后两部分的输出相加。这一步叫混合精度分解。权重没有替激活分担什么，离群值只是没进 INT8。代价是一次矩阵乘拆成了两次，还要先找出离群列。

SmoothQuant 选择转移。权重通常比激活好量化，于是把激活的一部分难度挪给权重：激活的某一列除以一个因子，权重对应的行乘以同一个因子，乘积不变。

![](/images/2026-11-12-ai-infra-quantization/07.jpg)

激活里的大值从 60 降到 6，跟同一行 0.5 左右的普通值只差十来倍，好量化多了；权重从 0.02 变成 0.2，自己变难了一些。因子按校准数据里激活和权重的幅值来选，让两边的难度大致平衡。除得太狠，困难就整个搬到了权重上。

平滑因子可以提前乘进上一层的参数，推理时不用额外计算。之后激活和权重都是普通的 INT8，直接做 INT8 矩阵乘（INT8 GEMM），没有 FP16 分支。

这里有两套不同的 scale，我最初把它们混成了一个：逐特征的平滑因子负责改等价表示，量化 scale 负责把调整后的数值放到格点上。

### 4 一个权重量化后，让其他权重补偿误差

GPTQ 出自 Frantar 等人 2022 年的论文 *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*，即「生成式预训练 Transformer 的准确训练后量化」。名字可以拆成 GPT + Q：GPT 指这类生成式大模型，Q 指 Quantization。从标题就能看出它属于 PTQ。

GPTQ 主要量化权重，激活保持高精度，典型配置是 W4A16。一个输出由多个输入与权重的乘积累加而成，所以一个权重舍入产生的误差，可以通过调整其他权重来补偿。

假设格点间隔为 0.1，两个权重都是 0.44：

![](/images/2026-11-12-ai-infra-quantization/08.jpg)

对 `[1, 1]`，两个权重的误差相加，向上调整第二个权重能减小输出误差；对 `[1, −1]`，误差则相减。这说明补偿方向与输入特征之间的关系有关。

GPTQ 用校准文本收集每一层的输入，统计这些输入之间怎么一起变化，然后量化一部分权重，再用剩下的权重把输出误差补回来。

同样是校准，SmoothQuant 用激活估计幅值，GPTQ 用它们估计特征之间的相关性，确定补偿方向。

### 5 旋转坐标，把大幅值分散到多个特征

QuaRot 出自 Ashkboos 等人 2024 年的 *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs*，名字是 Quantization + Rotation。

SmoothQuant 缩放坐标，QuaRot 则混合坐标。看一个四维示意向量：

![](/images/2026-11-12-ai-infra-quantization/09.jpg)

原始 Hadamard 的元素是 ±1，任意两行互相正交（对应位置相乘再相加，结果为 0）；列也自动跟着正交，但某一行和某一列之间并没有这个关系，这点我一开始搞混了。除以维度数的平方根后得到正交矩阵，上面的平方和不变，能量从一个突出的坐标分散到多个坐标，最大幅值从 100 降到 53。

每个 token 的特征向量右乘同一个 rotation，对应权重左乘 rotationᵀ，两者在乘积中抵消。旋转后的坐标表示改变了，线性层的计算结果保持不变。

QuaRot 的随机化 Hadamard 构造后固定使用。随机正负号翻转配合 Hadamard 混合特征，改善峰值分布；快速加减结构降低了执行成本。

实现上，全局旋转可以融合进权重，让网络直接产生旋转后的激活。前馈网络（FFN）门控之后、down-projection（把维度降回去的那个线性层）之前则插入在线 Hadamard：中间隔着逐元素非线性，SiLU(x·R) 不等于 SiLU(x)·R，旋转穿不过去。

调整后的权重默认再用 GPTQ 量化，激活与 KV Cache 也采用低位表示。

### 6 FP4：一小块数共享一个 scale

INT 量化通常使用等间距格点，FP4 则是 4 位浮点格式的一类名称。MXFP4 和 NVFP4 的元素都采用 E2M1：1 位符号、2 位指数、1 位尾数。指数位让格点在大值处稀疏、小值处密集，这是浮点和整数定点的区别。非负格点只有：

![](/images/2026-11-12-ai-infra-quantization/10.jpg)

每个元素再乘上共享的 scale，才能覆盖实际张量的范围。两种格式的重要差别在共享规则：

![](/images/2026-11-12-ai-infra-quantization/11.jpg)

块越小，一个大值影响到的范围越小；scale 的尾数越多，能选到的缩放越贴合格点。

MXFP4 的 scale 只能取 2 的幂，这里会吃亏。块内最大绝对值是 3.5 时，理想 scale 是 3.5 / 6 ≈ 0.58，实际只能取 0.5 或 1：取 0.5 会把 3.5 截到 3，取 1 则只用到 0—4 这一段，小值全挤在更少的格点上。

标准一维 NVFP4 把 4 位元素和每 16 个元素共享的 8 位 scale 算在一起，平均为 4.5 bit，再加张量级 scale。

从模拟量化到真实低精度训练，计算方式也变了。Jacob 的 QAT 用浮点运算模拟量化误差；NVIDIA 的 NVFP4 预训练论文（*Pretraining Large Language Models with NVFP4*）在多数线性层的前向、反向 GEMM（通用矩阵乘，也就是线性层的主要计算）里使用真实 FP4 输入，同时用高精度保存主权重。

### 7 量化减少了哪些系统成本

把量化放回系统里，收益沿数据流分三层：

- 低位数据驻留显存：容量需求减少
- 低位数据参与读取和传输：搬运字节减少
- 原生低精度矩阵乘：利用硬件低精度吞吐

GPTQ 的生成 kernel（真正在 GPU 上跑的计算程序）读取低位权重，按需反量化后计算，主要减少权重搬运。SmoothQuant 使用 INT8 GEMM，QuaRot 的线性层使用 INT4 GEMM。FP4 GEMM 接收低位浮点输入，用更高精度累加和输出。

FP4 存也不等于 FP4 算。DeepSeek-V4.1-Flash 的 main KV Cache 用 FP4 存储，注意力计算前先反量化，省的是缓存容量和搬运带宽，不是算力；SWA（滑动窗口注意力）那部分的 KV 则保留 FP8。

### 参考材料

- [Jacob 等：纯整数推理与模拟量化训练](https://zhuanlan.zhihu.com/p/Integer-Only-Inference/Integer-Only-Inference-%E4%B8%AD%E8%8B%B1%E6%96%87%E5%AF%B9%E7%85%A7.md) · [原论文](https://arxiv.org/abs/1712.05877)
- [LLM.int8()：向量级量化与混合精度分解](https://zhuanlan.zhihu.com/p/LLM-int8/LLM-int8-%E4%B8%AD%E8%8B%B1%E6%96%87%E5%AF%B9%E7%85%A7.md) · [原论文](https://arxiv.org/abs/2208.07339)
- [SmoothQuant：等价缩放](https://zhuanlan.zhihu.com/p/SmoothQuant/SmoothQuant-%E4%B8%AD%E8%8B%B1%E6%96%87%E5%AF%B9%E7%85%A7.md) · [原论文](https://arxiv.org/abs/2211.10438)
- [GPTQ：层输出重建](https://zhuanlan.zhihu.com/p/GPTQ/GPTQ-%E4%B8%AD%E8%8B%B1%E6%96%87%E5%AF%B9%E7%85%A7.md) · [原论文](https://arxiv.org/abs/2210.17323)
- [QuaRot：旋转后的低位推理](https://zhuanlan.zhihu.com/p/QuaRot/QuaRot-%E4%B8%AD%E8%8B%B1%E6%96%87%E5%AF%B9%E7%85%A7.md) · [原论文](https://arxiv.org/abs/2404.00456)
- [NVFP4 预训练：格式与训练方法](https://zhuanlan.zhihu.com/p/NVFP4-Pretraining/NVFP4-Pretraining-%E4%B8%AD%E8%8B%B1%E6%96%87%E5%AF%B9%E7%85%A7.md) · [原论文](https://arxiv.org/abs/2509.25149)
- [DeepSeek-V4.1-Flash：第 2.4.4 节 FP4 main KV Cache](https://zhuanlan.zhihu.com/LLM/DeepSeek-V4.1-Flash/DeepSeek-V4.1-Flash-%E4%B8%AD%E6%96%87%E5%85%A8%E8%AF%91.md) · [原论文](https://arxiv.org/abs/2609.19969)
