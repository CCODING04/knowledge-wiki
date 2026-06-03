# 02 Mamba-1：选择性 SSM 的诞生

> Mamba-1（2023.12）解决了一个核心问题：如何让 SSM 像 Transformer 一样，能选择性地关注重要信息？

**论文**：*Mamba: Linear-Time Sequence Modeling with Selective State Spaces*
**作者**：Albert Gu（CMU）& Tri Dao（Princeton）
**链接**：[arxiv:2312.00752](https://arxiv.org/abs/2312.00752) | [官方代码](https://github.com/state-spaces/mamba)

---

## 🔍 第一层：鸟瞰

### 一句话总结
让 SSM 的参数随输入变化，使得模型能"选择性"地记住或遗忘信息，从而在语言建模上首次达到 Transformer 水平。

### 核心贡献（作者自述）
1. **选择性机制**：让 $\Delta, B, C$ 成为输入的函数
2. **硬件感知算法**：定制的 CUDA 内核，绕过卷积限制
3. **简化架构**：去掉注意力和 MLP，用一个统一的 Mamba Block

### 关键数据
- Mamba-3B 在语言建模上匹配 Transformer-6B
- 推理吞吐量提升 **5×**
- 序列长度可以扩展到 **100万**

---

## 📖 第二层：精读

### 2.1 问题：序列建模的本质是压缩

作者提出了一个精彩的观点：**序列建模的核心挑战是如何把上下文压缩成更小的状态**。

| 模型 | 压缩策略 | 结果 |
|------|---------|------|
| Transformer | **不压缩**——存所有历史（KV Cache） | 效果好但效率低 |
| RNN | **压缩**——固定大小隐状态 | 效率高但效果差 |
| SSM (S4) | **压缩**——固定大小隐状态 + 结构化矩阵 | 效率高，长序列好，但语言不行 |

S4 在语言上不行的根本原因：LTI（线性时不变）→ 无法做内容相关的选择。

### 2.2 选择性机制的动机

论文用两个合成任务来说明为什么需要选择性：

**选择性复制（Selective Copying）**：不是在固定位置复制，而是在随机位置挑出需要记住的 token。
- LTI 模型搞不定：因为需要知道**哪些** token 值得记住（内容相关）

**归纳头（Induction Heads）**：看到"A → B"后，在出现"A"时能输出"B"。
- 这是 LLM in-context learning 的核心能力
- 需要**上下文相关**的检索

> 💡 这两个任务的共同点：需要根据**内容**和**上下文**来决定记住什么、忽略什么。LTI 模型做不到。

### 2.3 选择性 SSM（S6）—— 核心创新

Mamba 的做法极其优雅：

**S4（Algorithm 1）**：
```
A : (D, N) ← Parameter      # 固定
B : (D, N) ← Parameter      # 固定
C : (D, N) ← Parameter      # 固定
Δ : (D)    ← τ_Δ(Parameter) # 固定
```

**Mamba（Algorithm 2）**：
```
A : (D, N)        ← Parameter        # 只有 A 是固定参数
B : (B, L, N)     ← s_B(x)           # B 变成了输入的函数！
C : (B, L, N)     ← s_C(x)           # C 变成了输入的函数！
Δ : (B, L, D)     ← τ_Δ(Parameter + s_Δ(x))  # Δ 也变成了输入的函数！
```

> 🎯 **关键变化**：注意维度从 `(D, N)` 变成了 `(B, L, N)`——每个 token 都有自己的 B、C、Δ！

具体的参数化方式：
$$B_t = \text{Linear}_B(x_t)$$
$$C_t = \text{Linear}_C(x_t)$$
$$\Delta_t = \text{softplus}(\text{Linear}_\Delta(x_t))$$

### 2.4 Δ 的直觉：步长即选择性

$\Delta_t$ 是最关键的设计。它控制"当前 token 有多少被融入状态"：

- **大 $\Delta_t$**：重置状态，聚焦当前 token → "这个很重要！"
- **小 $\Delta_t$**：保持状态，忽略当前 token → "这不重要，跳过"

> 💡 这和 RNN 的**门控机制**本质相同！论文 Theorem 1 证明：当 $A=1, B=-1$ 时，选择性 SSM 退化为经典的 RNN 门控 $g_t = \sigma(\text{Linear}(x_t))$，$h_t = (1-g_t)h_{t-1} + g_t x_t$。

### 2.5 硬件感知并行扫描

参数变成输入的函数后，**卷积不能用了**（因为每个位置的内核不同）。这是 Mamba 面临的最大工程挑战。

解法：**硬件感知的并行扫描算法**

1. **核融合（Kernel Fusion）**：把离散化+递推+输出融合成一个 CUDA 内核
2. **SRAM 利用**：不在 HBM（慢显存）中物化完整状态 $(B, L, D, N)$，而是在 SRAM（快缓存）中做递推
3. **并行扫描**：递推虽然串行，但可以用 work-efficient parallel scan 算法并行化
4. **重计算**：不存中间状态，反向传播时重新计算（和 FlashAttention 的思路一致）

> 💡 这就是为什么 Tri Dao（FlashAttention 作者）是这篇论文的联合作者——两者共享了相同的硬件优化哲学。

### 2.6 Mamba Block 架构

论文进一步简化了架构：

```
传统 SSM 架构 (H3):
  [SSM Block] ← 注意力风格
  [MLP Block] ← 标准 MLP
  交替堆叠

Mamba 架构:
  [Mamba Block] ← SSM + 门控融合在一起
  同构堆叠
```

Mamba Block 内部：
1. 输入通过线性投影扩展维度（$D \to E \cdot D$）
2. 一条路径通过选择性 SSM
3. 另一条路径通过 SiLU 激活（门控）
4. 两条路径相乘后通过线性投影压缩回来

> 💡 整个架构**没有注意力、没有 MLP**——只有一个统一的 Mamba Block 重复堆叠。这比 Transformer 的 Attention + MLP 交替更简洁。

### 2.7 实验结果

| 任务 | Mamba 表现 |
|------|-----------|
| 语言建模 | Mamba-3B 匹配 Transformer-6B（2倍大小） |
| 音频生成 | FID 降低超过 50%（相比 SaShiMi） |
| DNA 建模 | 性能随上下文增长，直到 100 万长度 |
| 合成任务 | 选择性复制和归纳头任务完美解决 |
| 推理速度 | 吞吐量比 Transformer 高 5× |

---

## 🧠 第三层：批判性思考

**Q1: Mamba-1 的主要局限是什么？**
> 训练效率。选择性扫描算法虽然比朴素递推快，但比 S4 的卷积模式慢。Mamba-2 专门解决了这个问题。

**Q2: 为什么不让 A 也变成输入的函数？**
> 作者在论文 3.5 节解释：A 最终通过 $\bar{A} = \exp(\Delta \cdot A)$ 与 $\Delta$ 交互。只要 $\Delta$ 是选择性的，$\bar{A}$ 自然也是选择性的。让 A 也选择性会带来类似的性能但增加复杂度。（Mamba-3 后来重新审视了这个问题。）

**Q3: 选择性 SSM 真的能完全替代注意力吗？**
> 不完全能。Mamba-1 在精确检索任务上仍有差距——因为固定大小的压缩状态可能丢失细节。这直接导致了后来混合架构的流行。

---

## 🔗 第四层：知识网络

### 纵向
- **之前**：S4（LTI，长序列好但语言不行）
- **本文**：打破 LTI，引入选择性
- **之后**：Mamba-2（训练加速）→ Mamba-3（推理优化）→ 混合架构

### 与已有知识关联
| Mamba-1 概念 | 对应已有知识 |
|-------------|-------------|
| 门控机制 | RNN 的 LSTM/GRU 门控（类似但更原则化） |
| 矩阵指数 $\exp(\Delta A)$ | llm-math-foundations Ch04 |
| 并行扫描 | FlashAttention 的硬件优化哲学 |
| SiLU 激活 | LLaMA 中使用的 SwiGLU（llm-paper-tutorials/07-llama）|

---

## 📚 延伸阅读

- Mamba-1 论文：https://arxiv.org/abs/2312.00752
- 官方实现：https://github.com/state-spaces/mamba
- The Gradient: Mamba Explained：https://thegradient.pub/mamba-explained
- Maarten Grootendorst: A Visual Guide to Mamba：https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mamba-and-state
- Serrano.Academy YouTube 讲解：https://www.youtube.com/watch?v=g1AqUhP00Do
