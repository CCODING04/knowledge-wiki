# 01 SSM 基础：从控制理论到离散递推

> 在学 Mamba 之前，咱们先把 SSM 的数学基础打牢。SSM 不是 NLP 社区发明的——它来自控制理论。

---

## 🔍 第一层：鸟瞰 — SSM 是什么？

**一句话总结**：SSM 是一个用"压缩状态"来描述动态系统随时间变化的数学框架。

**为什么重要**：Transformer 存所有历史（KV Cache），复杂度 $O(n^2)$；SSM 只维护固定大小的隐状态，复杂度 $O(n)$。这是 Mamba 能挑战 Transformer 的数学根基。

---

## 📖 第二层：精读

### 2.1 从连续时间开始

想象你在读一本长篇小说。每读一页，你的脑海中都会形成一个"故事梗概"——这就是隐状态 $h(t)$。新读到的内容 $x(t)$ 不断更新这个梗概，你也可以随时根据梗概写出读书心得 $y(t)$。

SSM 用两个方程描述这个过程：

**状态方程**（描述"思维导图"如何更新）：
$$h'(t) = A \cdot h(t) + B \cdot x(t)$$

**输出方程**（描述如何从思维导图生成输出）：
$$y(t) = C \cdot h(t) + D \cdot x(t)$$

> 💡 物理含义：$A$ 控制"旧记忆如何衰减"，$B$ 控制"新信息如何写入"，$C$ 控制"如何从记忆中提取"。

| 符号 | 维度 | 含义 | 直觉 |
|------|------|------|------|
| $x(t) \in \mathbb{R}$ | 标量 | 输入信号 | 当前读到的字 |
| $h(t) \in \mathbb{R}^N$ | N维向量 | 隐状态 | 脑中的故事梗概 |
| $y(t) \in \mathbb{R}$ | 标量 | 输出 | 你写出的摘要 |
| $A \in \mathbb{R}^{N \times N}$ | 矩阵 | 状态转移 | "该忘什么"的旋钮 |
| $B \in \mathbb{R}^{N \times 1}$ | 矩阵 | 输入投影 | "该记什么"的旋钮 |
| $C \in \mathbb{R}^{1 \times N}$ | 矩阵 | 输出映射 | 从脑中提取摘要 |
| $D$ | 标量 | 直接馈通 | 跳过思考直接输出（常省略） |

### 2.2 离散化：从连续信号到 Token 序列

文本不是连续信号——你是一个 Token 一个 Token 地读。所以需要把连续方程离散化。

最常用的方法是**零阶保持（ZOH）**：假设在每个时间步 $\Delta$ 内，输入保持不变。

$$\bar{A} = \exp(\Delta A)$$
$$\bar{B} = (\Delta A)^{-1}(\exp(\Delta A) - I) \cdot \Delta B$$

> 💡 为什么是矩阵指数？因为连续系统的解是 $h(t) = e^{At}h(0) + \int e^{A(t-\tau)}Bx(\tau)d\tau$。离散化就是把这个积分类比到离散时间步。

离散化后得到递推公式：
$$h_t = \bar{A} \cdot h_{t-1} + \bar{B} \cdot x_t$$
$$y_t = C \cdot h_t$$

> 🎯 这就是 SSM 的"心跳"——每个时间步：(a) 通过 $\bar{A}$ 让旧状态衰减，(b) 通过 $\bar{B}$ 融入新输入，(c) 通过 $C$ 读取输出。

### 2.3 两种计算模式

SSM 有两种等价的计算方式：

**递推模式（Recurrent）**：
$$h_t = \bar{A} h_{t-1} + \bar{B} x_t, \quad y_t = C h_t$$
- 串行计算，每步只依赖上一步
- 适合**推理**（一个一个 token 生成）
- 复杂度 $O(n)$

**卷积模式（Convolutional）**：
$$\bar{K} = (C\bar{B}, C\bar{A}\bar{B}, C\bar{A}^2\bar{B}, \ldots)$$
$$y = x * \bar{K}$$
- 可以并行计算整个序列
- 适合**训练**（一次性看到整个序列）
- 利用 FFT 可以做到 $O(n \log n)$

> 💡 这就是 SSM 的"双面性"：训练时用卷积（快），推理时用递推（省内存）。Transformer 只有注意力这一种模式。

### 2.4 LTI（线性时不变）—— 早期 SSM 的核心约束

注意在上面的公式中，$A$、$B$、$C$ 在所有时间步都是**固定的**。这叫线性时不变（LTI）。

**LTI 的好处**：可以用卷积高效训练。

**LTI 的坏处**：对所有输入一视同仁——无法区分"呃"和"营收可观"。

### 2.5 S4：让 SSM 能处理长序列

2021年，Albert Gu 提出了 S4（Structured State Spaces for Sequences），解决了 SSM 的几个实际问题：

1. **结构化矩阵**：$A$ 矩阵太大了（$N \times N$），用对角结构简化
2. **HiPPO 初始化**：用正交多项式初始化 $A$，让模型天然擅长记忆长程依赖
3. **高效卷积**：通过 FFT 实现全局卷积，训练速度快

**S4 的成就**：在长序列基准（LRA）上碾压 Transformer。但……在语言建模上仍然不如 Transformer。

**为什么？** 因为 S4 是 LTI 的——它无法做"选择性注意力"。对所有 token 一视同仁。

### 2.6 SSM 的维度约定

在实际的深度学习模型中：
- 输入 $x$ 的形状：$(B, L, D)$（批次×序列长度×模型维度）
- SSM 对每个通道 $D$ **独立**应用
- 每个通道的隐状态维度为 $N$（通常 $N=16$ 到 $256$）
- 总隐状态维度：$D \times N$（这是 SSM 的"记忆容量"）

---

## 🧠 第三层：批判性思考

**Q1: 为什么 SSM 的推理比 Transformer 快？**
> Transformer 推理时需要维护 KV Cache，大小随序列线性增长（$O(n \cdot d_k)$）。SSM 的隐状态 $h_t$ 大小恒定（$O(N)$），无论序列多长。这就是"固定大小摘要" vs "存所有原文"的区别。

**Q2: 既然卷积训练快，为什么后来 Mamba 放弃了卷积？**
> 因为卷积要求 LTI（参数固定），而 Mamba 的核心创新是让参数随输入变化（选择性机制）。一旦参数变成输入的函数，卷积就不能用了。这是一个关键的 trade-off。

**Q3: S4 在语言上不如 Transformer 的根本原因是什么？**
> 语言是离散的、信息密集的。不是每个 token 都同等重要——"但是"比"呃"重要得多。S4 的 LTI 性质意味着它对所有 token 用相同的变换，无法做内容相关的选择。而 Transformer 的注意力权重天然就是内容相关的。

---

## 🔗 第四层：知识网络

### 纵向（时间线）
- **控制理论（1960s）**：卡尔曼滤波 → SSM 的数学根源
- **S4（2021）**：将 SSM 引入深度学习，解决长序列问题
- **Mamba-1（2023）**：打破 LTI 约束，引入选择性
- **Mamba-2（2024）**：SSD 理论统一 SSM 和注意力
- **Mamba-3（2026）**：推理优化，复数状态，MIMO

### 与已有知识关联
| SSM 概念 | 对应已有知识 |
|----------|-------------|
| 矩阵指数 $\exp(\Delta A)$ | llm-math-foundations Ch04 矩阵运算 |
| 离散化（连续→离散）| llm-math-foundations Ch02 微分方程→差分 |
| 卷积 vs 递推 | 信号处理基础知识 |
| 隐状态 $h_t$ | RNN 的隐藏状态（diy-llm 中的 RNN 介绍）|

---

## 📚 延伸阅读

- S4 论文：[Efficiently Modeling Long Sequences with Structured State Spaces](https://arxiv.org/abs/2111.00396)
- HiPPO 论文：[Recurrent Memory with Optimal Polynomial Projections](https://arxiv.org/abs/2008.07669)
- The Gradient: Mamba Explained — SSM 基础部分写得非常好：https://thegradient.pub/mamba-explained
- IBM: What Are State Space Models：https://www.ibm.com/think/topics/state-space-model
