# 04 Mamba-3：推理为王的设计哲学

> Mamba-3（2026.03，ICLR 2026）从"训练效率优先"转向"推理效率优先"——因为 Agent 时代需要的是能持续运行数小时的模型。

**论文**：*Mamba-3: Improved Sequence Modeling using State Space Principles*
**作者**：Aakash Lahoti, Kevin Y. Li, Berlin Chen, Caitlin Wang, Aviv Bick, J. Zico Kolter, Tri Dao, Albert Gu
**链接**：[arxiv:2603.15569](https://arxiv.org/abs/2603.15569) | [官方博客](https://www.together.ai/blog/mamba-3)

---

## 🔍 第一层：鸟瞰

### 一句话总结
三项源于经典控制理论的改进——梯形离散化、复数状态追踪、MIMO——让 Mamba-3 在推理效率不牺牲的前提下，将语言建模性能推向新高度。

### 核心贡献
1. **指数-梯形离散化**：比 Mamba-1/2 的指数-欧拉法更精确，附带隐式卷积效果
2. **复数状态追踪**：修复了 Mamba-2 无法做状态追踪的缺陷，用 RoPE 实现
3. **MIMO**：跨特征维度的信息交互，不增加推理延迟

### 关键数据
- 1.5B 规模下比 Gated DeltaNet 高 **1.8** 个百分点
- 用一半状态大小达到 Mamba-2 级别困惑度
- 解码延迟与 Mamba-2 持平，但 FLOPs 提升最高 **4×**

---

## 📖 第二层：精读

### 4.1 转向推理优先

Mamba-2 的设计哲学是**训练效率优先**：简化状态转移为标量，用矩阵乘法加速训练。

2026 年的 AI 格局发生了变化：
- Agent（Claude Code, Codex）持续运行数小时，生成超长 token 流
- 推理时间计算（test-time compute）成为性能瓶颈
- 模型的成功更取决于推理表现，而非训练速度

Mamba-3 因此转向**推理优先**的设计。

### 4.2 改进一：指数-梯形离散化

#### Mamba-1/2 的问题

Mamba-1/2 使用的是"指数-欧拉"离散化：
$$h_t = e^{\Delta_t A_t} h_{t-1} + \Delta_t B_t x_t$$

论文揭示了：这其实是**欧拉法**（一阶近似）对状态输入积分的近似，局部截断误差为 $O(\Delta_t^2)$。

> 💡 也就是说，Mamba-1/2 用的离散化方法从来没有被严格推导过——它是一个经验性的近似！

#### Mamba-3 的解法：指数-梯形

Mamba-3 提出了一个通用的"指数-调整"离散化框架，推导出新的离散化方法：

**指数-梯形**（二阶精度）：
$$h_t = \underbrace{e^{\Delta_t A_t}}_{\alpha_t} h_{t-1} + \underbrace{(1-\lambda_t)\Delta_t e^{\Delta_t A_t}}_{\beta_t} B_{t-1} x_{t-1} + \underbrace{\lambda_t \Delta_t}_{\gamma_t} B_t x_t$$

其中 $\lambda_t \in [0, 1]$ 是数据相关的混合系数。

> 🎯 **直觉**：不再是只用当前输入（欧拉法），而是用当前和前一个输入的**加权平均**。就像从"只看当前位置"升级为"看着前后两个位置取平均"。

当 $\lambda_t = 1$ 时退化为 Mamba-2（指数-欧拉），当 $\lambda_t = 0.5$ 时是经典梯形法。

#### 隐式卷积

梯形离散化展开后，等价于在状态输入 $B_t x_t$ 上施加一个**数据相关的宽度为 2 的卷积**。

> 💡 这意味着 Mamba-3 不再需要 Mamba-1/2 中 SSM 之前的短因果卷积层——离散化本身就自带了卷积效果！

### 4.3 改进二：复数状态追踪

#### Mamba-2 的状态追踪缺陷

Mamba-2 的状态转移 $\alpha_t \in (0, 1)$ 是实数非负的。这意味着它只能做"衰减"——无法做"旋转"。

一个经典的反例：**奇偶性判断**。给定一串比特，判断其中有奇数个 1 还是偶数个 1。这需要 $h_t$ 在两个状态间交替——本质上是一个旋转操作。

实数非负的 $\alpha_t$ 做不到旋转 → Mamba-2 在这类任务上表现不比随机猜好。

#### Mamba-3 的解法

Mamba-3 把状态转移扩展到**复数域**：
$$a_t = r_t \cdot e^{i\theta_t} \in \mathbb{C}, \quad r_t \in (0,1), \theta_t \in [-\pi, \pi]$$

- $r_t$ 控制衰减幅度（和之前一样）
- $\theta_t$ 控制旋转角度（**全新能力**）

> 🎯 复数乘法 $r_t e^{i\theta_t}$ = 在复平面上旋转 $\theta_t$ 角度并缩放 $r_t$ 倍。

#### 与 RoPE 的巧妙联系

论文证明：复数状态转移等价于对 $B$ 和 $C$ 施加**数据相关的旋转位置编码（RoPE）**。

这意味着可以直接复用现有的 RoPE 高效实现，**不需要开发新的 CUDA 内核**！

> 💡 这就是"SSM 视角"的力量——从控制理论出发，自然推导出了和 RoPE 的联系。如果从注意力视角出发，这个联系不那么显然。

### 4.4 改进三：MIMO（多输入多输出）

#### Mamba-1/2 的 SISO 限制

之前的 Mamba 是 SISO（单输入单输出）：每个特征维度 $D$ 有自己独立的 SSM，互相不交互。

$$B_t \in \mathbb{R}^{N \times 1}, \quad C_t \in \mathbb{R}^{1 \times N}$$

这就像"一次只能读一个字符来读完一整本书"——维度间没有信息交换。

#### Mamba-3 的 MIMO

扩展为 MIMO（多输入多输出）：
$$B_t \in \mathbb{R}^{N \times P}, \quad C_t \in \mathbb{R}^{P \times N}$$

其中 $P > 1$ 允许状态更新在多个输入/输出通道之间融合信息。

**关键**：状态大小 $N$ 不变 → 推理速度不牺牲！

> 💡 MIMO 的本质是把外积状态更新 $B_t \otimes x_t$ 替换为矩阵乘法 $B_t \cdot X_t$。矩阵乘法比外积更好地利用了 GPU 的 Tensor Core，解码时的算术强度更高。

### 4.5 SSD 框架下看 Mamba-3

Mamba-3 的结构化掩码矩阵是 Mamba-2 的推广：

$$L_{\text{Mamba-3}} = \begin{bmatrix} 1 & & & \\ \alpha_1 & 1 & & \\ \alpha_2\alpha_1 & \alpha_2 & 1 & \\ \vdots & & \ddots \end{bmatrix} \cdot \begin{bmatrix} \gamma_0 & & & \\ \beta_1 & \gamma_1 & & \\ 0 & \beta_2 & \gamma_2 & \\ \vdots & & & \ddots \end{bmatrix}$$

Mamba-2 只有对角线（$\gamma$），Mamba-3 多了下对角线（$\beta$）——这就是梯形离散化带来的隐式卷积。

### 4.6 实验结果

| 对比项 | Mamba-3 表现 |
|--------|-------------|
| vs Gated DeltaNet | 下游准确率高 1.8 个百分点（1.5B 规模）|
| vs Mamba-2 | 用一半状态大小达到同等困惑度 |
| 状态追踪 | 能解决 Mamba-2 完全做不了的奇偶性任务 |
| 解码延迟 | 与 Mamba-2 相当 |
| 解码 FLOPs | 比 Mamba-2 高 4×（更好的硬件利用）|

---

## 🧠 第三层：批判性思考

**Q1: Mamba-3 的"推理优先"转向是否意味着训练效率不重要了？**
> 不是。而是在 2026 年的格局下，推理效率成为了**更紧迫**的瓶颈。Agent 场景下，模型可能持续推理数小时——训练只做一次，但推理要做无数次。

**Q2: 复数状态追踪会不会增加计算开销？**
> 几乎不会。因为论文证明了复数旋转等价于 RoPE，可以复用现有的高效实现。这意味着"免费"获得了状态追踪能力。

**Q3: MIMO 和 Mamba-2 的多头结构有什么区别？**
> Mamba-2 的多头是**独立**的（每个头有自己的 SSM，互不通信）。Mamba-3 的 MIMO 让不同头之间可以通过矩阵乘法交互。这在不增加状态大小（推理速度不变）的前提下提升了准确率。

---

## 🔗 第四层：知识网络

### 纵向
- **Mamba-1**：选择性机制（打破 LTI）
- **Mamba-2**：SSD 理论 + 标量转移（训练加速，但丢了状态追踪）
- **Mamba-3**：梯形离散化 + 复数状态 + MIMO（修复 Mamba-2 的缺陷，推理优先）

### 与已有知识关联
| Mamba-3 概念 | 对应已有知识 |
|-------------|-------------|
| 梯形离散化 | 数值方法中的梯形法（llm-math-foundations Ch02） |
| 复数旋转 | RoPE 旋转位置编码（diy-llm Ch4） |
| MIMO 矩阵乘法 | 多头注意力（llm-paper-tutorials/01-attention） |
| Agent 持久推理 | diy-llm Ch8 推理优化 |

---

## 📚 延伸阅读

- Mamba-3 论文：https://arxiv.org/abs/2603.15569
- ⭐ Together AI 官方博客：https://www.together.ai/blog/mamba-3
- Princeton PLI 博客：https://pli.princeton.edu/blog/2026/mamba-3-improved-sequence-modeling-using-state-space-principles
- Mamba-3 离散化框架的完整推导：论文 Appendix A
