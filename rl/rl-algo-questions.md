# 🤖 RL 算法核心问题精解

> **原文链接**：[RL Algorithm Questions — k-a.in](https://www.k-a.in/rl-algo.html)
> **作者**：Arjun（[@arjunkocher](https://x.com/arjunkocher)）
> **问题整理**：Xiuyu Li（[@sheriyuo](https://x.com/sheriyuo/status/2063295181131247674)）
> **整理日期**：2026-06-11
> **标签**：`RL` `PPO` `GRPO` `RLHF` `DPO` `LLM训练`

---

## 📖 总结性介绍

这是一份面向 **LLM 强化学习训练** 的深度 Q&A 文档，涵盖了从经典 RL 理论到最新 LLM RL 训练方法（GRPO、DAPO、GSPO 等）的 **16 个核心问题**。

**内容脉络**：

| 主题 | 涵盖问题 |
|------|----------|
| 🔧 **RL 基础** | Actor-Critic、优势函数、KL 散度与 MLE 的关系 |
| 🎯 **奖励设计** | 奖励函数设计原则、DPO 隐式奖励与 reward hacking |
| ⚙️ **训练算法** | PPO Clipping、GRPO 及其变体（Dr.GRPO、DAPO、GSPO、CISPO、SAPO、DPPO 等） |
| 🏗️ **系统与工程** | MoE 训练推理不匹配、AllReduce 重复、超参数选择 |
| 🔮 **前沿趋势** | 训练 vs 测试时 scaling、RL 能否扩展能力边界、推理能力涌现 |

**适合谁读**：正在学习 LLM RL 训练（特别是 Post-training / RLHF 方向）的同学，以及准备相关面试的工程师。

---

## Q1. 为什么用 Actor-Critic 而不是纯 Critic？

**原文：**
> A pure critic (value based like DQN) needs an argmax over actions. For LLMs the action space is the entire vocab so argmax is dead on arrival and impossible for continuous control. Actor-critic handles continuous action spaces naturally.
> Actor-critic has lower variance than pure policy gradient (REINFORCE). Pure policy handles big action spaces fine but the updates are high variance since you're using full returns. Actor-critic keeps a parameterized policy and uses the critic as baseline to kill that variance, plus the critic lets you bootstrap so credit assignment doesn't have to wait for the whole episode.
> One thing to note — in LLM RL the actor-critic argument is actually weaker than in classical RL because value function over token sequence is hard to learn well, which is exactly why GRPO throws the critic away and just uses a group mean as the baseline.

**翻译：**
纯 Critic 方法（如 DQN）需要对动作空间做 argmax。对于 LLM 来说，动作空间是整个词表，argmax 根本不可能，对连续控制也无能为力。Actor-Critic 天然支持连续动作空间。

Actor-Critic 的方差比纯策略梯度（REINFORCE）更低。纯策略方法能处理大动作空间，但由于使用完整回报来更新，方差很高。Actor-Critic 维护一个参数化策略，用 Critic 作为 baseline 来降低方差，而且 Critic 允许自举（bootstrapping），信用分配不需要等整个 episode 结束。

**值得注意的是**：在 LLM RL 中，Actor-Critic 的论点实际上比经典 RL 弱，因为 token 序列上的价值函数很难学好——这正是 GRPO 丢弃 Critic、只用组均值做 baseline 的原因。

---

## Q2. KL 散度、交叉熵和 MLE 之间是什么关系？

**原文：**
> KL divergence from P to Q: $D_{KL}(P \| Q) = \sum_x P(x) \log \frac{P(x)}{Q(x)} = H(P, Q) - H(P)$
> where $H(P,Q)$ is cross-entropy and $H(P)$ is entropy of P.
> Data distribution $P$ is fixed, so $H(P)$ is constant. So minimizing $D_{KL}(P_{data} \| Q_\theta)$ is exactly equivalent to minimizing cross-entropy $H(P_{data}, Q_\theta)$, which is exactly MLE.
> (Direction-wise) the RLHF KL penalty is reverse KL (model seeking behavior) and that's the reason why RL'd models lose diversity. The policy chases high reward modes and abandons the reference's covering instead. DPO inherits the reverse KL behavior too.

**翻译：**
从 P 到 Q 的 KL 散度：$D_{KL}(P \| Q) = \sum_x P(x) \log \frac{P(x)}{Q(x)} = H(P, Q) - H(P)$

其中 $H(P,Q)$ 是交叉熵，$H(P)$ 是 P 的熵。

数据分布 $P$ 是固定的，所以 $H(P)$ 是常数。因此最小化 $D_{KL}(P_{data} \| Q_\theta)$ 完全等价于最小化交叉熵 $H(P_{data}, Q_\theta)$，也就是 MLE。

**方向上**，RLHF 的 KL 惩罚是反向 KL（模型寻求行为），这就是为什么经过 RL 的模型会丢失多样性。策略追逐高奖励的模式，抛弃参考模型的覆盖。DPO 也继承了反向 KL 的行为。

---

## Q3. 不同 RL 场景下奖励应该如何设计？

**原文：**
> Designing reward functions is problem-dependent so it comes down to whether the domain can be properly verified.
> - Verifiable correctness: math/code can be rewarded cleanly with unit tests and symbolic checks.
> - LLM-as-judge: for writing and open-ended stuff which are noisy and gameable. More prone to reward hacking.
> - Format rewards: like reward for using `<think\>` tags properly, but these forward rewards should decay once the model has learned the format or it'll start gaming the format at the cost of content.
> - Outcome/Process rewards: ORMs reward final answer correctness and PRMs reward intermediate steps. Most LLM RL uses ORMs at scale.

**翻译：**
奖励函数设计取决于具体问题，关键在于该领域是否可以被正确验证：

- **可验证正确性**：数学/代码可以用单元测试和符号检查来干净地奖励
- **LLM 作为评判者**：用于写作和开放式任务，但有噪声且可被钻空子，更容易出现 reward hacking
- **格式奖励**：比如正确使用 `<think\>` 标签的奖励，但这类正向奖励应该在模型学会格式后衰减，否则模型会以牺牲内容为代价来钻格式
- **结果/过程奖励**：ORM 奖励最终答案正确性，PRM 奖励中间步骤。大多数 LLM RL 在规模化时使用 ORM

---

## Q4. 重要性采样、拒绝采样等蒙特卡洛方法如何融入 RL？

**原文：**
> **Importance Sampling (IS)**: reuses off-policy data by reweighing with the IS ratio $\rho$, to correct for the mismatch between behavior policy $\beta$ and target policy $\pi_\theta$: $\rho = \frac{\pi_\theta(a|s)}{\beta(a|s)}$. PPO uses a clipped IS ratio. GRPO also uses IS implicitly when the old policy generates rollouts and the new policy is trained on them. IS has high variance when $\pi_\theta$ and $\beta$ diverge significantly.
> **Rejection Sampling** is for filtering, best-of-N, dropping the too easy and too hard prompts, or ReST style where you sample, keep the good ones, and refit.

**翻译：**
**重要性采样（IS）**：通过 IS 比率 $\rho$ 重新加权来复用离策略数据，修正行为策略 $\beta$（生成数据的策略）和目标策略 $\pi_\theta$ 之间的不匹配：$\rho = \frac{\pi_\theta(a|s)}{\beta(a|s)}$。PPO 使用截断的 IS 比率。GRPO 在旧策略生成 rollout、新策略在上面训练时也隐式使用了 IS。当 $\pi_\theta$ 和 $\beta$ 差异很大时，IS 方差很高。

**拒绝采样**：用于过滤，如 Best-of-N、丢弃太简单或太难的问题，或者 ReST 风格的采样-保留好的-重新拟合。

---

## Q5. PPO 和 GRPO 中优势函数如何计算？为什么要减去 baseline？标准差归一化有必要吗？

**原文：**
> **PPO** uses GAE (Generalized Advantage Estimation): $A_t^{GAE} = \sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}$, $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$，需要学习价值函数（Critic）。优势通常在每个 minibatch 内做白化（减均值除标准差）。
>
> **GRPO** 丢弃 Critic 和奖励模型。对每个问题 q，采样 G 个响应，打分得到奖励 $r_i$。优势为：$A_i = \frac{r_i - \text{mean}(r_j)}{\text{std}(r_j)}$，即纯组归一化奖励。
>
> **为什么减 baseline？** 减去任何 baseline 不会偏置梯度（因为 $\mathbb{E}[\nabla \log \pi \cdot b] = 0$），但能大幅降低方差。最优 baseline 是 $\mathbb{E}[G_t]$，价值函数就是近似它。
>
> **std 归一化必要吗？** 实验上有助于稳定训练，但会扭曲优势——当组内方差接近零时，除以 std 会系统性地提高低方差 prompt 的权重（全对或全错的那些），而这些零方差组不包含学习信号。Dr.GRPO 和 DAPO 会裁剪或跳过这类组的更新。

**翻译：** 见上方原文（已含中文解释）。

---

## Q6. RL 训练和测试时 scaling 的探索方式有何不同？

**原文：**
> RL training is "learning", test-time scaling is "exploration/search". RL training is about finding high-reward trajectories and reshaping weights. Test-time scaling explores the output space without modifying weights (best-of-N, beam search, MCTS, sequential revision). Training exploration changes the policy whereas test-time exploration uses the fixed policy more extensively. So an exploration problem: if the policy never samples correct trajectory for a prompt, the reward is zero and that prompt is never learned.

**翻译：**
RL 训练是"学习"，测试时 scaling 是"探索/搜索"。

- RL 训练：找到高奖励轨迹并重塑权重，探索就是 rollout 时的随机采样
- 测试时 scaling：探索输出空间但不修改权重（Best-of-N、束搜索、MCTS、序列修订）
- 训练探索改变策略，测试时探索只是更充分地使用固定策略

**一个探索问题**：如果策略从未为某个 prompt 采样到正确轨迹，奖励就是零，该 prompt 永远学不到。

---

## Q7. PPO Clipping 如何工作？为什么取最小值？不加 clipping 会怎样？CISPO 有什么不同？

**原文：**
> PPO 目标：$L^{CLIP}(\theta) = \mathbb{E}_t [\min(r_t(\theta) A_t,\ \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) A_t)]$，其中 $r_t(\theta) = \pi_\theta(a_t|s_t)/\pi_{\theta_{old}}(a_t|s_t)$。
>
> - 当 $A_t > 0$（好动作）：比率超过 1+ε 时，截断项更小，取截断值防止过度自信更新
> - 当 $A_t < 0$（坏动作）：比率低于 1-ε 时，截断项更大（负得更少），取未截断值不让策略逃避惩罚
>
> **不加 clipping**：纯 IS 加权梯度，比率可能任意大，导致灾难性的大梯度步和策略崩溃。TRPO 用硬 KL 约束来替代。
>
> **CISPO**：不在目标中截断，而是在计算梯度前截断 IS 比率。这避免了 PPO 中截断样本贡献零梯度的问题，为截断样本保持梯度流。

**翻译：** 见上方。

---

## Q8. 为什么 GRPO 包含 KL 惩罚？如何计算？DAPO 和 GSPO 为什么去掉它？

**原文：**
> KL 是当前策略与冻结参考之间的逐 token 项：$\text{KL}(\pi_\theta \| \pi_{ref}) = \sum_t [\pi_\theta(a_t|s_t, a_{<t}) \log \frac{\pi_\theta(a_t|s_t, a_{<t})}{\pi_{ref}(a_t|s_t, a_{<t})}]$。存在的原因是防止策略偏离基础模型太远和 reward hacking。
>
> 在 RLVR 中，奖励是验证器，你无法通过偏离参考来黑掉单元测试。验证器自身就能防止 hacking，KL 的保护作用是多余的。一旦去掉，KL 就是纯阻力，阻止你移动足够远来学习新领域。所以 DAPO/GSPO 去掉它——裁剪本身已经约束了步长。省掉参考模型的内存只是附赠，学习论证才是真正的理由。

**翻译：** 见上方。

---

## Q9. LLM 训练中 loss 被 AllReduce 多次会发生什么？

**原文：**
> AllReduce 跨数据并行 rank 平均或求和梯度。做 k 次就相当于优化器看到的梯度放大了 k 倍，等于你没要求的 k 倍学习率。会导致 BF16/FP16 梯度爆炸溢出，有效 batch 语义也破了。表现为 loss 尖峰或 NaN。代码看起来可能没问题——额外的 reduce 通常从梯度 hook、自定义 optimizer step 或 pipeline flush 中的错误位置混入。

**翻译：** 见上方。

---

## Q10. DPO 的奖励函数是什么？会发生 reward hacking 吗？如何缓解？

**原文：**
> DPO 隐式奖励函数：$r(x,y) = \beta \log \frac{\pi^*(y|x)}{\pi_{ref}(y|x)} + \beta \log Z(x)$
>
> DPO 直接用策略参数化这个奖励，通过偏好对优化策略：$L_{DPO} = -\mathbb{E}[\log \sigma(\beta \log \frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)})]$
>
> **会发生 reward hacking**。模型可以利用：**长度**（偏好响应往往更长→模型学会冗长）；表面特征而非实际质量；策略坍缩到狭窄输出集的退化解。
>
> **缓解方法**：IPO（停止过度自信的 margin）、显式长度正则化、SFT 热身，最强的方案是迭代/在线 DPO——从当前策略重新生成偏好对而非用陈旧的离线对训练。

**翻译：** 见上方。

---

## Q11. MoE 模型的训练-推理不匹配问题，有哪些方法？原理是什么？

**原文：**
> MoE 通过 router 将 token 路由到专家。训练时（通常有辅助负载均衡损失），专家利用率近似均匀。推理时路由不同，一些专家过载、一些空闲，导致：专家容量溢出（token 被丢弃）、跨设备负载不均衡、不同 batch size 下路由不同。
>
> **方法**：
> - **Expert Choice routing**：专家选 top-K token 而非 token 选专家，保证完美负载均衡，但推理时不能做专家选择（因果掩码）
> - **辅助负载均衡损失**：鼓励均匀路由
> - **共享专家**：部分专家始终激活（稠密），减少路由不稳定
> - **细粒度专家分割**：更多专家、更低 top-K
> - **推理时负载均衡**：vLLM/SGLang 的动态分派

**翻译：** 见上方。

---

## Q12. RL 训练中 group size、学习率、PPO epochs、生成长度如何选择？

**原文：**
> **Group size G（GRPO）**：更大 G 给出更好的优势估计（更低方差 baseline），但计算成本成比例增加。常见 G=8~16，G=2 太噪声，>32 收益递减。
>
> **学习率**：RL 训练比 SFT 更不稳定。7B 模型典型 1e-6 ~ 5e-6，大模型更低。从低端开始，RL 需要比 SFT 更保守的 LR，因为奖励信号稀疏且有噪声。
>
> **PPO epochs**：更多 epoch = 更好数据效率但离策略偏差增加。LLM RL 中通常 1~4 epoch。DeepSeek-R1 用 1 epoch，超过 4 往往有害。
>
> **生成长度**：直接限制探索。太短模型无法表达推理，太长产生填充浪费和训练不稳定。自适应长度（EOS 内最大值）优于固定长度。长 CoT 训练用 4K~32K token。

**翻译：** 见上方。

---

## Q13. 相比 GRPO，Dr.GRPO、DAPO、GSPO、CISPO、SAPO、DPPO、MaxRL、SimKO 各自如何改进训练？

**原文：**

| 方法 | 核心改进 |
|------|----------|
| **Dr.GRPO** | 发现 GRPO 的 std 归一化在组内奖励全同时退化。去掉 std 归一化，改用问题级过滤（跳过零方差组） |
| **DAPO** | 去掉 token 级 KL 惩罚；使用非对称裁剪（clip-higher 鼓励探索）；动态采样过滤零方差组；token 级策略梯度损失（按 token 数归一化防止长序列偏差） |
| **GSPO** | 用序列级 IS 比率约束替代 token 级信任域，减少 token 级 IS 比率乘积的方差 |
| **CISPO** | 在梯度中而非目标中截断 IS 比率，为边界样本保持梯度流 |
| **SAPO** | 同时具备序列级一致性和 token 级自适应性，用软门控形成连续信任域，避免 GSPO 中脆弱的硬裁剪带 |
| **DPPO** | 用策略散度的直接估计（如 Total Variation 或 KL）替代启发式裁剪，有高效的 Binary/Top-K 近似 |
| **MaxRL** | 基于采样的框架来近似最大似然。定义了一个计算索引的采样目标族，在标准 RL 和精确 MLE 之间插值，在无限计算极限下收敛到 MLE |
| **SimKO** | 基于 SimPO 的简单 KL-free 目标，序列级匹配惩罚替代显式 KL。训练时间约 1/3，在数学推理上媲美或超越 GRPO |

**翻译：** 见上方表格。

---

## Q14. 信任域方法：TRPO → PPO → DPPO → AReaL 的演进

**原文：**
> TRPO 用硬 KL 约束保证策略更新不会太大，但需要计算二阶导（Fisher 信息矩阵），实现复杂。PPO 用裁剪近似替代，工程上更简单但裁剪带是启发式的。DPPO 用散度的直接估计替代启发式裁剪。AReaL 将信任域移到系统层面，用异步 RL + 自适应裁剪在 large-scale 训练中稳定训练。

---

## Q15. RL 能否扩展 LLM 的能力边界？ProRL 的启示

**原文：**
> ProRL（Extended RL Training）表明，长时间的 RL 训练可以让模型超越其 SFT 基座的能力上限。关键在于：足够长的训练让模型发现 SFT 数据覆盖不到的推理路径。这对"RL 只是激发已有能力"的观点提出了挑战。

---

## Q16. OPD、推理能力涌现、DeepSeek 演进

**原文：**
> **OPD（On-Policy Distillation）**：用 on-policy 采样来蒸馏，比离线蒸馏更好地保留推理能力。
>
> **推理能力涌现**：模型的推理能力不是平滑增长的，而是在某个规模阈值后突然涌现（grokking 现象）。RL 训练特别能触发这种涌现。
>
> **DeepSeek 演进路线**：R1（纯 RL 涌现推理）→ V3（MoE 架构优化）→ V4（推测中），每一步都在探索 RL 与模型架构的更好结合方式。

---

## 🔗 参考资料

- **原文**：https://www.k-a.in/rl-algo.html
- **问题来源推文**：https://x.com/sheriyuo/status/2063295181131247674
- **Dr.GRPO 论文**：[Liu et al.](https://arxiv.org/abs/2503.20783)
- **DAPO 论文**：[Yu et al.](https://arxiv.org/abs/2503.14476)
- **GSPO 论文**：[Zheng et al.](https://arxiv.org/abs/2507.18071)
- **CISPO 论文**：[Minimax](https://arxiv.org/abs/2506.13585)
- **SAPO 论文**：[Gao et al.](https://arxiv.org/abs/2511.20347)
- **DPPO 论文**：[Qi et al.](https://arxiv.org/abs/2602.04879)
- **MaxRL 论文**：[Tajwar et al.](https://arxiv.org/abs/2602.02710)
- **Expert Choice Routing**：[Zhou et al.](https://arxiv.org/abs/2202.09368)

---

*🌱 本文由妙蛙种子整理翻译，学习路上咱们一起成长！*
