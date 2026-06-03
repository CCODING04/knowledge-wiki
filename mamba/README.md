# 🐍 Mamba 学习路线 — 从 SSM 到混合架构

> 状态空间模型的完整学习路线：从控制理论到 Mamba-1/2/3，由浅入深

## 🎯 学习目标

完成本系列后，你将能够：
- 理解 SSM（状态空间模型）的数学基础和直觉
- 掌握 Mamba 三代架构的演进逻辑和每个设计的动机
- 说清楚 Mamba vs Transformer 的异同和数学联系
- 设计混合架构（SSM + Attention）并解释设计选择

## 📖 学习路线

| 顺序 | 文档 | 内容 | 预计时间 |
|------|------|------|---------|
| 1️⃣ | [01-ssm-foundations.md](./01-ssm-foundations.md) | SSM 基础：从控制理论到离散递推 | 1-2h |
| 2️⃣ | [02-mamba1-selective-ssm.md](./02-mamba1-selective-ssm.md) | Mamba-1：选择性 SSM 的诞生 | 2-3h |
| 3️⃣ | [03-mamba2-ssd.md](./03-mamba2-ssd.md) | Mamba-2：SSD 理论与训练加速 | 2-3h |
| 4️⃣ | [04-mamba3-inference.md](./04-mamba3-inference.md) | Mamba-3：推理为王的设计哲学 | 2-3h |
| 5️⃣ | [05-transformer-vs-ssm.md](./05-transformer-vs-ssm.md) | Transformer vs SSM 对比与混合架构 | 1-2h |

**总计**：约 8-13 小时（建议每天 2-3 小时，分 4-5 天完成）

## 🔗 前置知识

本教程假设你已经掌握：
- Transformer 和自注意力机制（参考 [llm-paper-tutorials/01-attention](https://github.com/CCODING04/llm-paper-tutorials/tree/main/papers/01-attention-is-all-you-need)）
- 基本的矩阵运算和概率论（参考 [llm-math-foundations](https://github.com/CCODING04/llm-math-foundations)）
- PyTorch 基础

## 📚 参考资料

### 核心论文

| 论文 | 链接 | 说明 |
|------|------|------|
| Mamba-1: Selective State Spaces | [arxiv:2312.00752](https://arxiv.org/abs/2312.00752) | Albert Gu & Tri Dao, 2023.12 |
| Mamba-2: Structured State Space Duality | [arxiv:2405.21052](https://arxiv.org/abs/2405.21052) | Tri Dao & Albert Gu, 2024.05 |
| Mamba-3: Improved Sequence Modeling | [arxiv:2603.15569](https://arxiv.org/abs/2603.15569) | Lahoti et al., ICLR 2026 |
| S4: Structured State Spaces | [arxiv:2111.00396](https://arxiv.org/abs/2111.00396) | Albert Gu et al., ICLR 2022 |

### 高质量博客与教程

| 资源 | 链接 | 推荐理由 |
|------|------|---------|
| Tri Dao: Mamba-2 Part I (Model) | [tridao.me](https://tridao.me/blog/2024/mamba2-part1-model) | ⭐⭐ Mamba 作者之一亲自写的模型解读 |
| Tri Dao: Mamba-2 Part II (Theory) | [goombalab.github.io](https://goombalab.github.io/blog/2024/mamba2-part2-theory) | SSD 理论的详细推导 |
| The Gradient: Mamba Explained | [thegradient.pub](https://thegradient.pub/mamba-explained) | ⭐⭐ 从 SSM 基础到 Mamba 的完整教程，公式+直觉 |
| Maarten Grootendorst: Visual Guide | [newsletter](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mamba-and-state) | 大量可视化图解，适合建立直觉 |
| IBM: What Is A Mamba Model | [ibm.com](https://www.ibm.com/think/topics/mamba-model) | 企业级技术视角，语言清晰 |
| Together AI: Mamba-3 Blog | [together.ai](https://www.together.ai/blog/mamba-3) | ⭐ Mamba-3 官方博客，三大升级详解 |

### 视频与播客

| 资源 | 链接 | 说明 |
|------|------|------|
| Serrano.Academy: SSMs and Mamba | [YouTube](https://www.youtube.com/watch?v=g1AqUhP00Do) | 26分钟友好讲解，适合入门 |
| MAMBA and SSMs Explained | [YouTube](https://www.youtube.com/watch?v=vrF3MtGwD0Y) | 17分钟，涵盖S4到Selective SSM |

### 官方实现

| 资源 | 链接 |
|------|------|
| state-spaces/mamba | [github.com](https://github.com/state-spaces/mamba) |
| Mamba SSM 论文列表 | [github.com](https://github.com/event-ahu/mamba_state_space_model_paper_list) |

---

## 📂 目录结构

```
mamba/
├── README.md                    ← 本文件（学习路线）
├── 01-ssm-foundations.md        ← SSM 基础
├── 02-mamba1-selective-ssm.md   ← Mamba-1 精读
├── 03-mamba2-ssd.md             ← Mamba-2 精读
├── 04-mamba3-inference.md       ← Mamba-3 精读
├── 05-transformer-vs-ssm.md     ← 对比与混合架构
└── papers/                      ← 论文原文（PDF + MinerU Markdown）
    ├── mamba1/                  ← Mamba-1 论文
    ├── mamba2/                  ← Mamba-2 论文
    └── mamba3/                  ← Mamba-3 论文
```

---

🌱 学无止境！从 SSM 基础开始，一步步拆解 Mamba 的演化之路。
