# Mamba-3: Improved Sequence Modeling using State Space Principles

Aakash Lahoti ∗1 , Kevin Y. Li ∗1 , Berlin Chen ∗2 , Caitlin Wang ∗2 , Aviv Bick1 , J. Zico Kolter1 , Tri Dao†23 , and Albert Gu†14

1Carnegie Mellon University 2Princeton University 3Together AI 4Cartesia AI {alahoti, kyl2, abick, zkolter, agu}@cs.cmu.edu {bc2188, caitlinwang, tridao}@princeton.edu

# Abstract

Scaling inference-time compute has emerged as an important driver of LLM performance, making inference efficiency a central focus of model design alongside model quality. While the current Transformer-based models deliver strong model quality, their quadratic compute and linear memory make inference expensive. This has spurred the development of sub-quadratic models with reduced linear compute and constant memory requirements. However, many recent linear models trade off model quality and capability for algorithmic efficiency, failing on tasks such as state tracking. Moreover, their theoretically linear inference remains hardware-inefficient in practice. Guided by an inference-first perspective, we introduce three core methodological improvements inspired by the state space model (SSM) viewpoint of linear models. We combine: (1) a more expressive recurrence derived from SSM discretization, (2) a complex-valued state update rule that enables richer state tracking, and (3) a multi-input, multi-output (MIMO) formulation for better model performance without increasing decode latency. Together with architectural refinements, our Mamba-3 model achieves significant gains across retrieval, state-tracking, and downstream language modeling tasks. At the 1.5B scale, Mamba-3 improves average downstream accuracy by 0.6 percentage points compared to the next best model (Gated DeltaNet), with Mamba-3’s MIMO variant further improving accuracy by another 1.2 points for a total 1.8 point gain. Across state-size experiments, Mamba-3 achieves comparable perplexity to Mamba-2 despite using half of its predecessor’s state size. Our evaluations demonstrate Mamba-3’s ability to advance the performance-efficiency Pareto frontier.

# 1 Introduction

Test-time compute has emerged as a key driver of progress in LLMs, with techniques like chain-of-thought reasoning and iterative refinement demonstrating that inference-time scaling can unlock new capabilities (Snell et al. 2024; Wu et al. 2025). The rapid rise of parallel, agentic workflows has only intensified the need for efficient inference and deployment of such models (Anthropic 2026; OpenAI 2026). This paradigm shift makes inference efficiency (Kwon et al. 2023; Li et al. 2024) paramount, as the practical impact of AI systems now depends critically on their ability to perform large-scale inference during deployment. Model architecture design plays a fundamental role in determining inference efficiency, as architectural choices directly dictate the computational and memory requirements during generation. While Transformerbased models (Vaswani et al. 2017) are the current industry standard, they are fundamentally bottlenecked by linearly increasing memory demands through the KV cache and quadratically increasing compute requirements through the selfattention mechanism. These drawbacks have motivated recent lines of work on sub-quadratic models, e.g., state space models (SSMs) and linear attention, which retain constant memory and linear compute while attaining comparable or better performance than their Transformer counterparts. These models have made it into the mainstream, with layers such as Mamba-2 (Dao and Gu 2024) and Gated DeltaNet (GDN) (Schlag, Irie, and Schmidhuber 2021; S. Yang, B. Wang, Y. Zhang, et al. 2025) recently incorporated into large-scale hybrid models that match the performance of pure Transformer alternatives with much higher efficiency (Kimi Team et al. 2025; NVIDIA et al. 2025; Tencent Hunyuan Team et al. 2025; A. Yang et al. 2025).

Despite the success of linear models, significant progress remains in improving their performance, in particular on advancing the Pareto frontier between model quality and inference efficiency. For example, Mamba-2 was developed to improve training speed and simplicity over Mamba-1 (Gu and Dao 2024), by sacrificing some expressivity and thus performing worse for inference-matched models. In addition, they have been shown to lack certain capabilities, such as poor statetracking abilities, e.g., simply determining parity of bit sequences (Grazzi, Siems, Zela, et al. 2025; Sarrof, Veitsman, and Hahn 2024). Finally, despite these sub-quadratic models being prized for theoretically efficient inference and thus their widespread adoption, their inference algorithms are not hardware efficient. In particular, because these algorithms were developed from a training perspective, their decoding phase has low arithmetic intensity (the ratio of FLOPs to memory traffic), resulting in large portions of hardware remaining idle.

To develop more performant models from an inference-first paradigm, we introduce three core methodological changes on top of Mamba-2, influenced by an SSM-centric viewpoint of sub-quadratic models.

Exponential-Trapezoidal Discretization. We provide a simple technique for discretizing time-varying, selective SSMs. Through our framework, we can derive several new discretization methods. One of our instantiations, referred to as “exponential-Euler,” formalizes Mamba-1 and Mamba-2’s heuristic discretization that previously lacked theoretical justification. Our new “exponential-trapezoidal” instantiation is a more expressive generalization of “exponential-Euler,” where the recurrence can be expanded to reveal an implicit convolution applied on the SSM input. Combined with explicit ??, ?? bias terms, Mamba-3 can empirically replace the short causal convolution in language model architectures, which was previously hypothesized to be essential for recurrent models.

Complex-valued State Space Model. By viewing the underlying SSM of Mamba-3 as complex-valued, we enable a more expressive state update than Mamba-2’s. This change in update rule, designed to be lightweight for training and inference, overcomes the lack of state-tracking ability common in many current linear models. We show that our complexvalued update rule is equivalent to a data-dependent rotary embedding and can be efficiently computed (Su et al. 2023), and empirically demonstrate its ability to solve synthetic tasks outside the capabilities of prior linear models.

Multi-Input, Multi-Output (MIMO) SSM. To improve FLOP efficiency during decoding, we switch from an outerproduct–based state update to a matrix-multiplication–based state update. From the view of the signal processing foundations of SSMs, such a transition exactly coincides with the generalization from a single-input single-output (SISO) sequence dynamics to a multiple-input multiple-output (MIMO) one. Here, we find that MIMO is particularly suitable for inference, as the extra expressivity enables more computation during the memory-bound state update during decoding, without increasing the state size and compromising speed.

Put together, these improvements form the core of our Mamba-3 layer. Methodologically, we note that these all arise naturally from an SSM-centric perspective but are not immediate from other popular viewpoints of modern linear layers such as linear attention or test-time regression; we discuss these connections further in Section 5. Empirically, we validate our new model’s abilities and capabilities on a suite of synthetic state-tracking and language-modeling tasks.

• Better Quality. At 1.5B scale, Mamba-3 (MIMO) improves downstream language modeling accuracy by +2.2 over Transformers, +1.9 points over Mamba-2, and +1.8 over GDN, while Mamba-3 (SISO) improves over the next best model, GDN, by +0.6 points. Furthermore, across state size experiments, Mamba-3 (MIMO) with state size 64 matches the perplexity of Mamba-2 with state size 128, effectively achieving the same language modeling performance with half the latency.   
• New Capabilities. Mamba-3’s complexification of the SSM state enables it to solve synthetic state-tracking tasks that Mamba-2 cannot. We empirically demonstrate that the efficient RoPE-like calculation is able to near perfectly solve arithmetic tasks, while Mamba-3 without RoPE and Mamba-2 perform no better than random guessing.   
• Inference Efficiency. Mamba-3 (MIMO) improves hardware utilization. It increases decoding FLOPs by up to 4× relative to Mamba-2 at fixed state size, while maintaining similar wall-clock decode latency, and simultaneously improving perplexity and downstream performance. We release fast training and inference kernels for Mamba-3.1

Mamba-3 (SISO) improves quality and capability over prior linear models, and Mamba-3 (MIMO) further improves performance over Mamba-3 (SISO) and other strong baselines while matching inference speed with Mamba-2. Both of our Mamba-3 variants advance the performance-latency Pareto frontier through their strong modeling capabilities and hardware-efficient design.

# 2 Preliminaries

# 2.1 Notation

Scalars are denoted by plain-text letters $( \mathrm { e . g . , } x , y )$ . Tensors, including vectors and matrices, are denoted by bold letters $( \mathrm { e . g . } , h , C )$ . The shape of the tensor can be inferred from the context. We denote the input sequence length as $T ,$ the model dimension as $D ,$ and the SSM state size as ?? . For time indices, we use subscripts $( \mathrm { e . g . } , x _ { t }$ for the input at time ??). The Hadamard product between two tensors is denoted by ⊙. For a vector v $\epsilon \mathbb { R } ^ { \bar { d } }$ , we denote $\mathrm { D i a g } ( \pmb { v } ) \ \in \ \mathbb { R } ^ { d \times d }$ as the diagonal matrix with the vector v as the diagonal, and for products of scalars across time steps, we use the notation $\begin{array} { r } { \alpha _ { t \cdots s } = \alpha _ { t : s } ^ { \times } = \prod _ { i = s } ^ { t } \alpha _ { i } } \end{array}$ .

# 2.2 SSM Preliminaries

State Space Models (SSMs) describe continuous-time linear dynamics via

$$
\dot {\pmb {h}} (t) = \pmb {A} (t) \pmb {h} (t) + \pmb {B} (t) x (t), \qquad \qquad y (t) = \pmb {C} (t) ^ {\top} \pmb {h} (t),
$$

where $\mathbf { \Psi } _ { h ( t ) \in \mathbb { R } ^ { N } }$ is the hidden state, $x ( t ) \in  { \mathbb { R } }$ the input, and $\pmb { A } ( t ) \in \mathbb { R } ^ { N \times N } , B ( t ) , \pmb { C } ( t ) \in \mathbb { R } ^ { N }$ . We will occasionally refer to $A ( t )$ as the state-transition and $B ( t ) x ( t )$ as the state-input; this also extends to their discretized counterparts. For discrete sequences with step size $\Delta _ { t }$ , Mamba-1 and Mamba-2 discretized the system to the following recurrence

$$
\boldsymbol {h} _ {t} = e ^ {\Delta_ {t} \boldsymbol {A} _ {t}} \boldsymbol {h} _ {t - 1} + \Delta_ {t} \boldsymbol {B} _ {t} x _ {t}, \quad y _ {t} = \boldsymbol {C} _ {t} ^ {\top} \boldsymbol {h} _ {t}.
$$

Mamba- $\mathbf { - 2 ^ { \circ } s }$ Parameterization. The core of the Mamba-2 layer (Dao and Gu 2024) is a data-dependent and hardwareefficient SSM. Both the state-transition and state-input are made data-dependent through the projection of $\Delta _ { t } \in \mathbb { R } _ { > 0 }$ and $B , C \in \mathbb { R } ^ { N }$ from the current token. By parameterizing the state-transition $\mathbf { A } _ { t }$ as a scalar times identity $( \pmb { A } _ { t } = A _ { t } \pmb { I } _ { N \times N } ,$ , where $A _ { t } \in \mathbb { R } _ { < 0 } )$ , the SSM recurrence can be efficiently computed with the matrix multiplication tensor cores of GPUs. Defining $\alpha _ { t } : = e ^ { \Delta _ { t } A _ { t } } \in \left( 0 , 1 \right)$ and $\gamma _ { t } : = \Delta _ { t }$ , the update becomes

$$
\boldsymbol {h} _ {t} = \alpha_ {t} \boldsymbol {h} _ {t - 1} + \gamma_ {t} \boldsymbol {B} _ {t} x _ {t}, \quad y _ {t} = \boldsymbol {C} _ {t} ^ {\top} \boldsymbol {h} _ {t}. \tag {1}
$$

The data-dependent state-transition $\alpha _ { t }$ controls the memory horizon of each SSM within the layer. $\Delta _ { t }$ in particular modulates both the state-transition and state-input: a larger $\Delta _ { t }$ forgets faster and up-weights the current token more strongly, while a smaller $\Delta _ { t }$ retains the hidden state with minimal contributions from the current token.

Remark 1. In Mamba-2, ???? is data-independent, since the overall discrete transition $\alpha _ { t } : = e ^ { \Delta _ { t } A _ { t } }$ is data-dependent through $\Delta _ { t } .$ . In Mamba-3, we empirically found that data-dependent $A _ { t }$ has similar performance to data-independent $A _ { t } ,$ , and chose the former as a default for consistency so that all SSM parameters are data-dependent.

# 2.3 Structured Masked Representation and State Space Duality

Mamba-2 showed that a large class of SSMs admit a matrix form that vectorizes the time-step recurrence. Through the state space duality (SSD) framework, recurrent SSMs can be represented within a parallel form that incorporates an element-wise mask to model the state-transition decay.

SSD provides a general framework for a duality between linear recurrence and parallelizable (matrix-multiplication-based) computational forms

$$
\boldsymbol {Y} = \left(\boldsymbol {L} \odot \boldsymbol {C B} ^ {\top}\right) \boldsymbol {X} \tag {2}
$$

where $\pmb { L } \in \mathbb { R } ^ { T \times T }$ is a structured mask, $B , C \in \mathbb { R } ^ { T \times N } , X \in \mathbb { R } ^ { T \times D }$ are the inputs to the SSM and $\pmb { Y } \in \mathbb { R } ^ { T \times D }$ is its output. Different structures on $\pmb { L }$ give rise to various instantiations of SSD.

Equation (2) also draws a general connection between recurrence and attention, by setting $Q : = C , K : = B , V : = X$ and viewing L as a data-dependent mask. In fact, the simplest case of SSD is (causal) linear attention (Katharopoulos et al. 2020), where L is the causal triangular mask.

![](images/0b334be709bddcb7b222b3b45a30fbfa94c0f080393507acefdd199bfcdbc68a.jpg)

<details>
<summary>other</summary>

| Parameter | Time Point 1 | Time Point 2 |
|-----------|--------------|--------------|
| α₁:₁^x    | 1            |              |
| α₂:₁^x    | 1            |              |
| α₃:₁^x    | 1            |              |
| β₁        | γ₁           | γ₁           |
| β₂        | γ₂           | γ₂           |
| β₃        | γ₃           |              |
The chart displays a matrix representation of M and B(τ)×(τ)dτ, with each row representing a data point in the matrix. The line graph shows the evolution of B(τ)×(τ)dτ over time steps t_{k-1} to t_k. The y-axis is labeled 'M'. The x-axis is labeled 't_{k-1}' and 't_k'. The legend indicates two series: 'α' (light blue) and 'β' (tan). The chart includes a formula for the y-axis.
</details>

Figure 1: Left: The structured mask induced by the exponential-trapezoidal rule (Section 3.1) is a product of the decay and two-band convolutional mask. Right: Euler (hold endpoint) versus Trapezoidal (average endpoints) integral approximation.

Mamba-2 is a generalization where

$$
\boldsymbol {L} = \left[ \begin{array}{c c c c} 1 & & & \\ \alpha_ {1} & 1 & & \\ \vdots & & \ddots & \\ \alpha_ {T \dots 1} & \dots & \alpha_ {T} & 1 \end{array} \right] \cdot \operatorname{Diag} (\gamma) \tag {3}
$$

composed of terms $\alpha _ { t } , \gamma _ { t }$ from equation $( 1 ) . ^ { 2 }$

In Section 3.1.3, we show that Mamba-3 is a generalization of Mamba-2 with a more expressive $L ,$ and hence also an instance of SSD.

# 3 Methodology

We introduce Mamba-3, a state space model with three new innovations: “exponential-trapezoidal” discretization for more expressive dynamics (Section 3.1), complex-valued state spaces for state tracking (Section 3.2), and multi-input multi-output (MIMO) to improve modeling power and inference-time hardware utilization (Section 3.3). These advances address the quality, capability, and efficiency limitations of current sub-quadratic architectures. We combine these together into an updated Mamba architecture block in Section 3.4.

# 3.1 Exponential-Trapezoidal Discretization

Structured SSMs are naturally defined as continuous-time dynamical systems that map input functions, $x ( t ) \in \mathbb { R } .$ , to output functions, $y ( t ) \in \mathbb { R } ,$ for time $t > 0 .$ . The underlying continuous state space system is defined by a first-order ordinary differential equation (ODE) for the state $\dot { h } ( t )$ and an algebraic equation for the output??(??). In sequence modeling, however, the data is only observed at discrete time steps, which then requires applying a discretization step to the SSM to transform its continuous-time dynamics into a discrete recurrence.

Discretization methods are well-studied in classical control theory with several canonical formulas used in earlier SSM works in deep learning (Gu, Goel, and Ré 2022; Gu, Gupta, et al. 2022; Smith, Warrington, and Linderman 2023). These mechanisms were traditionally stated and applied to linear-time invariant (LTI) systems, and their derivations do not directly apply to linear-time varying (LTV) systems. Additionally, while Mamba-1 adapted the zero-order hold (ZOH) method to LTV systems without proof, the complexity associated with selective SSMs prompted the use of an additional heuristic approximation that lacked theoretical justification and did not correspond to any established discretization technique. In the following subsection, we formalize the previous heuristics used in current LTV SSMs through our discretization framework and utilize it to propose a more expressive discretization scheme.

Table 1: Table of canonical linear-time invariant discretizations (top) and custom linear-time varying discretizations derived from our exponential-adjusted framework (bottom), along with their appearance in structured SSMs used in deep learning. Our theory formalizes the prior Mamba discretization as exponential-Euler and extends it with the more expressive exponential-trapezoidal method. The generalized discretization framework converts a continuous SSM $\begin{array} { r } { \dot { \pmb { h } ( t ) } = \pmb { A } ( t ) \pmb { h } ( t ) + \pmb { B } ( t ) \pmb { x } ( t ) } \end{array}$ into the discrete recurrence $h _ { t } = \alpha _ { t } h _ { t - 1 } + \beta _ { t } B _ { t - 1 } x _ { t - 1 } + \gamma _ { t } B _ { t } x _ { t }$ , where various discretization methods yield different formulas for $\alpha _ { t } , \beta _ { t } , \gamma _ { t }$ . 

<table><tr><td>Discretization Method</td><td> $\alpha_t$ </td><td> $\beta_t$ </td><td> $\gamma_t$ </td><td>Appearance</td></tr><tr><td>Forward Euler</td><td> $I + \Delta A$ </td><td>—</td><td> $\Delta$ </td><td>—</td></tr><tr><td>Backward Euler</td><td> $(I - \Delta A)^{-1}$ </td><td>—</td><td> $(I - \Delta A)^{-1} \Delta$ </td><td>—</td></tr><tr><td>Trapezoidal</td><td> $(I - \frac{\Delta}{2}A)^{-1} (I + \frac{\Delta}{2}A)$ </td><td>—</td><td> $(I - \frac{\Delta}{2}A)^{-1} \Delta$ </td><td>S4</td></tr><tr><td>Zero-Order Hold</td><td>exp( $\Delta A$ )</td><td>—</td><td> $A^{-1} (\exp(\Delta A) - I)$ </td><td>S4D, S5</td></tr><tr><td>Zero-Order Hold</td><td>exp( $\Delta_t A_t$ )</td><td>—</td><td> $A_{t}^{-1} (\exp(\Delta_t A_t) - I)$ </td><td></td></tr><tr><td>Exponential-Euler</td><td>exp( $\Delta_t A_t$ )</td><td>—</td><td> $\Delta_t$ </td><td>Mamba-1,  $-2^3$ </td></tr><tr><td>Exponential-Trapezoidal</td><td>exp( $\Delta_t A_t$ )</td><td> $(1 - \lambda_t)\Delta_t \exp(\Delta_t A_t)$ </td><td> $\lambda_t \Delta_t$ </td><td>Mamba-3</td></tr></table>

# 3.1.1 Overview of Exponential-Adjusted Discretization

We introduce a simple derivation that leads to a class of new discretization methods for LTV state space models. The method can be instantiated in various ways; we show that one instantiation results in the heuristic used in Mamba-1/2, thereby theoretically justifying it (exponential-Euler). We also introduce a more powerful discretization (exponentialtrapezoidal) used in Mamba-3.

The high-level intuition of our derivation originates from the closed form solution $x ( t ) = e ^ { t A } x ( 0 )$ of a simple linear ODE $x ^ { \prime } ( t ) = A x ( t )$ , which discretizes to $x _ { t + 1 } = e ^ { \Delta A } x _ { t }$ . In this example, the exponential dominates the dynamics of the underlying first-order ODE, resulting in imprecise approximations when using low-order methods without significantly constraining Δ. Thus, we analyze the dynamics of the exponential-adjusted system $e ^ { - A t } x ( t )$ . The adjusted system yields a discrete recurrent form where the state-transition and the state-input integrals are approximated separately—the statetransition integral is approximated by a right-hand approximation, i.e. $A ( s ) : = A ( \tau _ { t } )$ for all $s \in \left[ \tau _ { t - 1 } , \tau _ { t } \right]$ , yielding,

$$
\boldsymbol {h} (\tau_ {t}) = \underbrace {\exp \left(\int_ {\tau_ {t - 1}} ^ {\tau_ {t}} A (s) d s\right) \boldsymbol {h} (\tau_ {t - 1})} _ {\text { via   right - hand   approximation }} + \underbrace {\int_ {\tau_ {t - 1}} ^ {\tau_ {t}} \exp \left(\int_ {\tau} ^ {\tau_ {t}} A (s) d s\right) \boldsymbol {B} (\tau) x (\tau) d \tau} _ {\text { via   different   discretization   schemes }},
$$

$$
\boldsymbol {h} _ {t} \approx \exp \left(\Delta_ {t} A _ {t}\right) \boldsymbol {h} _ {t - 1} + \int_ {\tau_ {t - 1}} ^ {\tau_ {t}} \exp \left((\tau_ {t} - \tau) A _ {t}\right) \boldsymbol {B} (\tau) x (\tau) d \tau ,
$$

which serves as the foundation for further discretization techniques for the state-input integral. The full derivation is detailed in Proposition 5.

ZOH. The classical zero-order hold discretization method can be derived from the foundation above with a specific approximation of the right-hand side integral. By treating $A _ { t } , B ( \tau ) , x ( \tau )$ as constants over the interval $[ \tau _ { t - 1 } , \tau _ { t } ]$ ] where the values are fixed to the right endpoint ???? , the integral results in $A _ { t } ^ { - 1 } \left( \exp ( \Delta _ { t } A _ { t } \right) - I ) B _ { t } x _ { t }$ .

We note that this formally proves that the classical ZOH formula for LTI systems applies to LTV by naively replacing the parameters ??, ??, Δ with their time-varying ones.

Exponential-Euler (Mamba-1/-2). While Mamba-1 stated to use the time-varying ZOH formula above, Mamba-1 and Mamba-2 actually used an additional approximation in the released implementation. This discretization can be recovered by approximating the state-input integral with Euler’s rule (Süli and Mayers 2003) and holding the (right) endpoint constant

throughout the interval (Fig. 1)

$$
\begin{array}{l} \pmb {h} _ {t} \approx e ^ {\Delta_ {t} A _ {t}} \pmb {h} _ {t - 1} + (\tau_ {t} - \tau_ {t - 1}) e ^ {(\tau_ {t} - \tau_ {t}) A _ {t}} \pmb {B} _ {t} x _ {t} \\ = e ^ {\Delta_ {t} A _ {t}} \boldsymbol {h} _ {t - 1} + \Delta_ {t} \boldsymbol {B} _ {t} x _ {t}. \tag {4} \\ \end{array}
$$

We call equation (4) the exponential-Euler discretization method, stemming from the exponential integration followed by Euler approximation. This derivation justifies the formulas used in Mamba-1/-2’s implementation.

Exponential-Trapezoidal (Mamba-3). However, Euler’s rule provides only a first-order approximation of the stateinput integral and its local truncation error scales as $O ( \Delta _ { t } ^ { 2 } )$ . In contrast, we introduce a generalized trapezoidal rule, which provides a second-order accurate approximation of the integral, offering improved accuracy over Euler’s rule. Specifically, it approximates the integral with a data-dependent, convex combination of both interval endpoints. This generalization extends the classical trapezoidal rule (Süli and Mayers 2003), which simply averages the interval endpoints (Figure 1).

Proposition 1 (Exponential-Trapezoidal Discretization). Approximating the state-input integral in equation (16) by the general trapezoidal rule yields the recurrence,

$$
\boldsymbol {h} _ {t} = e ^ {\Delta_ {t} A _ {t}} \boldsymbol {h} _ {t - 1} + (1 - \lambda_ {t}) \Delta_ {t} e ^ {\Delta_ {t} A _ {t}} \boldsymbol {B} _ {t - 1} x _ {t - 1} + \lambda_ {t} \Delta_ {t} \boldsymbol {B} _ {t} x _ {t}, \tag {5}
$$

$$
=: \alpha_ {t} \boldsymbol {h} _ {t - 1} + \beta_ {t} \boldsymbol {B} _ {t - 1} x _ {t - 1} + \gamma_ {t} \boldsymbol {B} _ {t} x _ {t}, \tag {6}
$$

where $\lambda _ { t } \in [ 0 , 1 ]$ is a data-dependent scalar, $\alpha _ { t } : = e ^ { \Delta _ { t } A _ { t } } , \beta _ { t } : = ( 1 - \lambda _ { t } ) \Delta _ { t } e ^ { \Delta _ { t } A _ { t } } , \gamma _ { t } : = \lambda _ { t } \Delta _ { t } .$

Remark 2 (Expressivity). The exponential-trapezoidal rule is a generalization of (a) the classical trapezoid rule, which is recovered when $\begin{array} { r } { \lambda _ { t } = \frac { 1 } { 2 } } \end{array}$ , and (b) Mamba-2’s Euler’s rule, which is recovered when $\lambda _ { t } = 1$ .

Remark 3 (Error Rate). This is a second-order discretization of the state-input integral and its error scales as $O ( \Delta _ { t } ^ { 3 } )$ under standard stability assumptions, provided that the trapezoidal parameter satisfies $\begin{array} { r } { \lambda _ { t } = \frac { 1 } { 2 } + O ( \Delta _ { t } ) } \end{array}$ . However, our ablations indicate that not enforcing this constraint is better for empirical performance. See Appendix A.2 and A.3 for details.

Our new discretization framework and the two instantiations, exponential-Euler and exponential-trapezoidal, are, to the best of our knowledge, novel for structured SSMs used in deep learning. Table 1 compares and summarizes canonical and commonly used discretization schemes for state space models.

# 3.1.2 Exponential-Trapezoidal Recurrence as an Implicit Convolution

Our generalized exponential-trapezoidal discretization is equivalent to applying a data-dependent convolution of size two on the state-input to the SSM. In particular, a normal SSM in recurrent form materializes the state-input ${ \pmb v } _ { t } = { \pmb B } _ { t } { \pmb x } _ { t }$ , then computes a linear recurrence $h _ { t } = \alpha _ { t } h _ { t - 1 } + \gamma _ { t } \pmb { v } _ { t }$ . In equation (6) we instead first apply a width-2 convolution on ${ \mathbf { } } v _ { t }$ (weighted by $\beta , \gamma )$ before passing it into the linear recurrence.

Remark 4 (Convolution Differences). There is a distinct difference between the “convolution” induced by exponentialtrapezoidal discretization and the standard short convolutions used by sequence models such as Mamba and GDN. Standard short convolutions are independent operations applied on $x _ { t }$ (and often $B _ { t } , C _ { t } )$ outside the core recurrence, while our new discretization can be interpreted as a convolution on the state-input $\mathbf { \delta } _ { B _ { t } x _ { t } }$ within the core recurrence.

# 3.1.3 Parallel Representation of Exponential-Trapezoidal Recurrence

Our new recurrence can be instantiated as a case of SSD and has a corresponding parallel form to equation (2). Expanding the state recurrence from $h _ { 0 } = \gamma _ { 0 } B _ { 0 } x _ { 0 }$ results in $\pmb { h } _ { T } = \alpha _ { T \cdots 2 } ( \gamma _ { 0 } \alpha _ { 1 } + \beta _ { 1 } ) B _ { 0 } x _ { 0 } + \cdot \cdot \cdot + \gamma _ { T } B _ { T } x _ { T }$ , where the SSM output is $_ { } { \bf { 3 } / } \mathrm { ~ } \mathrm { = ~ }$ $\alpha _ { T } . . . _ { 2 } ( \gamma _ { 0 } \alpha _ { 1 } + \beta _ { 1 } ) C _ { T } ^ { \top } B _ { 0 } x _ { 0 } + \cdot \cdot \cdot + \gamma _ { T } C _ { T } ^ { \top } B _ { T } x _ { T }$ . Unrolling these rows shows that the mask induced by the trapezoidal update is no longer a fixed averaging of endpoints (as in the classical trapezoid rule), but a data-dependent convex combination of the two interval endpoints.

Under the SSD framework (2) with parallel form $Y = ( L \odot C B ^ { \top } ) X$ , Mamba-3 corresponds to a mask L whose structure

is a 1-semiseparable matrix composed with a 2-band matrix:4

$$
\boldsymbol {L} = \left[ \begin{array}{c c c c c} \gamma_ {0} & & & & \\ (\gamma_ {0} \alpha_ {1} + \beta_ {1}) & \gamma_ {1} & & & \\ \alpha_ {2} (\gamma_ {0} \alpha_ {1} + \beta_ {1}) & (\gamma_ {1} \alpha_ {2} + \beta_ {2}) & \gamma_ {2} & & \\ \vdots & & & \ddots & \\ \alpha_ {T \dots 2} (\gamma_ {0} \alpha_ {1} + \beta_ {1}) & & & \dots & \gamma_ {T} \end{array} \right] = \left[ \begin{array}{c c c c c} 1 & & & & \\ \alpha_ {1} & 1 & & & \\ \alpha_ {2} \alpha_ {1} & \alpha_ {2} & 1 & & \\ \vdots & & & \ddots & \\ \alpha_ {T \dots 1} & & & \dots & 1 \end{array} \right] \left[ \begin{array}{c c c c c} \gamma_ {0} & & & & \\ \beta_ {1} & \gamma_ {1} & & & \\ 0 & \beta_ {2} & \gamma_ {2} & & \\ \vdots & & & \ddots & \\ 0 & & & \dots & \gamma_ {T} \end{array} \right]. (7)
$$

This parallel formulation enables the hardware-efficient matmul-focused calculation of the SSM output for training.

We note that the convolutional connection of Mamba-3 can also be seen through this parallel dual form, where multiplication by the 2-band matrix in equation (7) represents convolution with weights $\beta , \gamma$ . In Appendix A.1, we use the SSD tensor contraction machinery to prove that the parallel form is equivalent to a vanilla SSM with a state-input convolution.

Remark 5. The structured mask of Mamba-3 can be viewed as generalizing Mamba-2, which instead of the 2-band matrix has a diagonal matrix with $\gamma _ { t }$ only (3).

# 3.2 Complex-Valued SSMs

Modern SSMs are designed with efficiency as the central goal, motivated by the need to scale to larger models and longer sequences. For instance, successive architectures have progressively simplified the state-transition matrix: S4 (Gu, Goel, and Ré 2022) used complex-valued Normal Plus Low Rank (NPLR) matrices, Mamba (Gu and Dao 2024) reduced this to a diagonal of reals, and Mamba-2 (Dao and Gu 2024) further simplified it to a single scaled identity matrix. Although these simplifications largely maintain language modeling performance, recent works (Grazzi, Siems, Zela, et al. 2025; Merrill, Petty, and Sabharwal 2025; Sarrof, Veitsman, and Hahn 2024) have shown that the restriction to real, non-negative eigenvalue transitions degrades the capabilities of the model on simple state-tracking tasks—here referring primarily to the solvable-group regime (TC ) such as parity—which can be solved by a one-layer LSTM. This limitation, formalized in Theorem 1 of (Grazzi, Siems, Schrodi, et al. 2024), arises from restricting the eigenvalues of the transition matrix to real numbers, which cannot represent “rotational” hidden state dynamics. For instance, consider the parity function on binary inputs {0, 1}, defined as $\textstyle \sum _ { t } x _ { t }$ mod 2. This task can be performed using update: $\pmb { h } _ { t } = \pmb { R } ( \pi x _ { t } ) \pmb { h } _ { t - 1 }$ , where R(·) is a 2-D rotation matrix. Such rotational dynamics cannot be expressed with real eigenvalues.

# 3.2.1 Complex SSM with Exponential-Euler Discretization

To recover this capability, we begin with complex SSMs (8), which are capable of representing state-tracking dynamics. We show that, under discretization (Proposition 5), complex SSMs can be formulated as real SSMs with a block-diagonal transition matrix composed of $\mathbf { \bar { \rho } } _ { 2 \times 2 }$ rotation matrices (Proposition 2). We then show that this is equivalent to applying data-dependent rotary embeddings on both the input and output projections B, C respectively. This result establishes a theoretical connection between complex SSMs and data-dependent RoPE embeddings (Proposition 3). Finally, the “RoPE trick” used in Su et al. (2023) allows for an efficient implementation of complex-valued state-transition matrices with minimal computational overhead compared to real-valued SSMs.

Proposition 2 (Complex-to-Real SSM Equivalence). Consider a complex-valued SSM

$$
\dot {\boldsymbol {h}} (t) = \operatorname{Diag} (A (t) + i \boldsymbol {\theta} (t)) \left. \boldsymbol {h} (t) + (\boldsymbol {B} (t) + i \hat {\boldsymbol {B}} (t)) x (t), \right. \tag {8}
$$

$$
y (t) = \operatorname{Re} \left(\left(\boldsymbol {C} (t) + i \hat {\boldsymbol {C}} (t)\right) ^ {\top} \boldsymbol {h} (t)\right),
$$

where $\pmb { h } ( t ) \in \mathbb { C } ^ { N / 2 } , \pmb { \theta } ( t ) , \pmb { B } ( t ) , \pmb { \hat { B } } ( t ) , \pmb { C } ( t ) , \pmb { \hat { C } } ( t ) \in \mathbb { R } ^ { N / 2 }$ , and $x ( t ) , A ( t ) \in \mathbb { R } .$ Under exponential-Euler discretization, this system is equivalent to a real-valued SSM

$$
\boldsymbol {h} _ {t} = e ^ {\Delta_ {t} A _ {t}} \boldsymbol {R} _ {t} \boldsymbol {h} _ {t - 1} + \Delta_ {t} \boldsymbol {B} _ {t} x _ {t}, \tag {9}
$$

$$
\boldsymbol {y} _ {t} = \boldsymbol {C} _ {t} ^ {\top} \boldsymbol {h} _ {t},
$$

with state $\boldsymbol { h } _ { t } \in \mathbb { R } ^ { N }$ , projections

$$
\boldsymbol {B} _ {t} := \left[ \begin{array}{c} \boldsymbol {B} _ {t} \\ \hat {\boldsymbol {B}} _ {t} \end{array} \right] \in \mathbb {R} ^ {N}, \qquad \boldsymbol {C} _ {t} := \left[ \begin{array}{c} \boldsymbol {C} _ {t} \\ - \hat {\boldsymbol {C}} _ {t} \end{array} \right] \in \mathbb {R} ^ {N},
$$

and a transition matrix

$$
\boldsymbol {R} _ {t} := \text {Block} \Bigl (\{R (\Delta_ {t} \boldsymbol {\theta} _ {t} [ i ]) \} _ {i = 1} ^ {N / 2} \Bigr) \in \mathbb {R} ^ {N \times N}, \qquad R (\theta) := \left[ \begin{array}{c c} \cos (\theta) & - \sin (\theta) \\ \sin (\theta) & \cos (\theta) \end{array} \right].
$$

The proof is given in Appendix B.1.

Proposition 2 shows that the discretized complex SSM of state dimension $N / 2$ has an equivalent real SSM with doubled state dimension (?? ), and its transition matrix is a scalar decayed block-diagonal matrix of $2 \times 2$ data-dependent rotation matrices $( e ^ { \Delta _ { t } A _ { t } } R _ { t } )$ .

Proposition 3 (Complex SSM, Data-Dependent RoPE Equivalence). Under the notation established in Proposition $^ { 2 , }$ consider the real SSM defined in equation (9) unrolled for ?? time-steps. The output of the above SSM is equivalent to that of a vanilla scalar transition matrix-based SSM (4) with a data-dependent rotary embedding applied on the $_ { B , C }$ components of the SSM, as defined by:

$$
\boldsymbol {h} _ {t} = e ^ {\Delta_ {t} A _ {t}} \boldsymbol {h} _ {t - 1} + \left(\prod_ {i = 0} ^ {t} \boldsymbol {R} _ {i} ^ {\top}\right) \Delta_ {t} \boldsymbol {B} _ {t} x _ {t}, \quad y _ {t} = \left[ \left(\prod_ {i = 0} ^ {t} \boldsymbol {R} _ {i} ^ {\top}\right) \boldsymbol {C} _ {t} \right] ^ {\top} \boldsymbol {h} _ {t} \tag {10}
$$

where the matrix product represents right matrix multiplication, $\begin{array} { r } { e . g . , \prod _ { i = 0 } ^ { 1 } R _ { i } = R _ { 0 } R _ { 1 } } \end{array}$ . We refer to the usage of a transformed real-valued SSM to compute the complex SSM as the “RoPE trick.”

The proof is given in Appendix B.2.

To observe the connection of complex SSMs to RoPE embeddings, note that in the above proposition, the data-dependent rotations $\mathbf { } R _ { i }$ are aggregated across time-steps and applied to C, B, which, by the state space duality framework, correspond to the query (Q) and key (K) components of attention (Section 2.3). Analogously, vanilla RoPE (Su et al. 2023) applies data-independent rotation matrices, where the rotation angles follow a fixed frequency schedule $\mathbf { \theta } _ { \theta [ i ] } =$ 10000−2??/?? . $1 0 0 0 0 ^ { - 2 i \hat { / } N }$

# 3.2.2 Complex SSM with Exponential-Trapezoidal Discretization

After deriving the recurrence for complex SSMs with exponential-Euler discretization, the generalization to exponentialtrapezoidal discretization is similar. Proposition 4 provides the full recurrence with the RoPE trick for Mamba-3.

Proposition 4 (Rotary Embedding Equivalence with Exponential-Trapezoidal Discretization). Discretizing a complex SSM with the exponential-trapezoidal rule (Proposition 1) yields the recurrence

$$
\boldsymbol {h} _ {t} = \alpha_ {t} \boldsymbol {h} _ {t - 1} + \beta_ {t} \left(\prod_ {i = 0} ^ {t - 1} \boldsymbol {R} _ {i} ^ {\top}\right) \boldsymbol {B} _ {t - 1} x _ {t - 1} + \gamma_ {t} \left(\prod_ {i = 0} ^ {t} \boldsymbol {R} _ {i} ^ {\top}\right) \boldsymbol {B} _ {t} x _ {t},
$$

$$
y _ {t} = \left[ \left(\prod_ {i = 0} ^ {t} \boldsymbol {R} _ {i} ^ {\top}\right) \boldsymbol {C} _ {t} \right] ^ {\top} \boldsymbol {h} _ {t}. \tag {11}
$$

Here, $\scriptstyle { R _ { t } }$ is the block-diagonal rotation matrix defined in Proposition 2.

The proof is in Appendix B.3.

We empirically validate that our complex SSM, implemented via data-dependent RoPE, is capable of solving state-tracking tasks that real-valued SSMs with and without standard RoPE cannot (Table 5b), supporting theoretical claims.

# 3.3 Multi-Input, Multi-Output

Scaling test-time compute has opened new frontiers in model capability, such as agentic workflows, where inference takes up an increasing share of the overall compute budget. This has placed a renewed focus on inference efficiency of language models and spurred the adoption of SSMs and sub-quadratic layers which feature fixed-sized hidden states and thus offer lower compute and memory requirements. Although these new layers have a lower wall-clock time compared to Transformers, their decoding is heavily memory-bound, resulting in low hardware utilization. In this section, we use the SSM perspective to introduce a methodological refinement to the Mamba-3 recurrence that allows for increased model FLOPs without increasing decoding wall-clock time, resulting in a better model with the same decoding speed.

Table 2: Arithmetic Intensity for (a) SISO, (b) MIMO. The batch and head dimensions cancel out. The arithmetic intensity of MIMO increases linearly with rank $R ,$ enabling better hardware utilization during memory-bound phases like decode. Here ?? is the state size (expansion factor) and ?? is the head dimension. For Mamba-3, typically $R \ll N , P .$ . 

<table><tr><td>Input</td><td>Output</td><td>FLOPs</td><td>Arithmetic Intensity</td></tr><tr><td> $H_t : (N, P)$ </td><td> $y_t : (P)$ </td><td> $5NP - P$ </td><td rowspan="5"> $\frac{5NP - P}{2(1 + 2N + P + NP)}$  $\approx 2.5 = \Theta(1)$ </td></tr><tr><td> $x_t : (P)$ </td><td></td><td></td></tr><tr><td> $a_t : (1)$ </td><td></td><td></td></tr><tr><td> $b_t : (N)$ </td><td></td><td></td></tr><tr><td> $c_t : (N)$ </td><td></td><td></td></tr></table>

(a) SISO (2-byte data).

<table><tr><td>Input</td><td>Output</td><td>FLOPs</td><td>Arithmetic Intensity</td></tr><tr><td> $H_t : (N, P)$ </td><td> $y_t : (P, R)$ </td><td> $4NPR + NP - PR$ </td><td rowspan="5"> $\frac{4NPR + NP - PR}{2(1 + 2NR + PR + NP)}$  $= \Theta(\min(N, P, R))$  $= \Theta(R), R \ll N, P$ </td></tr><tr><td> $x_t : (P, R)$ </td><td></td><td></td></tr><tr><td> $a_t : (1)$ </td><td></td><td></td></tr><tr><td> $b_t : (N, R)$ </td><td></td><td></td></tr><tr><td> $c_t : (N, R)$ </td><td></td><td></td></tr></table>

(b) MIMO (2-byte data).

Decoding Arithmetic Intensity. To improve hardware efficiency, we need to consider the arithmetic intensity of token generation, defined as FLOPs divided by the number of input-output bytes for a given op. Since SSM decoding saturates the memory bandwidth with idle compute (i.e., being memory-bound), we would like to increase its arithmetic intensity to effectively overlay compute with memory I/O. More concretely, the arithmetic intensity for a single generation in Mamba is around 2.5 ops per byte (Table 2a), while the arithmetic intensity for bfloat16 matmul is about 295 ops per byte for NVIDIA H100-SXM5 (NVIDIA 2022). Consequently, SSM decoding falls far short of a compute-bound regime, and moreover it is not clear how one can adjust the existing parameters in Mamba to mitigate the lack of hardware efficiency. We note that this observation applies generally to other sub-quadratic models, such as causal linear attention.

From SISO to MIMO. Consider a single head of a typical SSM with head dimension $P ,$ which involves stacking the SISO recurrence $h _ { t } \gets \alpha _ { t } h _ { t - 1 } + \Delta _ { t } B _ { t } x _ { t }$ with ?? copies sharing the same $\alpha _ { t } , \Delta _ { t }$ and $\mathbf { } _ { \mathbf { } } \mathbf { } _ { \mathbf { } } \mathbf { } \mathbf { } _ { \mathbf { } } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } B _ { t } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf \Psi \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf \Psi \mathbf { } \mathbf { } \mathbf { } \mathbf \Psi \mathbf { } \mathbf { } \mathbf \Psi \mathbf { } \mathbf { } \mathbf \Psi \mathbf { } \mathbf { } \mathbf \Psi \mathbf { } \mathbf { } \mathbf \Psi \mathbf { } \mathbf { } \mathbf \Psi \mathbf { } \mathbf \Psi \mathbf { } \mathbf \Psi \Psi \mathbf { } \mathbf \Psi \mathbf { } \mathbf \Psi \mathbf { } \mathbf \Psi \mathbf { } \mathbf \Psi \mathbf { } \mathbf \mathbf { } \mathbf \Psi \mathbf \Psi \Psi \mathbf { } \mathbf \mathbf \Psi \Psi \mathbf { } \mathbf \mathbf \Psi \Psi \mathbf \Psi \Psi $ . The resulting broadcasted recurrence $h _ { t } \gets \alpha _ { t } h _ { t - 1 } + \Delta _ { t } B _ { t } x _ { t } ^ { \top }$ takes vector inputs $\bar { \boldsymbol { x } _ { t } } \in \mathbb { R } ^ { P }$ and has matrix-valued states $\boldsymbol { h } _ { t } \in \mathbb { R } ^ { N \times P }$ .

Note that the memory traffic (input and output size) is dominated by the state $h _ { t }$ , while the computation mainly comprises the outer product $B _ { t } { \pmb x } _ { t } ^ { \top }$ which has FLOPs proportional to ?? ??. By increasing the dimension of the latter terms, transforming $\hat { \boldsymbol B _ { t } } ^ { \setminus } \in \mathbb { R } ^ { N } \to \hat { \boldsymbol B _ { t } } \in \mathbb { R } ^ { N \times R }$ and $\pmb { x } _ { t } \in \mathsf { \bar { R } } ^ { P } \overset { \cdot } {  } \pmb { x } _ { t } \in \mathbb { R } ^ { P \times R }$ , the memory traffic does not significantly increase (for small ??) while the FLOPs consumed increase by a factor of ?? (Table 2a). Thus, this transformation increases the arithmetic intensity of the recurrence. Furthermore, the increase in arithmetic intensity is translated into practical gains, since the outer product $B _ { t } { \boldsymbol { x } } _ { t } ^ { \top }$ becomes a hardware-efficient matrix-matrix product (matmul), which is computed using fast tensor-cores, incurring only a marginal latency cost. As a result, the MIMO recurrence is more expressive than the original SISO recurrence, computing ??× more FLOPs while practically preserving the decoding speed.

For similar reasons, the computation of the output from the state, ${ \boldsymbol { y } } _ { t } \gets C _ { t } ^ { \top } { \boldsymbol { h } } _ { t }$ acquires an extra rank ?? by modifying the output projection as $C _ { t } \ \in \ \mathbb { R } ^ { N } \to C _ { t } \ \in \ \mathbb { R } ^ { \bar { N } \times R }$ . Overall, this transformation is equivalent to expanding the original single-input, single-output (SISO) recurrence to multi-input, multi-output (MIMO).

Training MIMO SSMs. While the MIMO formulation is motivated by inference efficiency, the training algorithms for SSMs (including our developments in Section 3.1, Section 3.2) have been typically developed for SISO models. We begin with the observation that MIMO SSMs can be expressed in terms of $R ^ { 2 }$ SISO SSMs, where ?? SISO SSMs sharing the same recurrence are summed for each of the ?? MIMO outputs. In particular, define $C _ { t } ^ { ( i ) } \in \mathbb { R } ^ { N } , B _ { t } ^ { ( j ) } \in \mathbb { R } ^ { N } , \pmb { x } _ { t } ^ { ( j ) } \in \mathbb { R } , \Delta _ { t } \in \mathbb { R }$

where $i , j \in \{ 0 , . . . , R - 1 \}$ , then we have,

$$
\boldsymbol {h} _ {t} ^ {(j)} \leftarrow \alpha_ {t} \boldsymbol {h} _ {t - 1} ^ {(j)} + \Delta_ {t} \boldsymbol {B} _ {t} ^ {(j)} \boldsymbol {x} _ {t} ^ {(j)} \tag {12}
$$

$$
\boldsymbol {h} _ {t} = \sum_ {j = 0} ^ {R - 1} \boldsymbol {h} _ {t} ^ {(j)} \tag {13}
$$

$$
\boldsymbol {y} _ {t} ^ {(i)} \leftarrow \left(\boldsymbol {C} _ {t} ^ {(i)}\right) ^ {\top} \boldsymbol {h} _ {t} \tag {14}
$$

$\begin{array} { r } { \mathrm { T h u s } , y _ { t } ^ { ( i ) } = \sum _ { j } { S S \mathsf { M } ( \alpha , \boldsymbol { \Lambda } , B ^ { ( j ) } , C ^ { ( i ) } , x ^ { ( j ) } ) } _ { t } , \mathrm { w h e r e } \ : S S \mathsf { M } \big ( \alpha , \boldsymbol { \Lambda } , B ^ { ( j ) } , C ^ { ( i ) } , x ^ { ( j ) } \big ) _ { t } : = \left( C _ { t } ^ { ( i ) } \right) ^ { \top } h _ { t } ^ { ( j ) } \ : \mathrm { w i t h } \ : h _ { t } ^ { ( j ) } \ : \mathrm { f r o m } \ : ( 1 2 ) . } \end{array}$

Furthermore, improvements to standard SISO-based SSM models can be directly applied to MIMO models as the underlying SISO training algorithms can be utilized as a black-box. This observation allows a MIMO model to be trained by invoking the SISO algorithm $R ^ { 2 }$ times as a black box in parallel. In contrast, when computed in the recurrent form, equation (12), (13), and (14) can be performed sequentially, incurring only an ??-times overhead relative to SISO SSMs (recall the discussion on MIMO decoding FLOPs).

Chunked Algorithm for MIMO SSMs. Many modern SISO recurrent models, including Mamba-2, are computed using a chunked algorithm, where the sequence is divided into chunks of length ??. Within each chunk, a parallel (but asymptotically slower) algorithm is applied, while a recurrence is computed across chunks. Chunked algorithms interpolate between two extremes: a fully parallel and a fully sequential algorithm. By exploiting this structure, we can reduce the training cost of MIMO SSMs to ?? times that of SISO SSMs. This idea also appears in the SSD framework—SSD applies a hardware-friendly quadratic algorithm within each chunk, while using the recurrent form across chunks, and shows that when the state and head dimensions are comparable, setting the chunk size to this dimension yields an overall lineartime algorithm. Specifically, SSD’s intra-chunk computation incurs $\left( 2 C ^ { 2 } N + 2 C ^ { 2 } P \right)$ FLOPs per chunk, giving a total of $\frac { T } { C } \left( 2 C ^ { 2 } \overleftarrow { N } + 2 C ^ { 2 } P \right) \ \overbar { \ } = \ 2 T C ( \overleftarrow { N } + P )$ . The inter-chunk computation incurs 4?? ???? + 2?? ?? FLOPs per chunk, for a total of $\begin{array} { r } { \frac { \bar { T } } { C } \big ( 4 N P C + 2 N P \big ) = 4 T N P + \frac { T } { C } 2 N P } \end{array}$ (ignoring negligible terms). Setting $C = P = N$ , the total FLOP count is $8 T N ^ { 2 }$ , which is linear in ?? .

The chunked algorithm for SSD can be naturally generalized into MIMO SSMs. In such a case, the FLOP counts of state projection $\pmb { B } \pmb { x } ^ { \top }$ and state emission $^ { C ^ { \top } h }$ increase by $R \times ,$ , while the FLOP count of the intrachunk component ${ \pmb C } ^ { \top } { \pmb B }$ increases by $R ^ { 2 } \times$ . As a result, the intra-chunk computation incurs $\begin{array} { r } { 2 \cdot \left( \frac { T } { C } ( C R ) ^ { 2 } N + \frac { T } { C } ( C R ) ^ { 2 } P \right) } \end{array}$ FLOPs and inter-chunk computation incurs $\textstyle { 4 \cdot { \frac { T } { C } } N P \left( C R \right) + 2 \cdot { \frac { T } { C } } N P }$ FLOPs. Thus, setting $C R = N = P$ yields a total FLOP count of $8 T R N ^ { 2 } ;$ , an ??-fold increase in FLOP count. Intuitively, setting MIMO chunk size as $\frac { 1 } { R }$ times the SISO chunk size, i $\begin{array} { r } { . . . , C _ { \mathrm { M I M O } }  \frac { 1 } { R } C _ { \mathrm { S I S O } } . } \end{array}$ , maintains the SISO intra-chunk FLOP count while increasing the number of chunks by a factor of $\cdot _  R , \}$ resulting in an overall ??-times increase in $\mathrm { F L O P }$ count instead of an $R ^ { 2 } { \cdot } \mathrm { t i m e s }$ increase while keeping the algorithm hardware-friendly.

The training speed of algorithms in practice depends on details of the kernel implementation strategy, architectural choices such as how the MIMO parameters are instantiated, and problem dimensions, but should be no more than ?? times slower. Our released Triton Mamba-3 SISO kernels are roughly on par with the Triton Mamba-2 kernels, and MIMO kernels only incur a slowdown of $2 \times$ when $R = 4 ,$ , as compute latency can be parallelized with memory movement. Table 6 benchmarks the prefill speed of various kernels which is equivalent to the forward pass of the training kernel.

MIMO Instantiation. Among various choices for MIMO parameterizations, Mamba-3’s approach achieves a balance that preserves the state size and number of SSMs of its SISO counterpart, while avoiding excessive growth in parameter count. The naive conversion of a SISO SSM to a rank ?? MIMO SSM would incur an $R \times$ increase in parameters as all projections that model the inputs to the SSM, B, C, x, would increase. Block-level components, such as the gate z (which so far has been ignored for simplicity) and output y projection would also be impacted. This influx in parameter count would be intractable at larger model scales. To counteract this, we make the following change. Mamba’s multi-value attention (MVA) head structure results in shared $_ { B , C }$ across heads, so these components’ projections can be directly converted to incorporate the new MIMO rank ?? with only a slight increase in parameter count from ???? to ???? ?? for the entire layer (recall ?? as the model dimension). However, the SSM input ${ \mathbf { } } x _ { t } ,$ , output ${ \mathbf { } } _ { { \mathbf { } } _ { 3 } } \mathbf { } _ { t }$ , and gate ${ \boldsymbol { z } } _ { t }$ are unique per head and therefore dominate the parameter count. Here, directly adjusting the projections would increase the parameter count from $D P$ to ?????? for each head. Instead, we keep the original SISO projection and element-wise scale each dimension of the projected output to size ?? with a learnable, data-independent vector, resulting in $D P + P R$ parameters for each head.

![](images/1f279eb98569be1b2a1233ea28baba1ca2098d7e2c1f47826b2d7057f6b02f17.jpg)

<details>
<summary>flowchart</summary>

```mermaid
graph TD
    A["Input Layer"] --> B["SSM"]
    B --> C["Conv"]
    C --> D["Output Layer"]
    D --> E["Output Layer"]
    F["N"] --> G["X"]
    G --> H["Y"]
    H --> I["X"]
    I --> J["B"]
    J --> K["C"]
    K --> L["Output Layer"]
    M["σ"] --> N["σ"]
    N --> O["Output Layer"]
    style A fill:#f9f,stroke:#333
    style D fill:#f9f,stroke:#333
    style F fill:#ccf,stroke:#333
    style G fill:#ccf,stroke:#333
    style H fill:#ccf,stroke:#333
    style I fill:#ccf,stroke:#333
    style J fill:#ccf,stroke:#333
    style K fill:#ccf,stroke:#333
    style L fill:#ccf,stroke:#333
    style M fill:#ccf,stroke:#333
    style N fill:#ccf,stroke:#333
    style O fill:#ccf,stroke:#333
```
</details>

Mamba-2 Block

![](images/73c5cfa69b1f161499bbc6e28a2e858e22fd633689452f8b2d4209127e1f8848.jpg)

<details>
<summary>flowchart</summary>

```mermaid
graph TD
    A["Input A"] --> SSM["SSM"]
    B["Input B"] --> SSM
    C["Input C"] --> RoPE["RoPE"]
    D["Input D"] --> RoPE
    E["Input E"] --> RoPE
    SSM -->|X| Y["Feedback Loop"]
    RoPE -->|Y| Y
    Y -->|σ| Output["Output σ"]
    style SSM fill:#f9f,stroke:#333
    style RoPE fill:#ccf,stroke:#333
    style Y fill:#cfc,stroke:#333
```
</details>

Mamba-3 Block

![](images/cb317d76e1fb998bbb99c56b1e7671c816520ed0ecb8ce79f26237e2b5da3f7e.jpg)  
Linear projection

![](images/0b4caca5e39a3aa210f382c33d31b0f095d97be31407c90856f8fb6bc2abd526.jpg)  
Sequence transformation

![](images/c958c9bfd7e5c41eb4d2688dea6a450e3c2cc0e88180512fd8ed8938feabab62.jpg)  
MIMO projection (optional)

![](images/be311b5ffcc05e006f652c45f8d526c58bf3a6470f32ede86274af55211bc2ee.jpg)  
Nonlinearity (activation, normalization, multiplication, etc.)

Figure 2: Contrasting Mamba-2 and Mamba-3 Architectures: Key updates include exponential-trapezoidal discretization, data-dependent RoPE embeddings, MIMO projections, QK normalization, and learnable biases.

This mitigates the multiplicative increase to a more reasonable additive parameter count increase. Appendix C details the parameterization, and all MIMO-variants in our paper are parameter-matched to their SISO counterparts by reducing the MLP width.

Remark 6. For simplicity, all discussion in this section was for simpler 2-term recurrences such as that arising from exponential-Euler discretization; the generalization to the 3-term exponential-trapezoidal recurrence is similar.

# 3.4 Mamba-3 Architecture

The overall architecture follows Llama (Grattafiori et al. 2024), alternating Mamba-3 and SwiGLU blocks with pre-norm. The Mamba-3 block retains the overall layout of its predecessor, while introducing several key modifications.

Updated SSM Recurrence. The SSD layer is replaced with the more expressive complex-valued exponential-trapezoidal SSM defined in Proposition 4. Mamba-3 employs the SISO SSM by default to enable fair comparisons with other SISO-like models, but its MIMO variant can be trained and deployed as a stronger alternative to baseline Mamba-3 (Table 3). Our SSM A is complex with both real and imaginary components produced by data-dependent projections. With Figure 2, this is partitioned into the real-valued ?? and imaginary-valued Θ; the former is passed into the SSD black box as in Mamba-2, while the latter is computed through the RoPE trick.

BC / QK Normalization. RMS normalizations are added following the B, C projection, mirroring the QKNorm commonly used in modern Transformers (Henry et al. 2020; Wortsman et al. 2023) and other recent linear models (Hu et al. 2025; S. Yang, Kautz, and Hatamizadeh 2025). We call this either BC normalization (BCNorm) or QK normalization (QKNorm) interchangeably. We find that BCNorm is also able to stabilize large-scale runs, resulting in the removal of the post-gate RMSNorm layer (introduced in Mamba-2 for stability) in our pure Mamba-3 models. However, in hybrid models, the removed RMSNorm layer is crucial for long-context extrapolation (Table 4).

B, C Biases. Similarly to Yu and Erichson (2025), which proved that adding channel-specific biases to B in a blockwise variant of Mamba-1 grants universal approximation capabilities, Mamba-3 incorporates learnable, head-specific, channelwise biases into the B and C components after the BCNorm.

Table 3: Downstream language modeling evaluations on models trained with 100B FineWeb-Edu tokens. Best results for each size are bolded, and second best are underlined, excluding Mamba-3 MIMO variants. All models are trained with the same procedure. Mamba-3 SISO outperforms Mamba-2 and others at every model scale, and the MIMO variant with rank ?? = 4 further improves modeling capabilities. 

<table><tr><td>Model</td><td>FW-Edu ppl ↓</td><td>LAMB. ppl ↓</td><td>LAMB. acc ↑</td><td>HellaS. acc_n ↑</td><td>PIQA acc ↑</td><td>Arc-E acc ↑</td><td>Arc-C acc_n ↑</td><td>WinoGr. acc ↑</td><td>OBQA acc ↑</td><td>Average acc ↑</td></tr><tr><td>Transformer-180M</td><td>16.89</td><td>45.0</td><td>32.5</td><td>39.0</td><td>67.1</td><td>59.8</td><td>27.9</td><td>51.2</td><td>21.8</td><td>42.8</td></tr><tr><td>GDN-180M</td><td>16.52</td><td>40.8</td><td>31.3</td><td>40.2</td><td>66.3</td><td>62.3</td><td>28.2</td><td>51.7</td><td>22.0</td><td>43.2</td></tr><tr><td>Mamba-2-180M</td><td>16.76</td><td>41.8</td><td>30.9</td><td>40.1</td><td>66.8</td><td>60.1</td><td>27.3</td><td>52.0</td><td>23.2</td><td>42.9</td></tr><tr><td>Mamba-3-SISO-180M</td><td>16.59</td><td>37.7</td><td>32.5</td><td>40.8</td><td>66.1</td><td>61.5</td><td>27.9</td><td>52.0</td><td>22.8</td><td>43.4</td></tr><tr><td>Mamba-3-MIMO-180M</td><td>16.46</td><td>32.1</td><td>34.0</td><td>41.0</td><td>66.7</td><td>60.6</td><td>27.7</td><td>52.9</td><td>22.0</td><td>43.5</td></tr><tr><td>Transformer-440M</td><td>13.03</td><td>21.2</td><td>41.7</td><td>50.5</td><td>69.9</td><td>67.6</td><td>34.6</td><td>56.7</td><td>26.0</td><td>49.6</td></tr><tr><td>GDN-440M</td><td>13.01</td><td>18.0</td><td>41.9</td><td>50.9</td><td>70.0</td><td>67.0</td><td>34.6</td><td>56.1</td><td>27.6</td><td>49.7</td></tr><tr><td>Mamba-2-440M</td><td>13.00</td><td>19.6</td><td>40.8</td><td>51.7</td><td>70.6</td><td>68.8</td><td>35.0</td><td>54.1</td><td>26.0</td><td>49.6</td></tr><tr><td>Mamba-3-SISO-440M</td><td>12.87</td><td>19.6</td><td>40.2</td><td>51.7</td><td>71.9</td><td>68.9</td><td>34.4</td><td>55.8</td><td>26.0</td><td>49.8</td></tr><tr><td>Mamba-3-MIMO-440M</td><td>12.72</td><td>17.1</td><td>43.4</td><td>52.8</td><td>70.8</td><td>69.6</td><td>35.6</td><td>56.3</td><td>28.4</td><td>51.0</td></tr><tr><td>Transformer-880M</td><td>11.42</td><td>15.0</td><td>44.7</td><td>57.2</td><td>72.6</td><td>71.6</td><td>39.2</td><td>57.7</td><td>26.8</td><td>52.8</td></tr><tr><td>GDN-880M</td><td>11.37</td><td>12.9</td><td>47.6</td><td>57.3</td><td>73.3</td><td>71.4</td><td>38.7</td><td>58.8</td><td>28.6</td><td>53.7</td></tr><tr><td>Mamba-2-880M</td><td>11.35</td><td>13.8</td><td>45.0</td><td>58.1</td><td>72.5</td><td>72.3</td><td>38.7</td><td>56.8</td><td>30.2</td><td>53.4</td></tr><tr><td>Mamba-3-SISO-880M</td><td>11.23</td><td>12.9</td><td>47.2</td><td>58.8</td><td>73.6</td><td>72.7</td><td>40.2</td><td>58.4</td><td>30.0</td><td>54.4</td></tr><tr><td>Mamba-3-MIMO-880M</td><td>11.11</td><td>11.8</td><td>49.5</td><td>59.2</td><td>73.7</td><td>74.7</td><td>41.2</td><td>59.9</td><td>28.6</td><td>55.3</td></tr><tr><td>Transformer-1.5B</td><td>10.51</td><td>11.1</td><td>50.3</td><td>60.6</td><td>73.8</td><td>74.0</td><td>40.4</td><td>58.7</td><td>29.6</td><td>55.4</td></tr><tr><td>GDN-1.5B</td><td>10.45</td><td>10.9</td><td>49.2</td><td>61.3</td><td>74.3</td><td>75.3</td><td>41.2</td><td>58.0</td><td>31.6</td><td>55.8</td></tr><tr><td>Mamba-2-1.5B</td><td>10.47</td><td>12.0</td><td>47.8</td><td>61.4</td><td>73.6</td><td>75.3</td><td>41.8</td><td>57.5</td><td>32.6</td><td>55.7</td></tr><tr><td>Mamba-3-SISO-1.5B</td><td>10.35</td><td>10.9</td><td>49.4</td><td>61.9</td><td>73.6</td><td>75.9</td><td>42.7</td><td>59.4</td><td>32.0</td><td>56.4</td></tr><tr><td>Mamba-3-MIMO-1.5B</td><td>10.24</td><td>10.2</td><td>51.7</td><td>62.3</td><td>75.3</td><td>76.5</td><td>44.5</td><td>60.6</td><td>32.6</td><td>57.6</td></tr></table>

We hypothesize that these biases also induce a convolution-like behavior in the model. Specifically, adding biases to B and C introduces data-independent components into SSMs that function more similarly to convolutions. Ablations on the bias parameterization are located in Appendix F.

The combination of data-independent bias parameters, together with exponential-trapezoidal discretization (which itself induces a convolution on the state-input), is empirically able to obviate the short causal convolution and its accompanying activation function present in Mamba-2 and most modern recurrent models (Section 4.2).

# 4 Empirical Validation

We empirically validate our SSM-centric methodological changes through the Mamba-3 model on a host of synthetic and real-world tasks. Section 4.1 evaluates Mamba-3 on language modeling and retrieval-based tasks. Section 4.2 ablates the effect of our new SSM components such as discretization and complex transitions. Section 4.3 explores the inference efficiency of the Mamba-3 family and MIMO Mamba-3’s benefits over the SISO variant under fixed inference compute, and Section 4.4 benchmarks the performance of our Mamba-3 training and inference kernels.

# 4.1 Language Modeling

All models are pretrained with 100B tokens of the FineWeb-Edu dataset (Penedo et al. 2024) with the Llama-3.1 tokenizer (Grattafiori et al. 2024) at a 2K context length with the same standard training protocol. Training and evaluation details can be found in Appendix D.

Across all four model scales, Mamba-3 outperforms popular baselines at various downstream tasks (Table 3). We highlight that Mamba-3 does not utilize the external short convolution that has been empirically identified as an important component in many performant linear models (Allen-Zhu 2025; Gu and Dao 2024; S. Yang, Kautz, and Hatamizadeh 2025).

# 4.1.1 MIMO

We aim to further verify the gain from MIMO by investigating its language-modeling capabilities by training MIMO models with rank ?? = 4 under the same settings. To ensure that the total parameter count is comparable to SISO-based models, we decrease the inner dimension of the MLP layers in MIMO models to compensate for the increase due to the MIMO projections. In the 1.5B-parameter models, for instance, the MLP inner dimension is reduced by only 6.6%, from 4096 to 3824. See Appendix C for more details.

On both validation perplexity and our suite of language evaluation tasks (Table 3), we see significant gains when moving from SISO to MIMO for our Mamba-3 models. Namely, we achieve a significant perplexity gain of 0.11 on the 1.5B models, and Figure 3 illustrates the downward shift in our validation loss. On the language evaluation front, we see gains on most tasks when compared to SISO, resulting in an average gain of 1.2 percentage points over SISO.

# 4.1.2 Retrieval Capabilities

Beyond standard language modeling, an important measure for linear models is their retrieval ability—how well they can recall information from earlier in the sequence (A. Arora et al. 2025; S. Arora, Eyuboglu, et al. 2025). Unlike attention models, which can freely revisit past context with the growing KV cache, linear models must compress context into a fixed-size state. This trade-off is reflected in the Transformer baseline’s substantially stronger retrieval scores. To evaluate Mamba-3 under this lens, Table 4 compares it against baselines on both real-world and synthetic needle-in-ahaystack (NIAH) tasks (Hsieh et al. 2024), using our pretrained 1.5B models from Section 4.1. We restrict the task sequence length to 2K tokens to match the training setup and adopt the cloze-style format for our real-world tasks to mirror the next-token-prediction objective, following S. Arora, Eyuboglu, et al. (2025) and S. Arora, Timalsina, et al. (2024).

Mamba-3 is competitive on real-world associative recall and question-answering (TQA, SQuAD) but struggles when extracting information from semi-structured or unstructured data (SWDE, FDA). On synthetic NIAH tasks, however, Mamba-3 surpasses or matches baselines on most cases and notably demonstrates markedly better out-of-distribution retrieval abilities than its Mamba-2 predecessor.

Improving Retrieval with Hybrid Models. Because of the natural retrieval-based weaknesses of fixed state-size, we predict that linear layers will be predominantly used in hybrid architectures that mitigate this downside with quadratic selfattention layers. To evaluate how Mamba-3 performs within this architectural paradigm, we train our hybrid models at the same scale in an interleaving fashion with a 5:1 ratio of linear layer to NoPE self-attention (B. Yang et al. 2025). As seen in prior work (Waleffe et al. 2024), hybrid models outperform the Transformer baseline. We find that the reintroduction of the pre-output projection RMSNorm (pre-gate, grouped RMSNorm in Table 4) to the Mamba-3 layer improves the length generalization retrieval abilities at the slight cost of in-context, real-world retrieval tasks and is highly competitive as a linear sequence mixing backbone when mixed with self-attention. However, the ideal norm type (grouped vs default) and its placement (pre- vs post-gate) is still unclear due to competing tradeoffs (Appendix E, Table 9), as we find that hybrid models and their exact characteristics and dynamics are complex and oftentimes unintuitive, a point echoed in recent works such as Cabannes et al. (2025).

# 4.2 SSM Methodology Ablations

Table 5a ablates the changes that Mamba-3 introduces to core SSM components, mainly the introduction of BC bias and exponential-trapezoidal discretization. We report the pretraining test perplexity on models at the 440M scale, trained for Chinchilla optimal tokens. We find that the bias and exponential-trapezoidal SSM synergize well and make the short convolution utilized by many current linear models redundant.

We empirically demonstrate that data-dependent RoPE in Mamba-3 enables state tracking. Following Grazzi, Siems, Zela, et al. (2025), we evaluate on tasks from the Chomsky hierarchy—Parity, Modular Arithmetic (without brackets), and Modular Arithmetic (with brackets)—and report scaled accuracies in Table 5b. Mamba-3 solves Parity and Modular Arithmetic (without brackets), and nearly closes the accuracy gap on Modular Arithmetic (with brackets). In contrast, Mamba-3 without RoPE, Mamba-3 with standard RoPE (Su et al. 2023), and Mamba-2 fail to learn these tasks. We use the state-trackingenabled variant of GDN and observe that Mamba-3 is competitive—matching parity and approaching its performance on both modular-arithmetic tasks. Experimental settings are covered in Appendix D.

Table 4: Retrieval capabilities measured by a mixture of real-world and synthetic retrieval tasks. Real-world retrieval tasks utilize cloze variants of the original datasets and are truncated to 2K length. Mamba-3 demonstrates strong associative recall, question-answering, and length generalization on needle-in-a-haystack (NIAH), but suffers with information extraction of semi-structured and unstructured data. The Transformer baseline uses RoPE which may explain its length generalization issues, and hybrid models utilize NoPE (no positional embeddings). We find a pre-gate, grouped RMSNorm can be added to Mamba-3 SISO hybrid models to improve the length generalization of the NIAH tasks at a slight decrease in real-world retrieval performance. 

<table><tr><td colspan="2">Model (1.5B)</td><td>SWDE</td><td>SQD.</td><td>FDA</td><td>TQA</td><td>NQ</td><td>Drop</td><td colspan="3">NIAH-Single-1</td><td colspan="3">NIAH-Single-2</td><td colspan="3">NIAH-Single-3</td></tr><tr><td colspan="2">Context Length</td><td></td><td></td><td>2048</td><td></td><td></td><td></td><td>1024</td><td>2048</td><td>4096</td><td>1024</td><td>2048</td><td>4096</td><td>1024</td><td>2048</td><td>4096</td></tr><tr><td rowspan="5">Pure</td><td>Transformer</td><td>48.9</td><td>46.6</td><td>58.4</td><td>67.5</td><td>31.7</td><td>26.4</td><td>100.0</td><td>100.0</td><td>0.0</td><td>92.2</td><td>100.0</td><td>0.0</td><td>98.6</td><td>99.4</td><td>0.0</td></tr><tr><td>GDN</td><td>32.7</td><td> $\underline{40.0}$ </td><td>28.3</td><td>63.5</td><td> $\underline{25.7}$ </td><td>24.5</td><td>100.0</td><td>100.0</td><td>99.8</td><td>100.0</td><td> $\underline{93.8}$ </td><td> $\underline{49.8}$ </td><td>83.8</td><td>68.4</td><td>34.2</td></tr><tr><td>Mamba-2</td><td> $\underline{30.7}$ </td><td>39.1</td><td> $\underline{23.7}$ </td><td> $\underline{64.3}$ </td><td>25.1</td><td>28.5</td><td>100.0</td><td>99.6</td><td>62.0</td><td>100.0</td><td>53.8</td><td>11.8</td><td>95.8</td><td>87.4</td><td>13.4</td></tr><tr><td>Mamba-3 SISO</td><td>28.5</td><td>40.1</td><td>23.4</td><td>64.5</td><td>26.5</td><td>27.4</td><td>100.0</td><td>100.0</td><td>88.2</td><td>100.0</td><td>95.4</td><td>50.6</td><td> $\underline{92.4}$ </td><td>81.4</td><td>34.2</td></tr><tr><td>Mamba-3 MIMO</td><td>36.3</td><td>41.7</td><td>29.3</td><td>64.5</td><td> $\underline{26.2}$ </td><td>26.3</td><td>100.0</td><td>100.0</td><td> $\underline{93.0}$ </td><td>100.0</td><td>86.0</td><td>40.4</td><td>95.8</td><td> $\underline{84.4}$ </td><td>25.6</td></tr><tr><td rowspan="4">Hybrid</td><td>GDN</td><td>54.6</td><td>48.4</td><td>58.8</td><td>64.9</td><td>32.7</td><td>30.0</td><td>100.0</td><td>100.0</td><td> $\underline{71.4}$ </td><td>99.6</td><td>100.0</td><td> $\underline{60.2}$ </td><td>70.0</td><td>96.2</td><td> $\underline{24.0}$ </td></tr><tr><td>Mamba-2</td><td>58.2</td><td>45.6</td><td>71.0</td><td>66.1</td><td>33.4</td><td>28.1</td><td>100.0</td><td>100.0</td><td>3.2</td><td>99.6</td><td>98.8</td><td>0.0</td><td>98.2</td><td> $\underline{98.0}$ </td><td>0.0</td></tr><tr><td>Mamba-3 SISO</td><td> $\underline{58.5}$ </td><td>47.0</td><td> $\underline{65.9}$ </td><td>64.8</td><td>33.4</td><td>27.0</td><td>100.0</td><td>100.0</td><td>36.2</td><td>100.0</td><td>100.0</td><td>9.4</td><td>99.8</td><td>100.0</td><td>8.8</td></tr><tr><td>Mamba-3 SISO Norm*</td><td> $\underline{58.6}$ </td><td> $\underline{47.3}$ </td><td>52.4</td><td> $\underline{65.7}$ </td><td>33.3</td><td> $\underline{28.5}$ </td><td>100.0</td><td>100.0</td><td>100.0</td><td>100.0</td><td>100.0</td><td>96.0</td><td>99.8</td><td>97.2</td><td>56.8</td></tr></table>

Table 5: Left: Ablations on core modeling components of Mamba-3 SISO, results on test split of dataset. Right: Formal language evaluation (scaled accuracy, %). Higher is better. SISO models are trained on short sequences and evaluated on longer lengths to test length generalization. For GDN we report the variant with eigenvalue range [−1, 1].

<table><tr><td>Model Variant</td><td>ppl ↓</td></tr><tr><td>Mamba-3 – bias – trap</td><td>16.68</td></tr><tr><td>Mamba-3 – bias</td><td>16.49</td></tr><tr><td>Mamba-3</td><td>15.72</td></tr><tr><td>Mamba-3 + conv</td><td>15.85</td></tr></table>

(a) Component ablation at 440M scale. A combination of our BC bias and exponential-trapezoidal discretization makes the ubiquitous short convolution optional.

<table><tr><td>Model</td><td>Parity ↑</td><td>Arith. w/o brackets ↑</td><td>Arith. w/ brackets ↑</td></tr><tr><td>Mamba-3</td><td>100.00</td><td>98.51</td><td>87.75</td></tr><tr><td>Mamba-3 (w/ Std. RoPE)</td><td>1.56</td><td>20.70</td><td>2.62</td></tr><tr><td>Mamba-3 (w/o RoPE)</td><td>2.27</td><td>1.49</td><td>0.72</td></tr><tr><td>Mamba-2</td><td>0.90</td><td>47.81</td><td>0.88</td></tr><tr><td>GDN [-1,1]</td><td>100.00</td><td>99.25</td><td>93.50</td></tr></table>

(b) Performance comparison on formal language tasks. Results show that unlike Mamba-2, Mamba-3 features state-tracking ability stemming from data-dependent RoPE embeddings.

# 4.3 Inference Efficiency to Performance Tradeoff

As $d _ { \mathrm { s t a t e } }$ governs the decode runtime for the sub-quadratic models considered in this paper (Section 3.3), we use it as a proxy for inference speed. By plotting the validation perplexity (a proxy for model performance) as a function of $\dot { d } _ { \mathrm { s t a t e } } ,$ we aim to formulate a holistic picture about how sub-quadratic models can trade off performance with inference speed.

Figure 3 shows such a Pareto frontier for the Mamba models considered in this paper. For each data point, we train a 440M parameter model to 2× Chinchilla optimal tokens on the Fineweb-Edu dataset, where the model is configured with a $d _ { \mathrm { s t a t e } }$ of {16, 32, 64, 128}. As expected, we observe an inverse correlation between validation loss and $d _ { \mathrm { s t a t e } }$ . Moreover, there is a general downward shift on the Pareto frontier moving from Mamba-2 to Mamba-3, indicating a stronger model: in this setting, Mamba-3 with 2× smaller state size achieves better pretraining perplexity than its Mamba-2 counterpart, resulting in a faster model with the same quality or a better model for the same speed.

A further downward shift is observed when moving from the SISO variant of Mamba-3 to the MIMO variant of Mamba-3 (where we set the MIMO rank ?? = 4 and decrease the MLP inner dimension to parameter match the SISO variants).

We expand the comparison to include the GDN baseline in Appendix E, Figure 6, which also shows Mamba-3 comparing favorably to GDN.

![](images/94932b073925557a6549813318a28fa7bb68a7d1a47ee775c303cf04d36a21cb.jpg)

<details>
<summary>line</summary>

| Relative Total State Size | Mamba-2 | Mamba-3 | Mamba-3 MIMO |
| ------------------------- | ------- | ------- | ------------ |
| 10^4                      | 15.2    | 15.1    | 14.7         |
| 10^5                      | 15.0    | 14.8    | 14.6         |
| 10^6                      | 14.9    | 14.7    | 14.4         |
| 10^7                      | 14.7    | 14.6    | 14.4         |
</details>

Figure 3: Exploration of state size (inference speed proxy) versus pretraining perplexity (performance proxy) across different Mamba variants. Mamba-3 improves the Pareto frontier compared to previous recurrent SISO models, while incorporating MIMO further shifts the frontier through better modeling performance without increasing state size.

<table><tr><td rowspan="2">Model</td><td colspan="2">FP32</td><td colspan="2">BF16</td></tr><tr><td> $d_{\text{state}} = 64$ </td><td> $d_{\text{state}} = 128$ </td><td> $d_{\text{state}} = 64$ </td><td> $d_{\text{state}} = 128$ </td></tr><tr><td>Mamba-2</td><td>0.295</td><td>0.409</td><td>0.127</td><td>0.203</td></tr><tr><td>GDN</td><td>0.344</td><td>0.423</td><td>0.176</td><td>0.257</td></tr><tr><td>Mamba-3 (SISO)</td><td>0.310</td><td>0.399</td><td>0.110</td><td>0.156</td></tr><tr><td>Mamba-3 (MIMO)</td><td>0.333</td><td>0.431</td><td>0.137</td><td>0.179</td></tr></table>

Table 6: Kernel latency (in milliseconds) comparison across models, precision, and $d _ { \mathrm { s t a t e } }$ values. Mamba-3 introduces minimal overhead compared to Mamba-2 and features highly efficient practical implementations. Our Mamba-3 SISO kernels are faster than reference Mamba-2 and GDN kernels at the commonly used bf $6 , d _ { \mathrm { s t a t e } } = 1 2 8$ setting. Mamba-3 MIMO (?? = 4) incurs little additional cost compared to SISO.

Table 7: Prefill and Prefill+Decode latency across sequence lengths. Mamba-3 adds minimal overhead to its forward-pass and retains competitive decode latencies. Details in Appendix G. 

<table><tr><td rowspan="2">Model</td><td colspan="2">512 tokens</td><td colspan="2">1024 tokens</td><td colspan="2">2048 tokens</td><td colspan="2">4096 tokens</td><td colspan="2">16384 tokens</td></tr><tr><td>Prefill</td><td>Prefill+Dec</td><td>Prefill</td><td>Prefill+Dec</td><td>Prefill</td><td>Prefill+Dec</td><td>Prefill</td><td>Prefill+Dec</td><td>Prefill</td><td>Prefill+Dec</td></tr><tr><td>vLLM (Llama-3.2-1B)</td><td>0.26</td><td>4.45</td><td>0.52</td><td>9.60</td><td>1.08</td><td>20.37</td><td>2.08</td><td>58.64</td><td>12.17</td><td>976.50</td></tr><tr><td>Gated DeltaNet</td><td>0.51</td><td>4.56</td><td>1.01</td><td>9.11</td><td>2.01</td><td>18.22</td><td>4.00</td><td>36.41</td><td>16.21</td><td>145.87</td></tr><tr><td>Mamba-2</td><td>0.51</td><td>4.66</td><td>1.02</td><td>9.32</td><td>2.02</td><td>18.62</td><td>4.02</td><td>37.22</td><td>16.22</td><td>149.02</td></tr><tr><td>Mamba-3 (SISO)</td><td>0.51</td><td>4.39</td><td>1.01</td><td>8.78</td><td>2.02</td><td>17.57</td><td>4.01</td><td>35.11</td><td>16.22</td><td>140.61</td></tr><tr><td>Mamba-3 (MIMO R = 4)</td><td>0.60</td><td>4.74</td><td>1.21</td><td>9.48</td><td>2.42</td><td>18.96</td><td>4.76</td><td>37.85</td><td>19.44</td><td>151.81</td></tr></table>

# 4.4 Fast Mamba-3 Kernels

We complement Mamba-3’s methodological advances with optimized kernels that deliver fast inference in practical settings. We implement a new series of inference kernels for Mamba-3—using Triton for the forward (prefill) path and CuTe DSL for decode—and compare their per-token decode latency against the released Triton kernels for Mamba-2 and GDN in Table $6 . ^ { 5 }$ The evaluation measures a single decode step at batch size 128 on a single H100 for both FP32 and BF16 datatypes; models are 1.5B parameters with model dimension 2048 and state dimension ∈ {64, 128}. Across all configurations, SISO achieves the lowest latency amongst baselines. MIMO, with its higher arithmetic intensity, increases the decoding FLOPs without significantly increasing decode runtime. Our benchmarks indicate that our CuTe DSL decode implementation is competitive and that the additional components of Mamba-3 (exponential-trapezoidal update, complex-valued state, and MIMO projections) are lightweight. This supports our overall inference-first perspective: Mamba-3 admits a simple, low-latency implementation while providing strong empirical performance.

Table 7 benchmarks both end-to-end latency across different decoding sequence length and prefill time for the same sequence length. The decode time is consistent with Table 6, where Mamba-3 (SISO) is fastest; Mamba-3 (MIMO) is on par with Mamba-2; and all linear methods are faster than optimized attention as sequence length grows. We also see that MIMO incurs a moderate overhead for prefill, as discussed in Section 3.3. Details of the benchmark are in Appendix G.

# 5 Related Work

# 5.1 Linear-Time Sequence Mixers

A growing body of work seeks to replace the quadratic softmax-based attention mechanism (Bahdanau, Cho, and Bengio 2014; Vaswani et al. 2017) with linear runtime alternatives. Prominent approaches can be categorized under three broad frameworks: linear attention, test-time training, and state space models.

Many nascent linear attention (LA) models aimed to approximate softmax attention through kernel feature maps (Choromanski et al. 2022; Katharopoulos et al. 2020), while recent models have discarded the feature maps for raw dot-products between queries and keys, modulated by decays or masks (Yutao Sun et al. 2023; S. Yang, B. Wang, Shen, et al. 2024). More recently, fast-weight programmers Schlag, Irie, and Schmidhuber (2021) that modulate the state memory with key-value pairs have also fallen under the umbrella term “linear attention.” S. Yang, Kautz, and Hatamizadeh (2025) and S. Yang, B. Wang, Y. Zhang, et al. (2025) originated from this line of work and enhanced traditional linear attention by replacing the additive memory update with a delta-rule recurrence. This has further spurred on a host of work improving the efficiency and capabilities of linear models built on the delta rule (Hu et al. 2025; Kimi Team et al. 2025).

A parallel line of test-time training (TTT) or test-time regression (TTR) work views sequence modeling as an online learning task during inference. Here, the recurrent state represents a compressed summary of past inputs, and recurrent steps update the state to memorize new information (Yu Sun et al. 2025; Tandon et al. 2025; T. Zhang et al. 2025). Equivalently, these methods can be viewed as optimization of a global regression objective, and recurrent state updates represent iterative optimization procedures such as variants of gradient descent (K. A. Wang, Shi, and Fox 2025).

Structured state space models (SSMs) are another view of modern recurrent models inspired by classical signal processing and dynamical systems. Early versions of SSMs such as S4 (Gu, Goel, and Ré 2022; Gupta, Gu, and Berant 2022; Smith, Warrington, and Linderman 2023) used linear time invariant (LTI) layers with structured state transition matrices, for example diagonal or low-rank plus diagonal, to facilitate efficient computation and stable learning of long-context tasks (Gu, Goel, and Ré 2022; Gupta, Gu, and Berant 2022; Smith, Warrington, and Linderman 2023). The introduction of time-varying, input-dependent selectivity to SSMs in Mamba-1 (Gu and Dao 2024) reduced the disparity between self-attention and linear models on information-dense modalities, notably language modeling. Subsequently, Mamba-2 (Dao and Gu 2024) formalized the connection between SSMs and (linear) attention through the structured state space duality (SSD) that we build on in this work.

# 5.2 State Tracking and Complex State Space Models

Expressivity and State Tracking. Recent work characterizes the types of state that recurrent, constant-memory mixers can maintain, revealing algorithmic deficiencies in previous SSM-based models. Merrill, Petty, and Sabharwal (2025) show that under finite precision, practical SSMs collapse to $\mathrm { T C } ^ { 0 }$ , leading to failures on tasks like permutation composition over $S _ { 5 }$ unless the primitive is extended. Similarly, Yu and Erichson (2025) prove that a single-layer Mamba is not a universal approximator. Several modifications have been proposed to improve expressivity. For instance, the same work shows that a block-biased variant regains the universal approximation property with only minor changes, either through block decomposition or a channel-specific bias. Allowing negative eigenvalues or non-triangular transitions enables linear RNNs—including diagonal and Householder/DeltaNet forms—to capture parity and, under mild assumptions, regular languages (Grazzi, Siems, Zela, et al. 2025). Complex-valued parameterizations provide another avenue for enhanced expressivity.

Complex State Space Models. Structured SSMs prior to Mamba were frequently complex-valued, rooted in traditional SSM theory. They also generally excelled in domains such as vision and audio, which have explicit frequency-based information content, rather than language. While some models such as H3 (Fu et al. 2023), RetNet (Yutao Sun et al. 2023), and Megalodon (Ma et al. 2024) kept complex-valued SSMs while targeting language modeling, they still noticeably underperformed Transformers.

Additionally, because these models were LTI and were computed using very different algorithms (in particular, convolutions or explicit recurrence) than modern selective SSMs such as Mamba, they generally did not use the RoPE trick to handle the complex part. An exception is RetNet, which introduced a model in between linear attention and Mamba-2 that used constant scalar decays (as opposed to no decay in LA and data-dependent decay in Mamba-2) with an additional constant complex phase that was implemented through RoPE.

In general, complex numbers have been empirically found to be unhelpful for language modeling, and hence were phased out in Mamba-1 and successors, including parallel lines of work on linear attention and test-time training. Mamba-3 represents the first modern recurrent model with complex-valued state transitions, which were introduced for specific purposes of increasing expressivity and state-tracking ability. By incorporating the RoPE trick, this represents, to the best of our knowledge, the first usage of data-dependent RoPE grounded in theoretical motivations.

# 5.3 Multi-Input, Multi-Output

S4 (Gu, Goel, and Ré 2022) is a single-input, single-output LTI system where each dimension of the input was assigned its own independent SSM. Such SISO models have a significantly larger recurrent state than classical RNNs, and necessitated more complicated mathematical machinery to compute them efficiently. Aiming to simplify the model, S5 (Smith, Warrington, and Linderman 2023) and LRU (Orvieto et al. 2023) replaced the set of SISO SSMs with a multi-input, multi-output SSM applied directly on the entire vectorized input. This change reduced the effective state capacity but enabled an alternate computation path by directly computing the recurrence with a parallel scan. While this trade-off between state capacity and modeling performance was less pronounced in LTI models, Mamba-1 (S6) (Gu and Dao 2024) and Mamba-2 (Dao and Gu 2024) returned to the SISO system due to the importance of a large state size in the time-varying setting. The computational bottleneck associated with the increased state size was addressed with a hardware-aware parallel scan algorithm for Mamba-1 and a matrix multiplication-based algorithm for Mamba-2.

The introduction of MIMO to Mamba-3 significantly diverges from prior work. Unlike previous MIMO models, which aimed to simplify training algorithms at the cost of slightly reduced expressivity, Mamba-3’s MIMO structure is motivated to increase modeling power while preserving inference efficiency. Accordingly, its state expansion is kept at Mamba-1/-2 levels to maintain modeling capabilities while trading off additional training compute.

# 5.4 The State Space Model Viewpoint

Although modern recurrent models have several different viewpoints that largely converge (Section 5.1), each framework has slightly different interpretations and motivations that can lead to different design spaces and extensions. In particular, linear attention and test-time training are more closely related and can perhaps be lumped together under a framework of associative memory that explicitly aims to memorize input data through “key-value” stores; either through approximations to the canonical KV method (i.e., quadratic attention) in LA, or by minimizing soft optimization objectives in TTT. On the other hand, state space models have a different lineage, as reflected both in terminology (e.g., ??, ??, ??, ?? instead of ??, ??, ?? ) and in their natural extensions. Notably, the methodological improvements in Mamba-3 are all associated with the SSM viewpoint specifically and are less motivated from associative memory frameworks.

1. Exponential-Trapezoidal Discretization. The SSM viewpoint entails the discretization of a continuous ODE governing the system; our exponential-trapezoidal discretization falls out of an improved discretization method. As associative memory methods do not use discretization, it is not obvious how to interpret a 3-term recurrence such as exponential-trapezoidal under alternate viewpoints.   
2. Complex-Valued State Transitions. Complex SSMs have long been a staple of dynamical systems, and it is natural to consider complex values as an extension of selective SSMs. On the other hand, the associative memory framework interprets the ?? state transition as a coefficient of an objective function, for example corresponding to the weight of an L2 regularization (or weight-decay) term in the optimization objective (K. A. Wang, Shi, and Fox 2025). However, complex values are meaningless as the coefficient of a regression objective; hence, Mamba-3 is not obviously interpretable within these frameworks.   
3. Multi-Input, Multi-Output. MIMO is a classical concept from the state space model literature and does not naturally appear in associative memory (linear attention or test-time training) frameworks. However, we do note that the MIMO formulation introduced in this paper is not directly tied to SSM theory—and instead is motivated from a computational perspective—and our techniques can be adapted to other modern recurrent models as well.

There continues to be vigorous progress in the development of linear-time sequence models, and the discussion here only captures a portion of them. We anticipate a growing space of unified frameworks, improved understanding, and new generalizations as the development of these models continually evolves.

# 6 Conclusion And Future Work

We introduce Mamba-3, a state space model with several methodological improvements over prior SSMs: a more powerful recurrence via exponential-trapezoidal discretization; improved expressivity through complex-valued state transitions; and higher inference efficiency and modeling abilities with a MIMO formulation. The base SISO version of Mamba-3 delivers strong language modeling results, both standalone and in interleaved hybrid architectures, and advances the Pareto frontier on the performance-efficiency tradeoff over prior linear sequence models. The MIMO version trades off slower training for even stronger modeling power, while maintaining competitive inference efficiency compared to Mamba-2. Put together, the techniques in Mamba-3 show simple and theoretically motivated improvements from the state space model viewpoint, and open up new directions and design principles for efficient sequence models.

# Acknowledgments.

We gratefully acknowledge the support of the Schmidt Sciences AI2050 fellowship, the Google ML and Systems Junior Faculty Awards, the Google Research Scholar program, Princeton Language and Intelligence (PLI), Together AI, and Cartesia AI. KL is supported by the NSF GRFP under Grant DGE2140739. We also thank Sukjun Hwang and Gaurav Ghosal for helpful feedback and discussions.

# References

[1] Zeyuan Allen-Zhu. “Physics of Language Models: Part 4.1, Architecture Design and the Magic of Canon Layers”. In: SSRN Electronic Journal (May 2025). https://ssrn.com/abstract=5240330.   
[2] Anthropic. Introducing Claude Opus 4.6. Feb. 2026. url: https://www.anthropic.com/news/claude-opus-4-6 (visited on 02/17/2026).   
[3] Aryaman Arora, Neil Rathi, Nikil Roashan Selvam, Róbert Csordás, Dan Jurafsky, and Christopher Potts. Mechanistic evaluation of Transformers and state space models. 2025. arXiv: 2505.15105 [cs.CL]. url: https://arxiv.org/ abs/2505.15105.   
[4] Simran Arora, Sabri Eyuboglu, Michael Zhang, Aman Timalsina, Silas Alberti, Dylan Zinsley, James Zou, Atri Rudra, and Christopher Ré. Simple linear attention language models balance the recall-throughput tradeoff. 2025. arXiv: 2402.18668 [cs.CL]. url: https://arxiv.org/abs/2402.18668.   
[5] Simran Arora, Aman Timalsina, Aaryan Singhal, Benjamin Spector, Sabri Eyuboglu, Xinyi Zhao, Ashish Rao, Atri Rudra, and Christopher Ré. Just read twice: closing the recall gap for recurrent language models. 2024. arXiv: 2407. 05483 [cs.CL]. url: https://arxiv.org/abs/2407.05483.   
[6] Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio. Neural Machine Translation by Jointly Learning to Align and Translate. 2014. arXiv: 1409.0473 [cs.CL]. url: https://arxiv.org/abs/1409.0473.   
[7] Yonatan Bisk, Rowan Zellers, Ronan Le Bras, Jianfeng Gao, and Yejin Choi. PIQA: Reasoning about Physical Commonsense in Natural Language. 2019. arXiv: 1911.11641 [cs.CL]. url: https://arxiv.org/abs/1911.11641.   
[8] Loïc Cabannes, Maximilian Beck, Gergely Szilvasy, Matthijs Douze, Maria Lomeli, Jade Copet, Pierre-Emmanuel Mazaré, Gabriel Synnaeve, and Hervé Jégou. Short window attention enables long-term memorization. 2025. arXiv: 2509.24552 [cs.LG]. url: https://arxiv.org/abs/2509.24552.   
[9] Krzysztof Choromanski, Valerii Likhosherstov, David Dohan, Xingyou Song, Andreea Gane, Tamas Sarlos, Peter Hawkins, Jared Davis, Afroz Mohiuddin, Lukasz Kaiser, David Belanger, Lucy Colwell, and Adrian Weller. Rethinking Attention with Performers. 2022. arXiv: 2009.14794 [cs.LG]. url: https://arxiv.org/abs/2009.14794.   
[10] Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge. 2018. arXiv: 1803.05457 [cs.AI]. url: https://arxiv.org/abs/1803.05457.   
[11] Tri Dao and Albert Gu. Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality. 2024. arXiv: 2405.21060 [cs.LG]. url: https://arxiv.org/abs/2405.21060.   
[12] Dheeru Dua, Yizhong Wang, Pradeep Dasigi, Gabriel Stanovsky, Sameer Singh, and Matt Gardner. DROP: A Reading Comprehension Benchmark Requiring Discrete Reasoning Over Paragraphs. 2019. arXiv: 1903.00161 [cs.CL]. url: https://arxiv.org/abs/1903.00161.   
[13] Daniel Y. Fu, Tri Dao, Khaled K. Saab, Armin W. Thomas, Atri Rudra, and Christopher Ré. Hungry Hungry Hippos: Towards Language Modeling with State Space Models. 2023. arXiv: 2212.14052 [cs.LG]. url: https://arxiv.org/ abs/2212.14052.

[14] Leo Gao, Jonathan Tow, Baber Abbasi, Stella Biderman, Sid Black, Anthony DiPofi, Charles Foster, Laurence Golding, Jeffrey Hsu, Alain Le Noac’h, Haonan Li, Kyle McDonell, Niklas Muennighoff, Chris Ociepa, Jason Phang, Laria Reynolds, Hailey Schoelkopf, Aviya Skowron, Lintang Sutawika, Eric Tang, Anish Thite, Ben Wang, Kevin Wang, and Andy Zou. The Language Model Evaluation Harness. Version v0.4.3. July 2024. doi: 10.5281/zenodo.12608602. url: https://zenodo.org/records/12608602.   
[15] Aaron Grattafiori et al. The Llama 3 Herd of Models. 2024. arXiv: 2407.21783 [cs.AI]. url: https://arxiv.org/ abs/2407.21783.   
[16] Riccardo Grazzi, Julien Siems, Simon Schrodi, Thomas Brox, and Frank Hutter. Is Mamba Capable of In-Context Learning? 2024. arXiv: 2402.03170 [cs.LG]. url: https://arxiv.org/abs/2402.03170.   
[17] Riccardo Grazzi, Julien Siems, Arber Zela, Jörg K. H. Franke, Frank Hutter, and Massimiliano Pontil. Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues. 2025. arXiv: 2411.12537 [cs.LG]. url: https:/ arxiv.org/abs/2411.12537.   
[18] Albert Gu and Tri Dao. Mamba: Linear-Time Sequence Modeling with Selective State Spaces. 2024. arXiv: 2312.00752 [cs.LG]. url: https://arxiv.org/abs/2312.00752.   
[19] Albert Gu, Karan Goel, and Christopher Ré. Efficiently Modeling Long Sequences with Structured State Spaces. 2022. arXiv: 2111.00396 [cs.LG]. url: https://arxiv.org/abs/2111.00396.   
[20] Albert Gu, Ankit Gupta, Karan Goel, and Christopher Ré. “On the Parameterization and Initialization of Diagonal State Space Models”. In: arXiv preprint arXiv:2206.11893 (2022). url: https://arxiv.org/abs/2206.11893.   
[21] Ankit Gupta, Albert Gu, and Jonathan Berant. Diagonal State Spaces are as Effective as Structured State Spaces. 2022. arXiv: 2203.14343 [cs.LG]. url: https://arxiv.org/abs/2203.14343.   
[22] Alex Henry, Prudhvi Raj Dachapally, Shubham Pawar, and Yuxuan Chen. Query-Key Normalization for Transformers. 2020. arXiv: 2010.04245 [cs.CL]. url: https://arxiv.org/abs/2010.04245.   
[23] Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, Yang Zhang, and Boris Ginsburg. RULER: What’s the Real Context Size of Your Long-Context Language Models? 2024. arXiv: 2404.06654 [cs.CL]. url: https://arxiv.org/abs/2404.06654.   
[24] Jiaxi Hu, Yongqi Pan, Jusen Du, Disen Lan, Xiaqiang Tang, Qingsong Wen, Yuxuan Liang, and Weigao Sun. Comba: Improving Bilinear RNNs with Closed-loop Control. 2025. arXiv: 2506.02475 [cs.LG]. url: https://arxiv.org/ abs/2506.02475.   
[25] Mandar Joshi, Eunsol Choi, Daniel S. Weld, and Luke Zettlemoyer. TriviaQA: A Large Scale Distantly Supervised Challenge Dataset for Reading Comprehension. 2017. arXiv: 1705.03551 [cs.CL]. url: https://arxiv.org/abs/ 1705.03551.   
[26] Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, and François Fleuret. Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention. 2020. arXiv: 2006.16236 [cs.LG]. url: https://arxiv.org/abs/ 2006.16236.   
[27] Kimi Team, Yu Zhang, Zongyu Lin, Xingcheng Yao, Jiaxi Hu, Fanqing Meng, Chengyin Liu, Xin Men, Songlin Yang, Zhiyuan Li, Wentao Li, Enzhe Lu, Weizhou Liu, Yanru Chen, Weixin Xu, Longhui Yu, Yejie Wang, Yu Fan, Longguang Zhong, Enming Yuan, Dehao Zhang, Yizhi Zhang, T. Y. Liu, Haiming Wang, Shengjun Fang, Weiran He, Shaowei Liu, Yiwei Li, Jianlin Su, Jiezhong Qiu, Bo Pang, Junjie Yan, Zhejun Jiang, Weixiao Huang, Bohong Yin, Jiacheng You, Chu Wei, Zhengtao Wang, Chao Hong, Yutian Chen, Guanduo Chen, Yucheng Wang, Huabin Zheng, Feng Wang, Yibo Liu, Mengnan Dong, Zheng Zhang, Siyuan Pan, Wenhao Wu, Yuhao Wu, Longyu Guan, Jiawen Tao, Guohong Fu, Xinran Xu, Yuzhi Wang, Guokun Lai, Yuxin Wu, Xinyu Zhou, Zhilin Yang, and Yulun Du. Kimi Linear: An Expressive, Efficient Attention Architecture. 2025. arXiv: 2510.26692 [cs.CL]. url: https://arxiv.org/abs/2510.26692.   
[28] Tom Kwiatkowski, Jennimaria Palomaki, Olivia Redfield, Michael Collins, Ankur Parikh, Chris Alberti, Danielle Epstein, Illia Polosukhin, Jacob Devlin, Kenton Lee, Kristina Toutanova, Llion Jones, Matthew Kelcey, Ming-Wei Chang, Andrew M. Dai, Jakob Uszkoreit, Quoc Le, and Slav Petrov. “Natural Questions: A Benchmark for Question Answering Research”. In: Transactions of the Association for Computational Linguistics 7 (2019). Ed. by Lillian Lee, Mark Johnson, Brian Roark, and Ani Nenkova, pp. 452–466. doi: 10 . 1162 / tacl \_ a \_ 00276. url: https : //aclanthology.org/Q19-1026/.   
[29] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient Memory Management for Large Language Model Serving with PagedAttention. 2023. arXiv: 2309.06180 [cs.LG]. url: https://arxiv.org/abs/2309.06180.   
[30] Baolin Li, Yankai Jiang, Vijay Gadepally, and Devesh Tiwari. LLM Inference Serving: Survey of Recent Advances and Opportunities. 2024. arXiv: 2407.12391 [cs.DC]. url: https://arxiv.org/abs/2407.12391.

[31] Xuezhe Ma, Xiaomeng Yang, Wenhan Xiong, Beidi Chen, Lili Yu, Hao Zhang, Jonathan May, Luke Zettlemoyer, Omer Levy, and Chunting Zhou. Megalodon: Efficient LLM Pretraining and Inference with Unlimited Context Length. 2024. arXiv: 2404.08801 [cs.LG]. url: https://arxiv.org/abs/2404.08801.   
[32] William Merrill, Jackson Petty, and Ashish Sabharwal. The Illusion of State in State-Space Models. 2025. arXiv: 2404. 08819 [cs.LG]. url: https://arxiv.org/abs/2404.08819.   
[33] Todor Mihaylov, Peter Clark, Tushar Khot, and Ashish Sabharwal. Can a Suit of Armor Conduct Electricity? A New Dataset for Open Book Question Answering. 2018. arXiv: 1809.02789 [cs.CL]. url: https://arxiv.org/abs/ 1809.02789.   
[34] NVIDIA. NVIDIA H100 Tensor Core GPU White Paper. Tech. rep. NVIDIA, 2022. url: https://resources.nvidia. com/en-us-hopper-architecture/nvidia-h100-tensor-c.   
[35] NVIDIA et al. Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models. 2025. arXiv: 2504. 03624 [cs.CL]. url: https://arxiv.org/abs/2504.03624.   
[36] OpenAI. Introducing GPT-5.3-Codex. Feb. 2026. url: https://openai.com/index/introducing-gpt-5-3-codex/ (visited on 02/17/2026).   
[37] Antonio Orvieto, Samuel L Smith, Albert Gu, Anushan Fernando, Caglar Gulcehre, Razvan Pascanu, and Soham De. Resurrecting Recurrent Neural Networks for Long Sequences. 2023. arXiv: 2303 . 06349 [cs.LG]. url: https : //arxiv.org/abs/2303.06349.   
[38] Denis Paperno, Germán Kruszewski, Angeliki Lazaridou, Quan Ngoc Pham, Raffaella Bernardi, Sandro Pezzelle, Marco Baroni, Gemma Boleda, and Raquel Fernández. The LAMBADA dataset: Word prediction requiring a broad discourse context. 2016. arXiv: 1606.06031 [cs.CL]. url: https://arxiv.org/abs/1606.06031.   
[39] Guilherme Penedo, Hynek Kydlíček, Loubna Ben allal, Anton Lozhkov, Margaret Mitchell, Colin Raffel, Leandro Von Werra, and Thomas Wolf. The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale. 2024. arXiv: 2406.17557 [cs.CL]. url: https://arxiv.org/abs/2406.17557.   
[40] Pranav Rajpurkar, Jian Zhang, and Percy Liang. “Know What You Don’t Know: Unanswerable Questions for SQuAD”. In: ACL 2018. 2018.   
[41] Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, and Yejin Choi. WinoGrande: An Adversarial Winograd Schema Challenge at Scale. 2019. arXiv: 1907.10641 [cs.CL]. url: https://arxiv.org/abs/1907.10641.   
[42] Yash Sarrof, Yana Veitsman, and Michael Hahn. The Expressive Capacity of State Space Models: A Formal Language Perspective. 2024. arXiv: 2405.17394 [cs.CL]. url: https://arxiv.org/abs/2405.17394.   
[43] Imanol Schlag, Kazuki Irie, and Jürgen Schmidhuber. Linear Transformers Are Secretly Fast Weight Programmers. 2021. arXiv: 2102.11174 [cs.LG]. url: https://arxiv.org/abs/2102.11174.   
[44] Jimmy T. H. Smith, Andrew Warrington, and Scott W. Linderman. Simplified State Space Layers for Sequence Modeling. 2023. arXiv: 2208.04933 [cs.LG]. url: https://arxiv.org/abs/2208.04933.   
[45] Charlie Snell, Jaehoon Lee, Kelvin Xu, and Aviral Kumar. Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters. 2024. arXiv: 2408.03314 [cs.LG]. url: https://arxiv.org/abs/2408. 03314.   
[46] Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, and Yunfeng Liu. RoFormer: Enhanced Transformer with Rotary Position Embedding. 2023. arXiv: 2104.09864 [cs.CL]. url: https://arxiv.org/abs/2104.09864.   
[47] Endre Süli and David F. Mayers. An Introduction to Numerical Analysis. Cambridge University Press, 2003.   
[48] Yu Sun, Xinhao Li, Karan Dalal, Jiarui Xu, Arjun Vikram, Genghan Zhang, Yann Dubois, Xinlei Chen, Xiaolong Wang, Sanmi Koyejo, Tatsunori Hashimoto, and Carlos Guestrin. Learning to (Learn at Test Time): RNNs with Expressive Hidden States. 2025. arXiv: 2407.04620 [cs.LG]. url: https://arxiv.org/abs/2407.04620.   
[49] Yutao Sun, Li Dong, Shaohan Huang, Shuming Ma, Yuqing Xia, Jilong Xue, Jianyong Wang, and Furu Wei. Retentive Network: A Successor to Transformer for Large Language Models. 2023. arXiv: 2307.08621 [cs.CL]. url: https: //arxiv.org/abs/2307.08621.   
[50] Arnuv Tandon, Karan Dalal, Xinhao Li, Daniel Koceja, Marcel Rød, Sam Buchanan, Xiaolong Wang, Jure Leskovec, Sanmi Koyejo, Tatsunori Hashimoto, Carlos Guestrin, Jed McCaleb, Yejin Choi, and Yu Sun. End-to-End Test-Time Training for Long Context. 2025. arXiv: 2512.23675 [cs.LG]. url: https://arxiv.org/abs/2512.23675.   
[51] Tencent Hunyuan Team et al. Hunyuan-TurboS: Advancing Large Language Models through Mamba-Transformer Synergy and Adaptive Chain-of-Thought. 2025. arXiv: 2505.15431 [cs.CL]. url: https://arxiv.org/abs/2505. 15431.   
[52] M. Tenenbaum and H. Pollard. Ordinary Differential Equations: An Elementary Textbook for Students of Mathematics, Engineering, and the Sciences. Dover Books on Mathematics. Dover Publications, 1985. isbn: 9780486649405. url: https://books.google.com/books?id=iU4zDAAAQBAJ.

[53] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. “Attention is all you need”. In: Advances in neural information processing systems. 2017, pp. 5998–6008. url: http://arxiv.org/abs/1706.03762.   
[54] Roger Waleffe, Wonmin Byeon, Duncan Riach, Brandon Norick, Vijay Korthikanti, Tri Dao, Albert Gu, Ali Hatamizadeh, Sudhakar Singh, Deepak Narayanan, Garvit Kulshreshtha, Vartika Singh, Jared Casper, Jan Kautz, Mohammad Shoeybi, and Bryan Catanzaro. An Empirical Study of Mamba-based Language Models. 2024. arXiv: 2406 . 07887 [cs.LG]. url: https://arxiv.org/abs/2406.07887.   
[55] Ke Alexander Wang, Jiaxin Shi, and Emily B. Fox. Test-time regression: a unifying framework for designing sequence models with associative memory. 2025. arXiv: 2501.12352 [cs.LG]. url: https://arxiv.org/abs/2501.12352.   
[56] Mitchell Wortsman, Peter J. Liu, Lechao Xiao, Katie Everett, Alex Alemi, Ben Adlam, John D. Co-Reyes, Izzeddin Gur, Abhishek Kumar, Roman Novak, Jeffrey Pennington, Jascha Sohl-dickstein, Kelvin Xu, Jaehoon Lee, Justin Gilmer, and Simon Kornblith. Small-scale proxies for large-scale Transformer training instabilities. 2023. arXiv: 2309.14322 [cs.LG]. url: https://arxiv.org/abs/2309.14322.   
[57] Yangzhen Wu, Zhiqing Sun, Shanda Li, Sean Welleck, and Yiming Yang. Inference Scaling Laws: An Empirical Analysis of Compute-Optimal Inference for Problem-Solving with Language Models. 2025. arXiv: 2408.00724 [cs.AI]. url: https://arxiv.org/abs/2408.00724.   
[58] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, Chujie Zheng, Dayiheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao Ge, Haoran Wei, Huan Lin, Jialong Tang, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jing Zhou, Jingren Zhou, Junyang Lin, Kai Dang, Keqin Bao, Kexin Yang, Le Yu, Lianghao Deng, Mei Li, Mingfeng Xue, Mingze Li, Pei Zhang, Peng Wang, Qin Zhu, Rui Men, Ruize Gao, Shixuan Liu, Shuang Luo, Tianhao Li, Tianyi Tang, Wenbiao Yin, Xingzhang Ren, Xinyu Wang, Xinyu Zhang, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yinger Zhang, Yu Wan, Yuqiong Liu, Zekun Wang, Zeyu Cui, Zhenru Zhang, Zhipeng Zhou, and Zihan Qiu. Qwen3 Technical Report. 2025. arXiv: 2505.09388 [cs.CL]. url: https://arxiv.org/abs/2505.09388.   
[59] Bowen Yang, Bharat Venkitesh, Dwarak Talupuru, Hangyu Lin, David Cairuz, Phil Blunsom, and Acyr Locatelli. Rope to Nope and Back Again: A New Hybrid Attention Strategy. 2025. arXiv: 2501.18795 [cs.CL]. url: https: //arxiv.org/abs/2501.18795.   
[60] Songlin Yang, Jan Kautz, and Ali Hatamizadeh. Gated Delta Networks: Improving Mamba2 with Delta Rule. 2025. arXiv: 2412.06464 [cs.CL]. url: https://arxiv.org/abs/2412.06464.   
[61] Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, and Yoon Kim. Gated Linear Attention Transformers with Hardware-Efficient Training. 2024. arXiv: 2312.06635 [cs.LG]. url: https://arxiv.org/abs/2312.06635.   
[62] Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, and Yoon Kim. Parallelizing Linear Transformers with the Delta Rule over Sequence Length. 2025. arXiv: 2406.06484 [cs.LG]. url: https://arxiv.org/abs/2406.06484.   
[63] Annan Yu and N. Benjamin Erichson. Block-Biased Mamba for Long-Range Sequence Processing. 2025. arXiv: 2505. 09022 [cs.LG]. url: https://arxiv.org/abs/2505.09022.   
[64] Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. HellaSwag: Can a Machine Really Finish Your Sentence? 2019. arXiv: 1905.07830 [cs.CL]. url: https://arxiv.org/abs/1905.07830.   
[65] Tianyuan Zhang, Sai Bi, Yicong Hong, Kai Zhang, Fujun Luan, Songlin Yang, Kalyan Sunkavalli, William T. Freeman, and Hao Tan. Test-Time Training Done Right. 2025. arXiv: 2505.23884 [cs.LG]. url: https://arxiv.org/abs/ 2505.23884.

# A Exponential-Trapezoidal Discretization

Proposition 5 (Variation of Constants (Tenenbaum and Pollard 1985)). Consider the linear SSM

$$
\dot {\boldsymbol {h}} (t) = A (t) \boldsymbol {h} (t) + \boldsymbol {B} (t) x (t),
$$

where $\boldsymbol { h } ( t ) \in \mathbb { R } ^ { N } , \boldsymbol { A } ( t ) \in \mathbb { R }$ is a scalar decay, and $B ( t ) x ( t ) \in \mathbb { R } ^ { N }$ . For $\Delta _ { t }$ discretized time grid $\tau _ { t } = \tau _ { t - 1 } + \Delta _ { t }$ , the hidden state satisfies equation (15), which can then be approximated to equation (16) with $O ( \Delta _ { t } ^ { 2 } )$ error. The approximation of the remaining integral on the state-input can have varying error bounds depending on the method used: an example can be found in Appendix A.2.

$$
\boldsymbol {h} (\tau_ {t}) = \exp \left(\int_ {\tau_ {t - 1}} ^ {\tau_ {t}} A (s) d s\right) \boldsymbol {h} (\tau_ {t - 1}) + \int_ {\tau_ {t - 1}} ^ {\tau_ {t}} \exp \left(\int_ {\tau} ^ {\tau_ {t}} A (s) d s\right) \boldsymbol {B} (\tau) x (\tau) d \tau , \tag {15}
$$

$$
\boldsymbol {h} _ {t} \approx e ^ {\Delta_ {t} A _ {t}} \boldsymbol {h} _ {t - 1} + \int_ {\tau_ {t - 1}} ^ {\tau_ {t}} e ^ {(\tau_ {t} - \tau) A _ {t}} \boldsymbol {B} (\tau) x (\tau) d \tau . \tag {16}
$$

Proof. Starting from the initial linear SSM, an integrating factor $z ( t ) : = e ^ { \int _ { 0 } ^ { t } - A ( s ) d s }$ is applied to facilitate integration.

$$
z (t) \dot {\boldsymbol {h}} (t) = z (t) A (t) \boldsymbol {h} (t) + z (t) \boldsymbol {B} (t) x (t)
$$

Considering $z ^ { \prime } ( t ) = - A ( t ) z ( t )$ ; through rearranging the terms and integrating between the time grid $[ \tau _ { t - 1 } , \tau _ { t } ]$

$$
\int_ {\tau_ {t - 1}} ^ {\tau_ {t}} \frac {d}{d \tau} (z (\tau) \boldsymbol {h} (\tau)) d \tau = \int_ {\tau_ {t - 1}} ^ {\tau_ {t}} z (\tau) \boldsymbol {B} (\tau) x (\tau) d \tau
$$

results in

$$
z (\tau_ {t}) \boldsymbol {h} (\tau_ {t}) - z (\tau_ {t - 1}) \boldsymbol {h} (\tau_ {t - 1}) = \int_ {\tau_ {t - 1}} ^ {\tau_ {t}} z (\tau) \boldsymbol {B} (\tau) x (\tau) d \tau ,
$$

which can be arranged in a more familiar form

$$
\boldsymbol {h} \left(\tau_ {t}\right) = z \left(\tau_ {t}\right) ^ {- 1} z \left(\tau_ {t - 1}\right) \boldsymbol {h} \left(\tau_ {t - 1}\right) + \int_ {\tau_ {t - 1}} ^ {\tau_ {t}} z \left(\tau_ {t}\right) ^ {- 1} z (\tau) \boldsymbol {B} (\tau) x (\tau) d \tau .
$$

Substituting the integrating factor ?? (??) corresponds to

$$
\boldsymbol {h} \left(\tau_ {t}\right) = \exp \left(\int_ {\tau_ {t - 1}} ^ {\tau_ {t}} A (s) d s\right) \boldsymbol {h} \left(\tau_ {t - 1}\right) + \int_ {\tau_ {t - 1}} ^ {\tau_ {t}} \exp \left(\int_ {\tau} ^ {\tau_ {t}} A (s) d s\right) \boldsymbol {B} (\tau) x (\tau) d \tau .
$$

We approximate the state-transition integral with a right-hand assumption where $\forall s \in [ \tau _ { t - 1 } , \tau _ { t } ] , A ( s ) : = A ( \tau _ { t } )$ which we refer to as $A _ { t }$ ,

$$
\boldsymbol {h} _ {t} \approx \underbrace {\exp \left(\Delta_ {t} A _ {t}\right) \boldsymbol {h} _ {t - 1}} _ {\text { right - hand   approximation }} + \underbrace {\int_ {\tau_ {t - 1}} ^ {\tau_ {t}} \exp \left((\tau_ {t} - \tau) A _ {t}\right) \boldsymbol {B} (\tau) x (\tau) d \tau} _ {\text { to   be   approximated }}.
$$

incurring a local truncation error of order $O ( \Delta _ { t } ^ { 2 } )$ . Thus, we have approximated the exponential dynamics of the adjusted underlying ODE and leave the state-input integral to be approximated with any host of methods. □

# A.1 Exponential-Trapezoidal Discretization’s Mask Matrix

Proof. When viewing the tensor contraction form, let us call $C = ( T , N ) , B = ( S , N ) , L = ( T , S ) , X = ( S , P )$ based on the Mamba-2 paper. With this decomposition of our mask, we can view $L = \mathrm { c o n t r a c t } ( T Z , Z S \to T S ) ( L _ { 1 } , L _ { 2 } )$ .

The original contraction can be seen as

$$
\operatorname{contract} (T N, S N, T S, S P \rightarrow T P) (C, B, L, X)
$$

We can now view it as

$$
\operatorname{contract} (T N, S N, T J, J S, S P \rightarrow T P) (C, B, L _ {1}, L _ {2}, X)
$$

This can be broken into the following:

$$
\begin{array}{l} Z = \operatorname{contract} (S N, S P \rightarrow S N P) (B, X) \\ Z ^ {\prime} = \operatorname{contract} (J S, S N P \rightarrow J N P) (L _ {2}, Z) \\ H = \operatorname{contract} (T J, J N P \rightarrow T N P) \left(L _ {1}, Z ^ {\prime}\right) \\ Y = \operatorname{contract} (T N, T N P \rightarrow T P) (C, H) \\ \end{array}
$$

We can view this step: contract $( Z S , S N P  Z N P ) ( L _ { 2 } , Z )$ as a convolution of size two applied on the state-input (??, ?? outer product) prior to the decay with the traditional SSD $L = L _ { 1 }$ matrix. □

# A.2 Exponential-Trapezoidal Discretization Error Rate

Standard assumptions. We assume that: ${ \mathbf { } } A ( t ) , B ( t ) , x ( t )$ are bounded and $C ^ { 3 }$ on each timestep, so that $g ( \tau )$ has three bounded derivatives; the map $h \mapsto A ( t ) h { + } B ( t ) x ( t )$ is Lipschitz in h which is true for linear systems; $\lambda _ { t }$ lies in a bounded interval so that the update is zero-stable.

Proof. Let $g ( \tau ) : = e ^ { ( t _ { k } - \tau ) A _ { k } } B ( \tau ) x ( \tau )$ denote the integrand in the second term of Proposition 5. Since ${ \mathbf { } } A ( t ) , B ( t ) , x ( t )$ are $C ^ { 3 } \mathrm { o n } [ t _ { k - 1 } , t _ { k } ]$ , the function ?? has three bounded derivatives. A second-order Taylor expansion of ?? around $t _ { k - 1 }$ gives us,

$$
\int_ {t _ {k - 1}} ^ {t _ {k}} g (\tau) d \tau = \Delta_ {t} g (t _ {k - 1}) + \frac {\Delta_ {t} ^ {2}}{2} g ^ {\prime} (t _ {k - 1}) + \frac {\Delta_ {t} ^ {3}}{6} g ^ {\prime \prime} (t _ {k - 1}) + O (\Delta_ {t} ^ {4}).
$$

Recall that the trapezoidal approximation to this integral is given by,

$$
Q _ {\lambda} = \Delta_ {t} \left[ (1 - \lambda_ {t}) g (t _ {k - 1}) + \lambda_ {t} g (t _ {k}) \right].
$$

Expanding $g ( t _ { k } )$ using Taylor expansion: $\begin{array} { r } { g ( t _ { k } ) = g ( t _ { k - 1 } ) + \Delta _ { t } g ^ { \prime } ( t _ { k - 1 } ) + \frac { \Delta _ { t } ^ { 2 } } { 2 } g ^ { \prime \prime } ( t _ { k - 1 } ) + O ( \Delta _ { t } ^ { 3 } ) } \end{array}$ . Substituting this into $Q _ { \lambda }$

$$
\begin{array}{l} Q _ {\lambda} = \Delta_ {t} \left[ (1 - \lambda_ {t}) g (t _ {k - 1}) + \lambda_ {t} g (t _ {k}) \right] \\ = \Delta_ {t} g (t _ {k - 1}) + \lambda_ {t} \Delta_ {t} ^ {2} g ^ {\prime} (t _ {k - 1}) + \lambda_ {t} \frac {\Delta_ {t} ^ {3}}{2} g ^ {\prime \prime} (t _ {k - 1}) + O (\Delta_ {t} ^ {4}). \\ \end{array}
$$

Hence, the error is given by:

$$
\int_ {t _ {k - 1}} ^ {t _ {k}} g (\tau) d \tau - Q _ {\lambda} = \left(\frac {1}{2} - \lambda_ {t}\right) \Delta_ {t} ^ {2} g ^ {\prime} (t _ {k - 1}) + \left(\frac {1}{6} - \frac {\lambda_ {t}}{2}\right) \Delta_ {t} ^ {3} g ^ {\prime \prime} (t _ {k - 1}) + O (\Delta_ {t} ^ {4}).
$$

Under the assumption that $\begin{array} { r } { \lambda _ { t } = \frac { 1 } { 2 } + c _ { t } \Delta _ { t } } \end{array}$ , where $c _ { t } = O ( 1 )$ , then $\begin{array} { r } { \frac { 1 } { 2 } - \lambda _ { t } = - c _ { t } \Delta _ { t } = O ( \Delta _ { t } ) } \end{array}$ and thus the $\Delta _ { t } ^ { 2 }$ term is $O ( \Delta _ { t } ^ { 3 } )$ . Therefore,

$$
\int_ {t _ {k - 1}} ^ {t _ {k}} g (\tau) d \tau - Q _ {\lambda} = O (\Delta_ {t} ^ {3}),
$$

which yields an $O ( \Delta _ { t } ^ { 3 } )$ local truncation error.

# A.3 Exponential-Trapezoidal Parameterization

Setting: All runs use the Mamba-3 (SISO) 440M model trained at Chinchilla scale, with the other architectural and optimization hyperparameters being the same as in Table 3.

The default model uses a data-dependent gate $\lambda _ { t } = \sigma ( u _ { t } )$ , where $u _ { t }$ is a learned projection of the current input token. In Table 8, we try different parameterizations for $\lambda _ { t }$ and find that the default parameterization empirically performs the best. Hence, we choose the simpler default parameterization that does not enforce $\begin{array} { r } { \lambda _ { t } = \frac { 1 } { 2 } + O ( \Delta _ { t } ) } \end{array}$ .

Table 8: Ablations on $\lambda _ { t }$ parameterization in the exponential-trapezoidal update. 

<table><tr><td>Parameterization</td><td>Form of  $\lambda_t$ </td><td>ppl ↓</td></tr><tr><td>Default</td><td> $\sigma(u_t)$ </td><td>15.72</td></tr><tr><td>Fixed 1/2</td><td> $\frac{1}{2}$ </td><td>15.76</td></tr><tr><td>No trapezoidal (Euler)</td><td>1</td><td>15.81</td></tr></table>

# B Complex SSM Proofs

# B.1 Proof of Proposition 2

Proposition 2 (Complex-to-Real SSM Equivalence). Consider a complex-valued SSM

$$
\dot {\boldsymbol {h}} (t) = \operatorname{Diag} (A (t) + i \boldsymbol {\theta} (t)) \left. \boldsymbol {h} (t) + (\boldsymbol {B} (t) + i \hat {\boldsymbol {B}} (t)) x (t), \right. \tag {8}
$$

$$
y (t) = \operatorname{Re} \left(\left(\boldsymbol {C} (t) + i \hat {\boldsymbol {C}} (t)\right) ^ {\top} \boldsymbol {h} (t)\right),
$$

where $\pmb { h } ( t ) \in \mathbb { C } ^ { N / 2 } , \pmb { \theta } ( t ) , \pmb { B } ( t ) , \pmb { \hat { B } } ( t ) , \pmb { C } ( t ) , \pmb { \hat { C } } ( t ) \in \mathbb { R } ^ { N / 2 }$ , $a n d x ( t ) , A ( t ) \in \mathbb { R }$ . Under exponential-Euler discretization, this system is equivalent to a real-valued SSM

$$
\boldsymbol {h} _ {t} = e ^ {\Delta_ {t} A _ {t}} \boldsymbol {R} _ {t} \boldsymbol {h} _ {t - 1} + \Delta_ {t} \boldsymbol {B} _ {t} x _ {t}, \tag {9}
$$

$$
\boldsymbol {y} _ {t} = \boldsymbol {C} _ {t} ^ {\top} \boldsymbol {h} _ {t},
$$

with state $\boldsymbol { h } _ { t } \in \mathbb { R } ^ { N }$ , projections

$$
\boldsymbol {B} _ {t} := \left[ \begin{array}{c} \boldsymbol {B} _ {t} \\ \hat {\boldsymbol {B}} _ {t} \end{array} \right] \in \mathbb {R} ^ {N}, \qquad \boldsymbol {C} _ {t} := \left[ \begin{array}{c} \boldsymbol {C} _ {t} \\ - \hat {\boldsymbol {C}} _ {t} \end{array} \right] \in \mathbb {R} ^ {N},
$$

and a transition matrix

$$
\boldsymbol {R} _ {t} := \text {Block} \Bigl (\{R (\Delta_ {t} \boldsymbol {\theta} _ {t} [ i ]) \} _ {i = 1} ^ {N / 2} \Bigr) \in \mathbb {R} ^ {N \times N}, \qquad R (\theta) := \left[ \begin{array}{c c} \cos (\theta) & - \sin (\theta) \\ \sin (\theta) & \cos (\theta) \end{array} \right].
$$

Proof. We first present the derivation for $N = 2 ;$ the block-diagonal structure for general even ?? follows by grouping pairs of coordinates.

Let $h _ { t } + i \hat { h } _ { t }$ denote the complexified hidden state, with parameters $A ( t ) + i \theta ( t )$ and $B ( t ) + i \hat { B } ( t )$ for the transition and input, respectively. By the variation of constants formula (Proposition 5), applying zero-order hold and Euler’s rule over a step $[ t _ { k - 1 } , t _ { k } ] \ { \mathrm { g i v e s } }$

$$
h _ {k} + i \hat {h} _ {k} = e ^ {\Delta_ {t} (A _ {t} + i \theta_ {t})} (h _ {k - 1} + i \hat {h} _ {k - 1}) + \Delta_ {t} (B _ {t} + i \hat {B} _ {t}) x _ {t}.
$$

Expanding the exponential,

$$
e ^ {\Delta_ {t} (A _ {t} + i \theta_ {t})} = e ^ {\Delta_ {t} A _ {t}} \Big (\cos (\Delta_ {t} \theta_ {t}) + i \sin (\Delta_ {t} \theta_ {t}) \Big),
$$

so in real coordinates $\boldsymbol { h } _ { t } = \left[ \begin{array} { l } { \boldsymbol { h } _ { t } } \\ { \boldsymbol { \hat { h } _ { t } } } \end{array} \right] \in \mathbb { R } ^ { 2 }$ the recurrence becomes

$$
\boldsymbol {h} _ {t} = e ^ {\Delta_ {t} A _ {t}} \underbrace {\left[ \begin{array}{c c} \cos (\Delta_ {t} \theta_ {t}) & - \sin (\Delta_ {t} \theta_ {t}) \\ \sin (\Delta_ {t} \theta_ {t}) & \cos (\Delta_ {t} \theta_ {t}) \end{array} \right]} _ {R (\Delta_ {t} \theta_ {t})} \boldsymbol {h} _ {t - 1} + \Delta_ {t} \left[ \begin{array}{c} B _ {t} \\ \hat {B} _ {t} \end{array} \right] x _ {t}.
$$

Stacking across $N / 2$ such pairs yields the block-diagonal transition

$$
\boldsymbol {h} _ {t} = e ^ {\Delta_ {t} A _ {t}} \operatorname{Block} \bigl (\{R (\Delta_ {t} \theta_ {t} [ i ]) \} _ {i = 1} ^ {N / 2} \bigr) \boldsymbol {h} _ {t - 1} + \Delta_ {t} \left[ \begin{array}{c} \boldsymbol {B} _ {t} \\ \hat {\boldsymbol {B}} _ {t} \end{array} \right] x _ {t}.
$$

For the output,

$$
y _ {t} = \mathrm{Re} \bigg ((\boldsymbol {C} _ {t} + i \hat {\boldsymbol {C}} _ {t}) ^ {\top} (h _ {t} + i \hat {h} _ {t}) \bigg) = \left[ \begin{array}{c} \boldsymbol {C} _ {t} \\ - \hat {\boldsymbol {C}} _ {t} \end{array} \right] ^ {\top} \boldsymbol {h} _ {t},
$$

which defines the real projection $C _ { t } \in \mathbb { R } ^ { N }$ in the proposition. This proves the equivalence between complex SSM and the real block-diagonal system with rotations. □

# B.2 Proof of Proposition 3

Proposition 3 (Complex SSM, Data-Dependent RoPE Equivalence). Under the notation established in Proposition 2, consider the real SSM defined in equation (9) unrolled for ?? time-steps. The output of the above SSM is equivalent to that of a vanilla scalar transition matrix-based SSM (4) with a data-dependent rotary embedding applied on the B, C components of the SSM, as defined by:

$$
\boldsymbol {h} _ {t} = e ^ {\Delta_ {t} A _ {t}} \boldsymbol {h} _ {t - 1} + \left(\prod_ {i = 0} ^ {t} \boldsymbol {R} _ {i} ^ {\top}\right) \Delta_ {t} \boldsymbol {B} _ {t} x _ {t}, \quad y _ {t} = \left[ \left(\prod_ {i = 0} ^ {t} \boldsymbol {R} _ {i} ^ {\top}\right) \boldsymbol {C} _ {t} \right] ^ {\top} \boldsymbol {h} _ {t} \tag {10}
$$

where the matrix product represents right matrix multiplication, $\begin{array} { r } { e . g . , \prod _ { i = 0 } ^ { 1 } R _ { i } = R _ { 0 } R _ { 1 } } \end{array}$ . We refer to the usage of a transformed real-valued SSM to compute the complex SSM as the “RoPE trick.”

Proof. Consider the SSM

$$
\boldsymbol {h} _ {t} = e ^ {\Delta_ {t} A _ {t}} \boldsymbol {R} _ {t} \boldsymbol {h} _ {t - 1} + \Delta_ {t} \boldsymbol {B} _ {t} x _ {t}, \quad y _ {t} = \boldsymbol {C} _ {t} ^ {\top} \boldsymbol {h} _ {t}, \tag {17}
$$

where (as in Proposition 3) $A _ { t } \ \in \ \mathbb { R }$ is a scalar (so that $e ^ { \Delta _ { t } A _ { t } }$ is a scalar and commutes with rotations), and $\scriptstyle { R _ { t } }$ is blockdiagonal orthogonal/unitary, hence $R _ { t } ^ { - 1 } = R _ { t } ^ { \top }$ and the matrices $R _ { i } , R _ { j }$ commute, i.e. $R _ { i } R _ { j } = R _ { j } R _ { i }$ .

Unrolling the recurrence with the convention that an empty product is the identity,

$$
\boldsymbol {h} _ {t} = \sum_ {i = 0} ^ {t} \left(\prod_ {s = i + 1} ^ {t} e ^ {\Delta_ {s} A _ {s}} \boldsymbol {R} _ {s}\right) \Delta_ {i} \boldsymbol {B} _ {i} x _ {i}. \tag {18}
$$

Thus

$$
y _ {t} = \boldsymbol {C} _ {t} ^ {\top} \boldsymbol {h} _ {t} = \sum_ {i = 0} ^ {t} \boldsymbol {C} _ {t} ^ {\top} \left(\prod_ {s = i + 1} ^ {t} e ^ {\Delta_ {s} A _ {s}} \boldsymbol {R} _ {s}\right) \Delta_ {i} \boldsymbol {B} _ {i} x _ {i}. \tag {19}
$$

Using its unitary property,

$$
\prod_ {s = i + 1} ^ {t} \boldsymbol {R} _ {s} = \left(\prod_ {s = 0} ^ {t} \boldsymbol {R} _ {s}\right) \left(\prod_ {s = 0} ^ {i} \boldsymbol {R} _ {s}\right) ^ {- 1} = \left(\prod_ {s = 0} ^ {t} \boldsymbol {R} _ {s}\right) \left(\prod_ {s = 0} ^ {i} \boldsymbol {R} _ {s} ^ {\top}\right).
$$

Since $e ^ { \Delta _ { s } A _ { s } }$ are scalars, they commute with rotations; hence

$$
y _ {t} = \sum_ {i = 0} ^ {t} C _ {t} ^ {\top} \left(\prod_ {s = 0} ^ {t} R _ {s}\right) \left(\prod_ {s = i + 1} ^ {t} e ^ {\Delta_ {s} A _ {s}}\right) \left(\prod_ {s = 0} ^ {i} R _ {s} ^ {\top}\right) \Delta_ {i} B _ {i} x _ {i} \tag {20}
$$

$$
= \left[ \left(\prod_ {s = 0} ^ {t} \boldsymbol {R} _ {s} ^ {\top}\right) \boldsymbol {C} _ {t} \right] ^ {\top} \sum_ {i = 0} ^ {t} \left(\prod_ {s = i + 1} ^ {t} e ^ {\Delta_ {s} A _ {s}}\right) \left(\prod_ {s = 0} ^ {i} \boldsymbol {R} _ {s} ^ {\top}\right) \Delta_ {i} \boldsymbol {B} _ {i} x _ {i}. \tag {21}
$$

Define the rotated parameters $\begin{array} { r } { \overline { { C } } _ { t } : = \big ( \prod _ { s = 0 } ^ { t } R _ { s } ^ { \top } \big ) C _ { t } } \end{array}$ and $\begin{array} { r } { \overline { { B } } _ { i } : = \left( \prod _ { s = 0 } ^ { i } R _ { s } ^ { \top } \right) B _ { i } } \end{array}$ . Then,

$$
y _ {t} = \overline {{C}} _ {t} ^ {\top} \sum_ {i = 0} ^ {t} \left(\prod_ {s = i + 1} ^ {t} e ^ {\Delta_ {s} A _ {s}}\right) \Delta_ {i} \overline {{B}} _ {i} x _ {i}. \tag {22}
$$

Equivalently, introducing the rotated state $\begin{array} { r } { \tilde { \pmb { h } } _ { t } : = \left( \prod _ { s = 0 } ^ { t } \pmb { R } _ { s } ^ { \top } \right) \pmb { h } _ { t } } \end{array}$

$$
\tilde {\boldsymbol {h}} _ {t} = e ^ {\Delta_ {t} A _ {t}} \tilde {\boldsymbol {h}} _ {t - 1} + \Delta_ {t} \overline {{\boldsymbol {B}}} _ {t} x _ {t}, \quad y _ {t} = \overline {{\boldsymbol {C}}} _ {t} ^ {\top} \tilde {\boldsymbol {h}} _ {t}, \tag {23}
$$

□

# B.3 Proof of Proposition 4

Proposition 4 (Rotary Embedding Equivalence with Exponential-Trapezoidal Discretization). Discretizing a complex SSM with the exponential-trapezoidal rule (Proposition 1) yields the recurrence

$$
\boldsymbol {h} _ {t} = \alpha_ {t} \boldsymbol {h} _ {t - 1} + \beta_ {t} \left(\prod_ {i = 0} ^ {t - 1} \boldsymbol {R} _ {i} ^ {\top}\right) \boldsymbol {B} _ {t - 1} x _ {t - 1} + \gamma_ {t} \left(\prod_ {i = 0} ^ {t} \boldsymbol {R} _ {i} ^ {\top}\right) \boldsymbol {B} _ {t} x _ {t},
$$

$$
y _ {t} = \left[ \left(\prod_ {i = 0} ^ {t} \boldsymbol {R} _ {i} ^ {\top}\right) \boldsymbol {C} _ {t} \right] ^ {\top} \boldsymbol {h} _ {t}. \tag {11}
$$

Here, $\scriptstyle { R _ { t } }$ is the block-diagonal rotation matrix defined in Proposition 2.

Proof. We begin from the complex SSM (as in Prop. 2)

$$
\dot {\boldsymbol {h}} (t) = \operatorname{Diag} \left(A (t) + i \boldsymbol {\theta} (t)\right) \boldsymbol {h} (t) + \left(\boldsymbol {B} (t) + i \hat {\boldsymbol {B}} (t)\right) x (t),
$$

$$
y (t) = \operatorname{Re} \left(\left(\boldsymbol {C} (t) + i \hat {\boldsymbol {C}} (t)\right) ^ {\top} \boldsymbol {h} (t)\right),
$$

where $A ( t ) \in \mathbb { R }$ is a scalar and $\pmb { \theta } ( t ) , \pmb { B } ( t ) , \hat { \pmb { B } } ( t ) , \pmb { C } ( t ) , \hat { \pmb { C } } ( t ) \in \mathbb { R } ^ { N / 2 }$ .

Recall from Prop. 5,

$$
\boldsymbol {h} _ {t} \approx e ^ {\Delta_ {t} (A _ {t} + i \boldsymbol {\theta} _ {t})} \boldsymbol {h} _ {t - 1} + \int_ {\tau_ {t - 1}} ^ {\tau_ {t}} e ^ {(\tau_ {t} - \tau) (A _ {t} + i \boldsymbol {\theta} _ {t})} (\boldsymbol {B} (\tau) + i \hat {\boldsymbol {B}} (\tau)) x (\tau) d \tau .
$$

Applying Prop. 1 to the above integral, we get

$$
\boldsymbol {h} _ {t} = e ^ {\Delta_ {t} \left(A _ {t} + i \boldsymbol {\theta} _ {t}\right)} \boldsymbol {h} _ {t - 1} + \beta_ {t} e ^ {i \Delta_ {t} \boldsymbol {\theta} _ {t}} \left(\boldsymbol {B} _ {t - 1} + i \hat {\boldsymbol {B}} _ {t - 1}\right) x _ {t - 1} + \gamma_ {t} \left(\boldsymbol {B} _ {t} + i \hat {\boldsymbol {B}} _ {t}\right) x _ {t}, \tag {24}
$$

where

$$
\alpha_ {t} := e ^ {\Delta_ {t} A _ {t}}, \qquad \beta_ {t} := (1 - \lambda_ {t}) \Delta_ {t} e ^ {\Delta_ {t} A _ {t}}, \qquad \gamma_ {t} := \lambda_ {t} \Delta_ {t},
$$

Since $e ^ { \Delta _ { t } ( A _ { t } + i \pmb { \theta } _ { t } ) } = \alpha _ { t } e ^ { i \Delta _ { t } \pmb { \theta } _ { t } }$ and as shown in Prop. 2, multiplication by $e ^ { i \Delta _ { t } \theta _ { t } }$ is a block-diagonal rotation in real coordinates, we get the real ?? -dimensional recurrence

$$
\boldsymbol {h} _ {t} = \alpha_ {t} \boldsymbol {R} _ {t} \boldsymbol {h} _ {t - 1} + \beta_ {t} \boldsymbol {R} _ {t} \boldsymbol {B} _ {t - 1} x _ {t - 1} + \gamma_ {t} \boldsymbol {B} _ {t} x _ {t}, \tag {25}
$$

$$
y _ {t} = \boldsymbol {C} _ {t} ^ {\top} \boldsymbol {h} _ {t},
$$

where $R _ { t } : = \mathrm { B l o c k } \left( \{ R ( \Delta _ { t } \pmb { \theta } _ { t } [ i ] ) \} _ { i = 1 } ^ { N / 2 } \right)$ where $R ( \theta ) : = \left\lceil \sum _ { \sin \theta } { - \sin \theta } \right\rceil$ , and projections

$B _ { t } : = \left[ \frac { B _ { t } } { \hat { B } _ { t } } \right] , C _ { t } : = \left[ \frac { C _ { t } } { - \hat { C } _ { t } } \right]$ . Note that $\scriptstyle { R _ { t } }$ is orthogonal, so $R _ { t } ^ { - 1 } = R _ { t } ^ { \top }$ , and that $R _ { i } , R _ { j }$ commute, i.e., $R _ { i } R _ { j } = R _ { j } R _ { i }$

We define the following.

$$
\tilde {\boldsymbol {h}} _ {t} := \left(\prod_ {s = 0} ^ {t} \boldsymbol {R} _ {s} ^ {\top}\right) \boldsymbol {h} _ {t}, \quad \overline {{\boldsymbol {B}}} _ {t} := \left(\prod_ {s = 0} ^ {t} \boldsymbol {R} _ {s} ^ {\top}\right) \boldsymbol {B} _ {t}, \quad \overline {{\boldsymbol {C}}} _ {t} := \left(\prod_ {s = 0} ^ {t} \boldsymbol {R} _ {s} ^ {\top}\right) \boldsymbol {C} _ {t}.
$$

Left-multiplying equation (25) by $\Pi _ { s = 0 } ^ { t } R _ { s } ^ { \intercal }$ and using R⊤?? $\mathbf { } R _ { t } = I ,$ ,

$$
\tilde {\boldsymbol {h}} _ {t} = \alpha_ {t} \tilde {\boldsymbol {h}} _ {t - 1} + \beta_ {t} \overline {{\boldsymbol {B}}} _ {t - 1} x _ {t - 1} + \gamma_ {t} \overline {{\boldsymbol {B}}} _ {t} x _ {t},
$$

$$
\boldsymbol {y} _ {t} = \overline {{\boldsymbol {C}}} _ {t} ^ {\top} \tilde {\boldsymbol {h}} _ {t}.
$$

This is a vanilla scalar-transition SSM with data-dependent rotary embeddings absorbed into B, C via cumulative products of $R _ { s } ^ { \top }$ . □

# C MIMO for Mamba-3

Mamba with MIMO. With a given batch, head, and sequence position ??, consider the input ${ U } _ { t } ~ \in ~ \mathbb { R } ^ { D }$ . Also denote $P , R \in \mathbb { N }$ as the head dimension and MIMO rank, respectively. We first obtain SSM parameters via a set of projections defined in terms of tensor contraction notation as follows:

$$
\boldsymbol {B} _ {t} = \operatorname{contract} (D N R, D \rightarrow N R) (\boldsymbol {W} _ {B}, \boldsymbol {U} _ {t}) \quad \boldsymbol {C} _ {t} = \operatorname{contract} (D N R, D \rightarrow N R) (\boldsymbol {W} _ {C}, \boldsymbol {U} _ {t}),
$$

$$
\boldsymbol {X} _ {t} ^ {\prime} = \mathrm{contract} (P D, D \rightarrow P) (\boldsymbol {W} _ {X ^ {\prime}}, \boldsymbol {U} _ {t}) \qquad \qquad \boldsymbol {X} _ {t} = \mathrm{contract} (P R, P \rightarrow P R) (\boldsymbol {W} _ {X}, \boldsymbol {X} _ {t} ^ {\prime}),
$$

where $W _ { B } , W _ { C } , W _ { X ^ { \prime } } , W _ { X }$ are model parameters. Additionally, we obtain the residual gate term $\textstyle Z _ { t }$ in the same manner as $X _ { t }$ with weights $W _ { Z ^ { \prime } }$ and $W _ { Z }$ . This parameterization is used to prevent the parameter count from increasing by a factor of ??.

The state update and the SSM output are then computed via the following MIMO SSM:

$$
\boldsymbol {H} _ {t} = a _ {t} \boldsymbol {H} _ {t - 1} + \boldsymbol {B} _ {t} \boldsymbol {X} _ {t} ^ {\top} \in \mathbb {R} ^ {N \times P}, \quad \boldsymbol {Y} _ {t} = \boldsymbol {H} _ {t} ^ {\top} \boldsymbol {C} _ {t} \in \mathbb {R} ^ {P \times R}.
$$

Intermediate output $\mathbf { } Y _ { t } ^ { \prime }$ is obtained by the residual function ??, $Y _ { t } ^ { \prime } \gets \phi ( Y _ { t } , Z _ { t } )$ , where $\phi ( Y _ { t } , Z _ { t } ) : = Y _ { t } \odot \operatorname { S i L U } ( Z _ { t } )$ in our case. Finally, the layer output $O _ { t } \in \mathbb { R } ^ { D }$ is computed via the following down projections:

$$
\boldsymbol {O} _ {t} ^ {\prime} = \operatorname{contract} (P R, P R \rightarrow P) (\boldsymbol {W} _ {O ^ {\prime}}, \boldsymbol {Y} _ {t} ^ {\prime}) \quad \boldsymbol {O} _ {t} = \operatorname{contract} (P D, P \rightarrow D) (\boldsymbol {W} _ {O}, \boldsymbol {O} _ {t} ^ {\prime}).
$$

This formulation enhances the existing Mamba-3 architecture by providing a lightweight parameterization that transforms the set of independent SISO SSMs within each head into a set of MIMO SSMs.

MIMO Parameter Matching. The MIMO variant of Mamba-3 incurs additional parameters compared to its SISO counterpart. We therefore reduce the hidden dimension of the MLP layers to parameter match the SISO variants as follows:

<table><tr><td>Model</td><td>180M</td><td>440M</td><td>880M</td><td>1.5B</td></tr><tr><td>SISO MLP dim</td><td>1,500</td><td>2,048</td><td>3,072</td><td>4,096</td></tr><tr><td>MIMO MLP dim (R=4)</td><td>1,264</td><td>1,792</td><td>2,800</td><td>3,824</td></tr></table>

# D Experimental Details

Language Modeling. Our pretraining procedures follow those of Dao and Gu (2024)’s section D.2. All models at each scale follow the same procedure and were trained with bfloat16. The Mamba family of models were trained using the standard expand factor of 2 and a $d _ { \mathrm { s t a t e } }$ of 128 and head dimension of 64. The Transformer baselines follow Dao and Gu (2024), and the GDN baselines follow (S. Yang, Kautz, and Hatamizadeh 2025) where $q , k _ { \mathrm { d i m } } = 1 2 8 , v _ { \mathrm { d i m } } = 2 5 6$ . We utilize the Llama-3.1 tokenizer (Grattafiori et al. 2024) for all models.

We utilize LM Evaluation Harness (Gao et al. 2024) to test the zero-shot language modeling capabilities of our pretrained model on LAMBADA (OpenAI version) (Paperno et al. 2016), HellaSwag (Zellers et al. 2019), PIQA (Bisk et al. 2019), Arc-Easy/Arc-Challenge (Clark et al. 2018), WinoGrande (Sakaguchi et al. 2019), and OpenBookQA (Mihaylov et al. 2018).

Real-World and Synthetic Retrieval. For our real-world retrieval tasks, we evaluate on the common suite consisting of SWDE (S. Arora, Eyuboglu, et al. 2025), SQuAD (Rajpurkar, J. Zhang, and Liang 2018), FDA (S. Arora, Eyuboglu, et al. 2025), TriviaQA (Joshi et al. 2017), NQ (Kwiatkowski et al. 2019), and DROP (Dua et al. 2019). We utilize the cloze-formatted version of the aforementioned tasks provided by S. Arora, Eyuboglu, et al. (2025) and S. Arora, Timalsina, et al. (2024), as the original datasets are in a question-answering format, making it challenging for solely pretrained models. All tasks were truncated to match the training context length. The synthetic NIAH tasks (Hsieh et al. 2024) were also run with LM Evaluation Harness.

Table 9: Ablations of optional norm type (grouped vs default) and placement (pre- vs post-gate) on pretrained hybrid Mamba-3 SISO models at the 1.5B scale. All models have BCNorm. No additional norm demonstrates the strongest incontext retrieval performance on average, while pre-gate, grouped RMS results in the best performance on synthetic retrieval, especially on lengths longer than its training context. 

<table><tr><td>Mamba-3 Norm Type</td><td>LM Avg.</td><td>SWDE</td><td>SQD.</td><td>FDA</td><td>TQA</td><td>NQ</td><td>Drop</td><td colspan="3">NIAH-Single-1</td><td colspan="3">NIAH-Single-2</td><td colspan="3">NIAH-Single-3</td></tr><tr><td>Context Length</td><td>—</td><td></td><td></td><td colspan="2">2048</td><td></td><td></td><td>1024</td><td>2048</td><td>4096</td><td>1024</td><td>2048</td><td>4096</td><td>1024</td><td>2048</td><td>4096</td></tr><tr><td>No Norm</td><td>56.4</td><td>58.5</td><td>47.0</td><td>65.9</td><td>64.8</td><td>33.4</td><td>27.0</td><td>100.0</td><td>100.0</td><td>36.2</td><td>100.0</td><td>100.0</td><td>9.4</td><td>99.8</td><td>100.0</td><td>8.8</td></tr><tr><td>Post-Gate Default RMS</td><td>56.5</td><td>54.5</td><td>46.6</td><td>61.9</td><td>65.4</td><td>31.9</td><td>29.2</td><td>100.0</td><td>100.0</td><td>100.0</td><td>100.0</td><td>99.8</td><td>49.2</td><td>87.6</td><td>94.0</td><td>62.0</td></tr><tr><td>Pre-Gate Default RMS</td><td>55.9</td><td>55.4</td><td>46.9</td><td>67.3</td><td>65.4</td><td>33.0</td><td>28.1</td><td>100.0</td><td>100.0</td><td>86.2</td><td>100.0</td><td>100.0</td><td>97.8</td><td>99.2</td><td>97.8</td><td>90.2</td></tr><tr><td>Post-Gate Grouped RMS</td><td>56.2</td><td>51.4</td><td>46.7</td><td>56.8</td><td>64.2</td><td>30.4</td><td>27.6</td><td>100.0</td><td>100.0</td><td>79.4</td><td>100.0</td><td>100.0</td><td>65.8</td><td>93.8</td><td>97.0</td><td>9.6</td></tr><tr><td>Pre-Gate Grouped RMS</td><td>56.1</td><td>58.6</td><td>47.3</td><td>52.4</td><td>65.7</td><td>33.3</td><td>28.5</td><td>100.0</td><td>100.0</td><td>100.0</td><td>100.0</td><td>100.0</td><td>96.0</td><td>99.8</td><td>97.2</td><td>56.8</td></tr></table>

State-Tracking Synthetics. Training follows a sequence length curriculum that sets the minimum length to 3 and progresses the maximum length from 40 to 160. Final models are evaluated at 256 length. Each curriculum runs for $1 0 ^ { 4 }$ steps with batch size 256. We use one-layer models for Parity and three-layer models for Modular-arithmetic tasks. The state size is chosen to be 64, and we sweep ??model ∈ {32, 64} and 8 learning rates logarithmically spaced between $1 0 ^ { - 4 }$ and $1 0 ^ { - 2 }$ , reporting the best validation accuracy.

# E Additional Experimental Results

![](images/28e4e9d8256c504224f8fdcd7376253e228c66332a23b0993a6838c7bdf5f439.jpg)

<details>
<summary>line</summary>

| Context length | Train length = 2K | Gated DeltaNet | Mamba-2 | Mamba-3 |
| -------------- | ----------------- | -------------- | ------- | ------- |
| 1K             | 10.8              | 10.9           | 10.85   | 10.75   |
| 2K             | 10.4              | 10.5           | 10.45   | 10.35   |
| 4K             | 10.2              | 10.3           | 10.25   | 10.15   |
| 8K             | 10.15             | 10.2           | 10.2    | 10.05   |
| 16K            | 10.1              | 10.15          | 10.15   | 10.0    |
| 32K            | 10.05             | 10.1           | 10.15   | 9.95    |
</details>

Figure 4: Pretrained 1.5B models’ performance on the held-out FineWeb-Edu test set at varying context lengths. Mamba-3 exhibits strong length extrapolation while Mamba-2 falters at longer contexts.

![](images/1c2c06d791c8402e5d9b10e95073aa6bf5eb46205a126c1878014050834dab68.jpg)

<details>
<summary>line</summary>

| Global Step | GatedDeltaNet | Mamba-2 | Mamba-3 SISO | Mamba-3 MIMO |
| ----------- | ------------- | ------- | ------------ | ------------ |
| 20000       | 13.5          | 13.7    | 13.6         | 13.4         |
| 30000       | 13.0          | 13.2    | 13.1         | 12.8         |
| 40000       | 12.5          | 12.7    | 12.6         | 12.3         |
| 50000       | 12.0          | 12.2    | 12.1         | 11.8         |
| 60000       | 11.5          | 11.7    | 11.6         | 11.3         |
| 70000       | 11.0          | 11.2    | 11.1         | 10.8         |
| 80000       | 10.7          | 10.9    | 10.8         | 10.5         |
| 90000       | 10.5          | 10.7    | 10.6         | 10.3         |
</details>

Figure 5: Mamba-3 demonstrates better pretraining performance compared to strong baselines like Mamba-2 and Gated DeltaNet. These are the validation perplexity on FineWeb-Edu of our fully pretrained 1.5B models.

We also compare the effectiveness of state size usage of Mamba variants to a Gated DeltaNet baseline in Figure 6. We highlight the difficulty of directly comparing GDN versus Mamba-style models due to the differing head structure (multihead for GDN compared to multi-value for Mamba). Our experiments hold GDN’s $v _ { e x p a n d }$ to 2 and decrease the head dimension accordingly to vary the relative total state size. Similar to Figure 3, we train 440M models to 2× Chinchilla tokens (40× token-to-parameter ratio) and sweep across $d _ { \mathrm { s t a t e } } ~ = ~ \{ 3 2 , 6 4 , 1 2 8 \}$ for the Mamba models and $d _ { \mathrm { h e a d d i m } } =$ {32, 64, 128} for GDN. We parameter match all models.

![](images/161d407509da9ede75717908e196c0292d3682778dbc540a42493f3f3a37d715.jpg)

<details>
<summary>line</summary>

| Relative Total State Size | Mamba-2 | Mamba-3 | Mamba-3 MIMO | Gated DeltaNet |
| ------------------------- | ------- | ------- | ------------ | -------------- |
| 10^4                      | 15.0    | 14.8    | 14.7         | 14.9           |
| 10^5                      | 14.9    | 14.7    | 14.6         | 14.8           |
| 10^6                      | 14.8    | 14.6    | 14.5         | 14.7           |
</details>

Figure 6: Exploration of state size (inference speed proxy) versus pretraining perplexity (performance proxy). Mamba-3 and Mamba-3 MIMO continue to set the Pareto frontier.

# F Architecture Ablations

We explore our model architecture ablations in this section. All models are trained at the 440M scale to Chinchilla optimal number of tokens (20× tokens to parameters) with the same experimental procedures as our pretrained models as covered in Appendix D unless otherwise stated.

B, C Bias Parameterization. The Mamba-3 model’s separate ?? and ?? biases are head-specific and channel-wise and added to both B and C after the QK-Norm. While the biases in the final Mamba-3 model are trainable, data-independent parameters and initialized to all ones, we explore various bias parameterizations in Table 10a. We find our models are not very sensitive to the initialization of the biases as long as they are positive. We choose the all-ones initialization due to its simplicity.

We also explore the impact of removing the ?? or ?? bias on performance in Table 10b (bias is initialized with our default parameterization when utilized). Unlike in Yu and Erichson (2025), which finds that ?? bias by itself is able to improve performance on Mamba-1, our experiments find that only having ?? bias hurts performance slightly and that ?? and ?? biases have synergistic properties.

<table><tr><td>Bias Init.</td><td>Trainable</td><td>ppl ↓</td></tr><tr><td>1.0</td><td>√</td><td>15.72</td></tr><tr><td>0.0</td><td>√</td><td>16.57</td></tr><tr><td>1.0</td><td>×</td><td>15.80</td></tr><tr><td> $\mathcal{U}(0,1)$ </td><td>√</td><td>15.76</td></tr><tr><td> $\mathcal{U}(-1,1)$ </td><td>√</td><td>16.07</td></tr></table>

(a) Effect of parameterization of the ?? and ?? bias on model performance, measured by pretraining perplexity. We find our default initialization of all-ones (first row) provides the best performance, but performance is not sensitive as long as biases are positive.

<table><tr><td>B Bias</td><td>C Bias</td><td>ppl ↓</td></tr><tr><td>×</td><td>×</td><td>16.52</td></tr><tr><td>√</td><td>×</td><td>16.68</td></tr><tr><td>×</td><td>√</td><td>15.98</td></tr><tr><td>√</td><td>√</td><td>15.69</td></tr></table>

(b) Applying a bias to both ?? and ?? leads to the best performance. Only applying ?? bias (Block-Biased (Yu and Erichson 2025) Mamba-3 variant) does not provide significant gains over the no-bias baseline.

Table 10: Ablations on ??, ?? bias initialization (left) and presence (right) for Mamba-3.

# G Inference Kernel Latency Analysis

# G.1 Kernel Implementations and Fusion Structure

In Table 6, we detail the DSL (Triton, TileLang, CuTe, PyTorch) and the fusion level of the kernels used in our latency analysis. For Mamba-2 and Gated DeltaNet (GDN), we directly use the publicly released Triton kernels from the respective authors. For Mamba-3, we implement new inference kernels with a comparable fusion structure: the forward SISO uses a Triton kernel fused with rotary position embeddings and the forward MIMO uses a TileLang kernel with the same fusion level while the decode path uses a CuTe kernel fused with gating and MIMO projection.

In Tables 11 and 12, we abbreviate IP = input projection, Conv = 1D convolution, Gate = gating, OP = output projection. Colors indicate implementation backend (Torch, Triton, TileLang, CuTe).

Table 11: Kernel DSL and fusion structure for forward (prefill) kernels. 

<table><tr><td>Model (Forward)</td><td>Kernel DSL</td><td>Fusion Level</td></tr><tr><td>Mamba-2</td><td>Triton</td><td>IP, Conv, SSM, Gate, OP</td></tr><tr><td>Gated DeltaNet</td><td>Triton</td><td>IP, Conv, Chunked Delta, Gate, OP</td></tr><tr><td>Mamba-3 (SISO)</td><td>Triton</td><td>IP, SSM+Rotary+Gate, OP</td></tr><tr><td>Mamba-3 (MIMO)</td><td>TileLang</td><td>IP, SSM+Rotary+Gate, OP</td></tr></table>

# G.2 Extended Prefill and Prefill+Decode Latency Measurements

Models. We benchmark Mamba-3 1.5B (SISO), Mamba-2 1.5B, Gated DeltaNet 1.5B, and a strong Transformer baseline implemented via the vLLM engine (v0.11.0) with Llama-3.2 1B.6 All recurrent models are trained at the 1.5B scale with $d _ { \mathrm { m o d e l } } = 2 0 4 8$ and 24 layers. For Mamba variants we set state size as 128 and head dimension 64; for GDN we use QK head dimension as 128.

Table 12: Kernel DSL and fusion structure for decode kernels. 

<table><tr><td>Model (Decode)</td><td>Kernel DSL</td><td>Fusion Level</td></tr><tr><td>Mamba-2</td><td>Triton</td><td>IP, Conv, SSM, Gate, OP</td></tr><tr><td>Gated DeltaNet</td><td>Triton</td><td>IP, Conv, Recurrent Delta, Gate, OP</td></tr><tr><td>Mamba-3 (SISO)</td><td>CuTe + Triton</td><td>IP, Rotary, SSM+Gate, OP</td></tr><tr><td>Mamba-3 (MIMO)</td><td>CuTe + Triton</td><td>IP, Rotary, SSM+Gate, OP</td></tr></table>

Setting. Sequence lengths were swept over ?? ∈ {512, 1024, 2048, 4096, 16384} for prefill, with an equal number of tokens decoded. For all sequence lengths, we use a batch size of 128. To report vLLM numbers at sequence length 16384, we measure performance at the same sequence length with batch size 16. We then scale the result by a factor of 8 to approximate performance at batch size 128 since direct measurement at this setting exceeds GPU memory. This provides a reasonable estimate because each batch is processed independently by each SM on the GPU, so we expect performance of Transformer models to scale linearly with batch size. For recurrent models, when the size of input and output tensors exceeds GPU memory at sequence length 16384, we utilize a state passing approach that processes the sequence in two halves while propagating the hidden state between segments to avoid materializing the entire sequence at once. We use a single H100-SXM 80GB GPU and report wall-clock times (in seconds) over three repetitions.

We observe that (i) Mamba-3 adds minimal forward-pass cost, showing that the exponential-trapezoidal update, complex state tracking, and MIMO parameterization remain lightweight; (ii) decode latency is competitive across recurrent models; and (iii) recurrent mixers scale more gently with context length than vLLM Llama-3.2-1B, which grows much faster with ?? due to KV-cache overhead.