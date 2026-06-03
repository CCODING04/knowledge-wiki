# RydbergGPT

David Fitzek,1, 2 Yi Hong Teoh,3 Hin Pok Fung,3 Gebremedhin A. Dagnew,3 Ejaaz Merali,3 M. Schuyler Moss,3 Benjamin MacLellan,3 and Roger G. Melko3, 4

1Department of Microtechnology and Nanoscience, Chalmers University of Technology, 412 96 Gothenburg, Sweden

2Volvo Group Trucks Technology, 405 08 Gothenburg, Sweden 3Department of Physics and Astronomy, University of Waterloo, 200 University Ave. West, Waterloo, Ontario N2L 3G1, Canada

4Perimeter Institute for Theoretical Physics, Waterloo, Ontario N2L 2Y5, Canada (Dated: June 3, 2024)

We introduce a generative pretained transformer (GPT) designed to learn the measurement outcomes of a neutral atom array quantum computer. Based on a vanilla transformer, our encoderdecoder architecture takes as input the interacting Hamiltonian, and outputs an autoregressive sequence of qubit measurement probabilities. Its performance is studied in the vicinity of a quantum phase transition in Rydberg atoms in a square lattice array. We explore the ability of the architecture to generalize, by producing groundstate measurements for Hamiltonian parameters not seen in the training set. We focus on examples of physical observables obtained from inference on three different models, trained in fixed compute time on a single NVIDIA A100 GPU. These can act as benchmarks for the scaling of larger RydbergGPT models in the future. Finally, we provide RydbergGPT open source, to aid in the development of foundation models based off of a wide variety of quantum computer interactions and data sets in the future.

## I. INTRODUCTION

Generative models have emerged as a key technology for predicting the probabilistic behavior of a quantum system. Their most basic task is to produce a target sequence representing qubit measurement outcomes; e.g. projective measurements distributed according to the Born rule of quantum mechanics. A wide variety of architectures have been explored for this purpose, from restricted Boltzmann machines [1–9], to recurrent neural networks [5, 10–16] and transformers [17–24]. While the above models have been trained to output target sequences drawn from a single parameterized distribution, the utility of generative models can be expanded by adopting modern encoder-decoder architectures. In this case, the encoder takes a source sequence and maps it to a context vector. This is then passed to the decoder, which combines it with other inputs and maps it to the target sequence.

The most powerful architecture to emerge recently is the attention-based transformer [25], variations of which underlie most of the large language models (LLMs) being developed by academia and industry today [26–31]. A key challenge in physics that can be tackled by the vanilla encoder-decoder transformer structure is the task of predicting the output of a quantum computer given its experimental settings. In the simplest example, the source sequence is a description of an interacting Hamiltonian, and the target sequence is the conditional probability of each qubit measurement outcome, selected from a dictionary of size two. Viewing the task as a language problem, the self-attention mechanism encodes context, or correlations, between qubit measurement outcomes. Self-attention has been shown to be a suitable mechanism of encoding the possible long-range correlations – including entanglement – found in quantum systems without the need to pass hidden or latent vectors along the sequence [17, 19, 20]. The impressive demonstrations of scaling in large language models gives hope that the transformer architecture will benefit quantum computers as they continue to grow in size and capability [32].

In this work, we train an attention-based transformer to learn the distribution of qubit measurement outcomes corresponding to a Hamiltonian describing an array of interacting Rydberg atoms. Using the encoder-decoder architecture, we use simulated Rydberg occupation data drawn from a two-dimensional qubit array to train three different models. Once trained, each model can produce new data via autoregressive sampling of the decoder. In the case of a Rydberg atom array in its groundstate, the autoregressive output can be interpreted as the complete quantum wavefunction, allowing for the calculation of many physical observables of interest. We report results for estimators of the energy and other physical observables. By varying the Hamiltonian that is input to the encoder, we find that the transformer is able to accurately predict qubit measurement outcomes in regions outside of the training regime. Our results give optimism that attention-based transformer models are well-positioned to provide a powerful approach for predicting the properties of quantum many-body systems.

## II. RYDBERG ATOM ARRAY PHYSICS

Rydberg atoms arrays are a powerful platform for quantum information processing where interacting qubits are encoded with the electronic ground state |g⟩ and excited (Rydberg) state |r⟩ for each atom [33–37]. We consider a system of $N = \dot { L } \times L$ atoms arranged on a square lattice. The governing Hamiltonian defining the Rydberg atom array interactions has the following form:

$$
\hat {H} = \sum_ {i <   j} \frac {C _ {6}}{\| \mathbf {r} _ {i} - \mathbf {r} _ {j} \| ^ {6}} \hat {n} _ {i} \hat {n} _ {j} - \delta \sum_ {i = 1} ^ {N} \hat {n} _ {i} - \frac {\Omega}{2} \sum_ {i = 1} ^ {N} \hat {\sigma} _ {i} ^ {x}, \tag {1}
$$

$$
C _ {6} = \Omega \left(\frac {R _ {b}}{a}\right) ^ {6}, \quad V _ {i j} = \frac {a ^ {6}}{\| \mathbf {r} _ {i} - \mathbf {r} _ {j} \| ^ {6}}, \tag {2}
$$

where $\hat { \sigma } _ { i } ^ { x } \ = \ | g \rangle _ { i } \langle r | _ { i } + | r \rangle _ { i } \langle g | _ { i }$ , the occupation number operator $\hat { n } _ { i } = \textstyle { \frac { 1 } { 2 } } \left( \hat { \sigma } _ { i } + \mathbb { 1 } \right) = | r \rangle _ { i } \langle r | _ { i }$ and $\hat { \sigma } _ { i } = | r \rangle _ { i } \langle r | _ { i } -$ $| g \rangle _ { i } \langle g | _ { i }$ . The experimental settings of a Rydberg atom array are controlled by the detuning from resonance $\delta ,$ Rabi frequency Ω, lattice length scale a and the positions of the atoms $\{ \mathbf { r } _ { i } \} _ { i } ^ { N }$ . From Eq. (2), we obtain a symmetric matrix V, that encapsulates the relevant information about the lattice geometry, and derive the Rydberg blockade radius $R _ { b }$ , within which simultaneous excitations are penalized [33, 34]. Finally, for the purposes of our study, the atom array is considered to be affected by thermal noise, in equilibrium at a temperature $T = 1 / \beta$ . The experimental settings are thus captured by the set of parameters $\mathbf { x } = ( \Omega , \delta / \Omega , R _ { b } / a , \mathbf { V } , \beta \Omega )$ . By adjusting the free parameters in the Rydberg Hamiltonian, the system can be prepared in various phases of matter, separated by distinct phase transitions [37–42].

Rydberg atom array experiments are able to perform projective measurements of the qubit states in the occupation basis. These measurements are informationally complete at $T = 0$ due to the positive real-valued ground state wavefunction [37, 43–45]. In the next section, we consider these projective measurements as training vectors for an unsupervised learning strategy for our generative model. The goal of the generative model after training will be to predict, given a Hamiltonian, the distribution of projective measurements in the quantum system.

## III. TRANSFORMER ARCHITECTURE

In order to learn the qubit measurement distribution of the Rydberg atom array, we employ the transformer encoder-decoder architecture [25]. These generative models are universal sequence-to-sequence function approximators and, granted sufficient tunable parameters $\theta ,$ can encode arbitrarily complex functions [46]. Transformers belong to the class of generative models known as autoregressive models. Autoregressive models learn conditional probability distributions over the $N$ $\sigma ~ = ~ \{ \sigma _ { i } \} _ { i } ^ { N }$ $p _ { \theta } ( \sigma _ { i } | \sigma _ { i - 1 } , \ldots , \sigma _ { 1 } )$ . The joint distribution that arises from these conditionals can be used to represent the likelihood of measurement outcomes,

$$
p _ {\theta} (\boldsymbol {\sigma}) = \prod_ {i = 1} ^ {n} p _ {\theta} \left(\sigma_ {i} \mid \sigma_ {i - 1}, \dots , \sigma_ {1}\right). \tag {3}
$$

![](images/2f33483f6f15d898cde17a7c4b0af30c277bf15ae5b9c792b25d2df5427c0543.jpg)

<details>
<summary>flowchart</summary>

```mermaid
graph TD
  A["Transformer Encoder"] --> B["FFNN"]
  A --> C["MHA (Self)"]
  B --> D["context"]
  C --> D
  D --> E["FFNN"]
  D --> F["MHA (Cross)"]
  D --> G["MHA (Self, Causal)"]
  E --> H["Transformer Decoder"]
  F --> H
  G --> H
  H --> I["PosEmb"]
  H --> J["PosEmb"]
  H --> K["Embedding"]
  L["GraphNN"] --> M["PosEmb"]
  M --> N["Transformer Decoder"]
  O["x = {Ω, δ/Ω, Rb/a, V, βΩ}"] --> P["Measure"]
  Q["σ = {σ1, σ1, ..., σN}"] --> R["σ = {σ1, σ1, ..., σN}"]
    style A fill:#d4edda,stroke:#333
    style H fill:#d4edda,stroke:#333
```
</details>

Figure 1. Overview of RydbergGPT. The bottom section represents the data from the physical system used in the architecture. On the left is a diagram representing the experimental settings x of the system and on the right is a corresponding projective measurement $\sigma$ . The experimental settings are inputs to the encoder portion of the model, composed of a graph neural network and the transformer encoder, and is processed to form a context vector. This context vector is combined with the sample to obtain a chain of conditional probabilities from the transformer decoder, the product of which is the probability of obtaining the sample from the system. The sequence of conditional probabilities is mapped onto the 2D lattice with a “snake” path as illustrated.

This is the decoder output, which can be sampled to infer any number of qubit measurements. This output can be related to a pure quantum wavefunction for example through the Born rule $p _ { \theta } ( \pmb { \sigma } ) = | \Psi _ { \theta } ( \pmb { \sigma } ) | ^ { 2 }$ . Additionally, under the assumption of a positive real-valued wavefunction, the transformer’s output captures the full quantum state, i.e. $\Psi _ { \boldsymbol \theta } ( { \pmb \sigma } ) = \sqrt { p _ { \boldsymbol \theta } ( { \pmb \sigma } ) } [ 1 0 , \bar { 3 } 3 ]$ , where θ denotes the model parameters.

An encoder that maps the experimental Hamiltonian settings to a context vector can be used to condition this decoder. The encoder-decoder architecture that we use is illustrated in Fig. 1 and follows the overall design introduced by Vaswani et al. [25].

Note that the source sequence for our encoder, the experimental Hamiltonian settings x, have a natural graph representation. The interactions V can be considered as the edge attributes and the remaining variables node attributes. The field of machine learning has proposed a multitude of models for processing such graphs [47]. In our architecture, we choose to process the graph with a convolutional graph neural network [47, 48]. This allow us to map the graph, which scales quadratically in the number of atoms $N ,$ to a sequence representation that scales linearly. To further capture correlations, we feed the sequence to the vanilla transformer encoder, consisting of multiple self multi-head attention and feedforward blocks, and obtain the context vector. The decoder autoregressively parameterizes the equilibrium state of the system with respect to the context via an attention mechanism between the context and the intermediate state within the decoder. The choice of hyperparameters for the architecture is outlined in Table I.

Table I. The transformer encoder-decoder architecture and training parameters. Including the dimension of the feedforward network layer $( d _ { \mathrm { f f } } )$ , the model dimension $\left( d _ { \mathrm { m o d e l } } \right)$ , the graph dimension $( d _ { \mathrm { g r a p h } } )$ as well as the total number of trainable parameters.

<table><tr><td>Parameter</td><td>Value</td></tr><tr><td colspan="2">Neural network architecture</td></tr><tr><td> $d_{\text{ff}}$ </td><td>128</td></tr><tr><td> $d_{\text{model}}$ </td><td>32</td></tr><tr><td> $d_{\text{graph}}$ </td><td>64</td></tr><tr><td>num heads</td><td>8</td></tr><tr><td>num blocks encoder</td><td>1</td></tr><tr><td>num blocks decoder</td><td>3</td></tr><tr><td>num graph layers</td><td>2</td></tr><tr><td>trainable params</td><td>66562</td></tr><tr><td colspan="2">Training hyperparameters</td></tr><tr><td>batch size</td><td>1024</td></tr><tr><td>optimizer</td><td>AdamW</td></tr><tr><td>dropout</td><td>0.1</td></tr><tr><td>learning rate</td><td>0.001</td></tr><tr><td>learning rate schedule</td><td>Cosine annealing warm start</td></tr><tr><td> $T_0$ </td><td>1</td></tr><tr><td> $T_{\text{mult}}$ </td><td>2</td></tr><tr><td> $\eta_{\text{min}}$ </td><td>0.00001</td></tr><tr><td>dataset buffer</td><td>50</td></tr></table>

A powerful property of autoregressive models is the ability to perform independent and identically distributed sampling without the use of Markov chain Monte Carlo (MCMC). To perform sampling, we input the experimental settings of interest to our encoder and obtain the context vector as output. Following that, the decoder, conditioned on this context, takes as input a starting token and samples the first element of the sequence. Then, we iteratively sample the $i ^ { \mathrm { t h } }$ token conditioned on all tokens preceding it. We traverse the lattice of atoms systematically with the snake path convention, shown in the bottom right of Fig. 1.

## IV. TRAINING TRANSFORMER MODELS

We follow a data-driven training procedure, where we train transformers on a synthetic dataset  composed of pairs of source and target sequences. The former corresponds to experimental settings x, input to the encoder, and the latter corresponds to binary qubit measurement data, input to the decoder. Our target sequences are simulated Rydberg occupation measurements, produced via Stochastic Series Expansion quantum Monte Carlo (QMC) method described in Ref. [44].

We employ our QMC to produce uncorrelated samples, which we collect across a wide range of settings. Specifically, we choose values of the inverse temperature βΩ within the set 0.5, 1, 2, 4, 8, 16 , the detuning parameter $\delta / \Omega$ over the range [ 0.364, 3.173], the Rydberg blockade $R _ { b } / a$ within 1.05, 1.15, 1.3 , and the linear system size L for the values 5, 6, 11, 12, 15, 16 . Without loss of generality, we take $\Omega = 1$ henceforth. For each configuration, we generate a dataset containing $| \mathcal { D } | = 1 0 ^ { 5 }$ entries, each corresponding to a binary measurement sampled from the QMC simulation. The datasets are selected to explore $\delta / \Omega$ values near a quantum phase transition in the square-lattice Rydberg atom arrays, which occurs at approximately $\delta / \Omega = 1 . 1$ [44].

A transformer architecture with parameters θ is trained in an unsupervised manner with a dataset  by minimizing the Kullback-Leibler (KL) divergence, resulting in the loss function:

$$
\mathcal {L} (\theta) \approx - \frac {1}{| \mathcal {D} |} \sum_ {\boldsymbol {\sigma} \in \mathcal {D}} \ln p _ {\theta} (\boldsymbol {\sigma}). \tag {4}
$$

This loss is minimized when the decoder output and the target distributions are equal. We initialize each model using the method introduced by Glorot et al. [49] We use the AdamW optimizer [50], which is an extension to stochastic gradient descent with an adaptive learning rate and weight regularization, in combination with a cosine annealing warm restart learning rate scheduler [51]. Details for the training hyperparameters can be found in Table I.

In this manuscript, we train three models with different subsets of the simulated data. Specifically, the models are all trained on data at $R _ { b } / a = 1 . 1 5$ and across the values for $\delta / \Omega$ and $\beta \Omega$ . However, each model is trained with different sets of linear size $L .$ Model $M _ { 1 }$ is trained with data for systems of size $L = 5 , 6 ,$ , model $M _ { 2 }$ with $L = 5 , 6 , 1 1$ , 12 and model $M _ { 3 }$ with $L = 5 , 6 , 1 1 , 1 2 , 1 5 , 1 6 .$ , refer to Table II for the total number of tokens, i.e. measurement outcome of a single qubit, for each lattice size. $\mathrm { A s }$ we generate $1 0 ^ { 5 }$ samples for each lattice size, the larger lattice sizes have more tokens compared to the smaller ones.

We conducted training on a single A100 GPU for 85 hours. The training datasets for all three models are of the order of $1 0 ^ { 8 }$ , while during training, all models processed tokens on the order of $1 0 ^ { 1 0 }$ . We summarize the relevant training information in Table III.

Table II. Number of tokens, in units of $1 0 ^ { 8 }$ , contained in our dataset for various sizes $L .$ Each token corresponds to the measurement outcome of a single Rydberg qubit. For each configuration, i.e. size and experimental settings, we have a total of $\mathrm { 1 0 ^ { 5 } }$ samples, with each sample containing a total of $N = L \times L$ measurements.

<table><tr><td>Lattice size,  $L$ </td><td>5</td><td>6</td><td>11</td><td>12</td><td>15</td><td>16</td></tr><tr><td>Tokens ( $10^{8}$ )</td><td>1.5</td><td>2.16</td><td>7.26</td><td>8.64</td><td>13.5</td><td>15.4</td></tr></table>

Table III. Details on the training of each model, including epochs trained, the amount of tokens in the training dataset, in units of $1 0 ^ { 8 }$ , and the total number of tokens processed during training, in units of $1 0 ^ { 1 0 }$ . The models were each trained for a constant amount of time, 85 hours, on an Nvidia A100.

<table><tr><td>Model</td><td> $M_1$ </td><td> $M_2$ </td><td> $M_3$ </td></tr><tr><td>Epochs</td><td>116</td><td>40</td><td>17</td></tr><tr><td>Tokens in dataset ( $10^8$ )</td><td>3.66</td><td>19.6</td><td>48.4</td></tr><tr><td>Tokens processed ( $10^{10}$ )</td><td>4.25</td><td>7.82</td><td>8.23</td></tr></table>

## V. INFERENCE WITH TRAINED MODELS

In this section, we perform inference using the trained model and study the disordered-to-checkerboard phase transition of the Rydberg atom array, governed by the dimensionless detuning $\delta / \Omega$ . First, samples are drawn from the model in accordance to the method described at the end of Section III. The samples are then used to obtain predictions of physical observables. We compare our model’s predictions with estimates obtained from QMC simulations [44]. For Rydberg atom arrays, QMC is able to obtain an estimate of the observables that can be considered exact, within statistical errors. In showing that our model’s predictions of these observables are in good agreement with the QMC values, we illustrate the efficacy of data-driven training as a technique for predicting Rydberg atom array measurement outcomes for ground states. Further, we explore our trained models’ ability to generalize away from the ground state and also to system sizes not represented in the training data.

In order to construct our estimators below, we draw samples from our model decoder. In our implementation, the complexity of sampling with respect to the system size $N \overset { \vartriangle } { = } L \times \boldsymbol { L }$ is of order $\mathcal { O } ( N ^ { 3 } )$ . However, this complexity can theoretically be reduced to $\mathcal { O } ( N ^ { 2 } )$ by caching the appropriate intermediate values in the attention calculation.

## A. Physical observables

Physical quantities that are diagonal in the occupation basis can be directly computed from the samples drawn from the model. One such quantity is the staggered magnetization for the square-lattice Rydberg atom array. The staggered magnetization is significant as it is the order parameter for the disorder-to-checkerboard quantum phase transition [52], and it can be calculated with:

$$
\langle \hat {\sigma} ^ {s t a g} \rangle \approx \frac {1}{N _ {s}} \sum_ {\pmb {\sigma} \sim p _ {\theta} (\pmb {\sigma})} \frac {1}{N} \left| \sum_ {i = 1} ^ {N} (- 1) ^ {i} (n _ {i} (\pmb {\sigma}) - 1 / 2) \right|, (5)
$$

where i runs over all $N = L \times L$ atoms using the snake path convention of Fig. 1. Here, $n _ { i } ( { \pmb \sigma } ) = \langle { \pmb \sigma } | r _ { i } \rangle \langle r _ { i } | { \pmb \sigma } \rangle$ is the occupation number operator acting on atom i in a given configuration $\sigma .$ .

In contrast, we consider an off-diagonal observable, where we must make use of the ground state wave function amplitudes of the inferred samples $\Psi ( { \pmb \sigma } ) = \sqrt { p _ { \theta } ( { \pmb \sigma } ) }$ . As an example, we examine the spatially averaged expectation value of $\hat { \sigma } ^ { x }$ , which is defined as

$$
\langle \hat {\sigma} ^ {x} \rangle \approx \frac {1}{N _ {s}} \sum_ {\boldsymbol {\sigma} \sim p _ {\theta} (\boldsymbol {\sigma})} \frac {1}{N} \sum_ {\boldsymbol {\sigma} ^ {\prime} \in \mathrm{SSF} (\boldsymbol {\sigma})} \frac {\Psi_ {\theta} (\boldsymbol {\sigma} ^ {\prime})}{\Psi_ {\theta} (\boldsymbol {\sigma})}, \tag {6}
$$

where $\operatorname { S S F } ( \pmb { \sigma } )$ is the set of configurations that are connected to σ by a single spin flip (SSF).

Finally, we consider an estimate of the ground state energy ⟨E⟩, which is defined as

$$
\langle E \rangle \approx \frac {1}{N _ {s}} \sum_ {\boldsymbol {\sigma} \sim p _ {\theta} (\boldsymbol {\sigma})} \frac {\langle \boldsymbol {\sigma} | \hat {H} | \Psi_ {\theta} \rangle}{\langle \boldsymbol {\sigma} | \Psi_ {\theta} \rangle}. \tag {7}
$$

This observable can be efficiently evaluated for local nondiagonal operators [3, 53–55]. More detailed derivations of Eq. (6) and Eq. (7) can be found in Appendix A.

It is important to emphasize that these estimates of off-diagonal observables are appropriate only when the output of the decoder can be interpreted as the normalized wavefunction amplitude, $\Psi _ { \theta } ( \pmb { \sigma } ) = \sqrt { p _ { \theta } ( \pmb { \sigma } ) }$ . In particular, this correspondence is valid when the system is a pure state and the wavefunction can be assumed to be real and positive in the occupation basis, as is the case for the Rydberg Hamiltonian in its $T = 0$ ground state. Importantly, the use of the decoder output as a wave function amplitude is no longer valid for finite temperature states. While the above estimates can still be computed, $\Psi _ { \boldsymbol { \theta } } ( \pmb { \sigma } )$ is not able to capture the physics of the thermal state, as is demonstrated in our results which follow.

## B. Results

We now demonstrate the results of the trained models across parameter regimes and observables. In $\mathrm { F i g . ~ 2 }$ we illustrate the performance of model $M _ { 1 }$ on the three observables introduced in Section V $\mathrm { A }$ as a function of $\delta / \Omega _ { ; }$ , for $R _ { b } / a = 1 . 1 5 , \beta \Omega = 1 6 . 0$ . The estimators are calculated over $N _ { s } = 1 0 ^ { 5 }$ samples. The predictions are benchmarked against the QMC observables calculated from $1 0 ^ { 5 }$ decorrelated samples, which we take as the ground truth. At $\beta \Omega = 1 6$ , the temperature is sufficiently low for the

![](images/ad45108715b1351545e860eb6c97347b7cbe5587213fed82ff777c41ee0ac4c7.jpg)  
Figure 2. Model predictions of multiple observables across the disordered-to-checkerboard phase transition, which is governed by the dimensionless detuning, $\delta / \Omega .$ The observables include, (a) energy, (b) site-averaged x-magnetization and (c) the staggered magnetization. Here, blue points correspond to observables estimated from projective measurements sampled from the trained model $( \mathrm { i . e . }$ , out-of-distribution), red points indicate parameters contained within the training dataset $( \mathrm { i . e . }$ , in-distribution), and dotted black lines correspond to the exact observables.

Rydberg atom array to be in its groundstate to a good approximation. The model shows good agreement with the QMC estimates for the energy and staggered magnetization. As for the x-magnetization, we observe a slight deviation from the QMC estimates in the tails. We conclude that the trained model is able to generalize well to dimensionless detunings, $\delta / \Omega$ , that lie outside of the training data set, when the system is restricted to the groundstate.

Next, we investigate how well the model generalizes away from the groundstate. In Fig. 3 we illustrate predictions made by model $M _ { 1 }$ with the same strategy, except temperature $T = 1 / \beta$ is varied instead of the detuning. We see a strong disagreement between the exact observables and the model-obtained estimates at high temperatures. In our architecture, the decoder represents a probability distribution over configurations in the Rydberg occupation basis, which can be mapped one-to-one onto a positive wavefunction of a pure state. As mentioned, the $T = 0$ ground state of the Rydberg Hamiltonian Eq. (1) is known to take such a form, and thus the model performs well for the ground state, e.g. low temperatures. However, as the temperature is increased, the system becomes a well-mixed Gibbs state, which can no longer be accurately represented with a positive wavefunction. As such, the output of the decoder is incapable of accurately representing this state. The model is merely approximating a probability distribution that results in identical occupation-basis measurement likelihoods. This results in the incorrect estimate of off-diagonal observables, which require the wave function interpretation of the decoder output $\Psi _ { \theta } ( \pmb { \sigma } ) = \sqrt { p _ { \theta } ( \pmb { \sigma } ) }$ , as in Eq. (6). To appropriately capture such high temperature states, one might employ more sophisticated methods such as a complex density matrix [56] or minimally entangled typical thermal states (METTS) [57, 58].

This is particularly evident in Fig. 3 at the limit of large temperature. Here, the system tends to the fullymixed state where all states are equi-probable. The positive wavefunction that shares the same computational basis probability as this state is the equi-superposition of all states. This state corresponds to the maximum eigenstate of the x-magnetization, leading to the divergence in Fig. 3 between the exact QMC and the trained model estimators at high temperatures, where ⟨σˆx⟩ becomes significantly over-estimated. This is further supported by the fact that the high-temperature estimates of the staggered magnetization are somewhat accurate. Again, this behavior is due to the fact that this diagonal estimator relies only on the computational basis probabilities with which certain configurations are sampled.

Finally, we assess the ability of our transformer to generalize to larger system sizes beyond those included in the training set. For this we use all three trained models, $M _ { 1 }$ , $M _ { 2 }$ and $M _ { 3 }$ . Figure 4 presents the energy evaluations from each of our three trained models, averaged over $1 0 ^ { 4 }$ samples. These models were trained on consecutively larger datasets as previously described in Table III. We first observe that the model $M _ { 1 }$ trained on the smallest dataset, containing only data from lattice sizes $L = 5 , 6 ,$ captures the $L = 5$ energy accurately but struggles to generalize to larger system sizes. Interestingly, the models trained on more extensive datasets do not accurately capture the properties of their respective training sets, with the energy estimates deviating significantly from expected values.

These results illustrate how physical estimators are affected by bias in the training datasets. As shown in Table II, we always accumulate $1 0 ^ { 5 }$ samples for each grid size. Therefore, the number of training tokens or measurements varies for each lattice size; more precisely, the dataset is biased towards larger lattice sizes. This explains why models $M _ { 2 }$ and $M _ { 3 }$ perform worse than $M _ { 1 }$ for the lattice sizes $L = 5 , 6 ,$ since the fraction of measurements for smaller sizes is less represented in their training dataset. However, they perform better for larger grid sizes, where a larger relative number of training tokens are available.

![](images/6740fb87e31b0e493528373660220ec3c8d3b089821ab21390b9d223f9198158.jpg)  
Figure 3. Model predictions of multiple observables as the dimensionless temperature $T / \Omega$ is increased. The observables include, (a) energy, (b) site-averaged x-magnetization and (c) the staggered magnetization. Again, blue points correspond to observables estimated from projective measurements sampled from the trained model (i.e., out-of-distribution), red points indicate parameters contained within the training dataset $( { \mathrm { i . e . } }$ , in-distribution), and dotted black lines correspond to the exact observables.

![](images/fdbb450b5a6ed1bc5263e322688e3988542a97b8497ae196d3736df8583de249.jpg)

<details>
<summary>line chart</summary>

| L  | Exact  | M1     | M2     | M3     |
|----|--------|--------|--------|--------|
| 5  | -0.57  | -0.58  | -0.52  | -0.50  |
| 6  | -0.54  | -0.51  | -0.50  | -0.49  |
| 7  | -0.53  | -0.44  | -0.47  | -0.48  |
| 8  | -0.52  | -0.41  | -0.46  | -0.47  |
| 9  | -0.51  | -0.39  | -0.46  | -0.46  |
| 10 | -0.51  | -0.39  | -0.46  | -0.46  |
| 11 | -0.51  | -0.38  | -0.46  | -0.46  |
| 12 | -0.51  | -0.37  | -0.46  | -0.46  |
</details>

Figure 4. Extrapolation over lattice size L. The ground-state energy, as estimated by quantum Monte Carlo simulations and the models trained on three different datasets, demonstrates how training data affect the ability to extrapolate to system sizes not included in the training.

## VI. CONCLUSION

In this paper we have explored the training of attention-based transformer models for the problem of mapping a quantum Hamiltonian to the qubit measurement outcomes of the corresponding quantum state. We construct an encoder-decoder architecture suitable for Rydberg atom arrays, where the encoder input is a representation of the interacting Hamiltonian, and the decoder output represents measurements of the Rydberg occupation.

Since transformers have been developed as autoregressive models for natural language processing, they naturally represent probability distributions, such as Bornrule-distributed measurement outcomes. In the case where a quantum state can be assumed to be pure, real and positive, this probability distribution has a one-toone mapping to the wavefunction, giving the output of the decoder a powerful interpretation. In the groundstate of Rydberg atom arrays governed by Hamiltonian Eq. (1), this assumption is valid, and we use it to demonstrate that a trained transformer model can accurately reproduce physical estimators in this case.

We have further explored the behavior of the transformer model when the quantum state is no longer real and positive, i.e. in a thermally mixed state at higher temperature. We clearly see the breakdown in our ability to interpret the output of the decoder as the corresponding quantum state, as the physical estimators significantly deviate from their exact values for large T . However, we propose that our decoder architecture could be modified to represent a density matrix [56] or METTS [57, 58], which would be able to represent noisy, thermal and dynamical states, extending the capabilities of the model.

Finally, we attempt to demonstrate the scaling potential of the encoder-decoder transformer. Namely, whether the transformer model, when trained on a dataset composed of smaller many-body system, is able to make predictions for larger system sizes. Our results shows signatures of generalization, however, it also suggest that we have not attained the necessary scale in our transformer to exploit its full potential. Hopefully, by training models with more data on a diverse set of lattice sizes, systematic improvements in model performance will be observed. Indeed, such systematic scaling is the hallmark of large transformers used in industry, giving reason for optimism [32].

More generally, just like in modern LLMs, our transformer architecture should allow for vastly improved performance with increases in the number of trainable parameters θ, larger data sets, and more computational resources. In addition, since these models are being designed to represent physical qubit systems, a number of architectural improvements should be explored. For example, there may be more efficient ways to use tokens than to represent a dictionary of only two individual qubit measurements. In particular, transformers designed for natural language processing typically manage dictionaries comprising tens to hundreds of thousands of tokens [29]. An alternative approach involves using patches of qubits as tokens, which can reduce some computational demands [20]. However, this method introduces constraints on the system geometries, potentially limiting the applicability to arbitrary quantum array configurations. This balance between computational efficiency and system flexibility remains a critical area for future research.

Notably, all three models discussed in this study were trained using only a single NVIDIA A100 GPU over a duration of 85 hours. Looking forward, we can use this as a benchmark as the size and capability of such transformer models is increased towards the goal of predicting the behavior of larger quantum systems. Inspired by the scaling observed in large language models within industry today, we imagine that significantly larger transformers trained on vastly more data may be able to make highly useful predictions, e.g. about the behavior of a quantum computer in parameter regimes for which no data is currently available.

Finally, while our models in this study learned from synthetic data, our transformer architecture could instead be trained on qubit measurement data obtained from real experimental devices. Such would be the beginning of a new type of foundation model, trained on real quantum computer output to generate predictions on a wide variety of unseen input settings. Like today’s LLMs, the capabilities of such large quantum models could increase dramatically with increased number of parameters, data set size, and compute, potentially ushering in a new era of scaling in AI and quantum computer codesign.

The RydbergGPT code and model weights for the models discussed in this study are available at [59].

## ACKNOWLEDGMENTS

We acknowledge support from the Natural Sciences and Engineering Research Council of Canada (NSERC) and the Perimeter Institute for Theoretical Physics. This research was supported in part by grant NSF PHY-2309135 to the Kavli Institute for Theoretical Physics (KITP). Computational support was provided by the facilities of the Shared Hierarchical Academic Research Computing Network (SHAR-CNET:www.sharcnet.ca) and Compute/Calcul Canada. Research at Perimeter Institute is supported in part by the Government of Canada through the Department of Innovation, Science and Economic Development Canada and by the Province of Ontario through the Ministry of Economic Development, Job Creation and Trade. D.F. acknowledges the Knut and Alice Wallenberg (KAW) Foundation for funding through the Wallenberg Centre for Quantum Technology (WACQT). The computations were enabled by resources provided by Chalmers e-Commons at Chalmers University of Technology.

[1] Y. Nomura, A. S. Darmawan, Y. Yamaji, and M. Imada, Restricted boltzmann machine learning for solving strongly correlated quantum systems, Phys. Rev. B 96, 205152 (2017).  
[2] X. Gao and L.-M. Duan, Efficient representation of quantum many-body states with deep neural networks, Nature Communications 8, 662 (2017).  
[3] G. Carleo and M. Troyer, Solving the quantum manybody problem with artificial neural networks, Science 355, 602 (2017).  
[4] G. Torlai and R. G. Melko, Latent space purification via neural density operators, Phys. Rev. Lett. 120, 240503 (2018).  
[5] J. Carrasquilla and G. Torlai, How to use neural networks to investigate quantum many-body physics, PRX Quantum 2, 040201 (2021).  
[6] L. L. Viteritti, F. Ferrari, and F. Becca, Accuracy of restricted Boltzmann machines for the one-dimensional J1 − J2 Heisenberg model, SciPost Phys. 12, 166 (2022).  
[7] G. Torlai, B. Timar, E. P. L. van Nieuwenburg, H. Levine, A. Omran, A. Keesling, H. Bernien, M. Greiner, V. Vuleti´c, M. D. Lukin, R. G. Melko, and M. Endres, Integrating neural networks with a quantum simulator for state reconstruction, Phys. Rev. Lett. 123, 230504 (2019).  
[8] J. Carrasquilla, G. Torlai, R. G. Melko, and L. Aolita, Reconstructing quantum states with generative models,  
Nat. Mach. Intell. 1, 155 (2019).  
[9] S. Czischek, M. G¨arttner, and T. Gasenzer, Quenches near ising quantum criticality as a challenge for artificial neural networks, Phys. Rev. B 98, 024311 (2018).  
[10] M. S. Moss, S. Ebadi, T. T. Wang, G. Semeghini, A. Bohrdt, M. D. Lukin, and R. G. Melko, Enhancing variational monte carlo simulations using a programmable quantum simulator, Phys. Rev. A 109, 032410 (2024).  
[11] S. Czischek, M. S. Moss, M. Radzihovsky, E. Merali, and R. G. Melko, Data-Enhanced Variational Monte Carlo Simulations for Rydberg Atom Arrays, Physical Review B 105, 205108 (2022), arxiv:2203.04988.  
[12] J. Carrasquilla and R. G. Melko, Machine learning phases of matter, Nature Physics 13, 431 (2017).  
[13] S. Morawetz, I. J. S. De Vlugt, J. Carrasquilla, and R. G. Melko, U(1)-symmetric recurrent neural networks for quantum state reconstruction, Phys. Rev. A 104, 012401 (2021).  
[14] M. Hibat-Allah, R. G. Melko, and J. Carrasquilla, Investigating topological order using recurrent neural networks, Phys. Rev. B 108, 075152 (2023).  
[15] M. Hibat-Allah, E. M. Inack, R. Wiersema, R. G. Melko, and J. Carrasquilla, Variational neural annealing, Nature Machine Intelligence 3, 952–961 (2021).  
[16] M. Hibat-Allah, R. G. Melko, and J. Carrasquilla, Supplementing recurrent neural network wave functions with  
symmetry and annealing to improve accuracy (2024), arXiv:2207.14314 [cond-mat.dis-nn].  
[17] H. Wang, M. Weber, J. Izaac, and C. Y.-Y. Lin, Predicting Properties of Quantum Systems with Conditional Generative Models (2022), arxiv:2211.16943 [quant-ph].  
[18] J. Carrasquilla, D. Luo, F. P´erez, A. Milsted, B. K. Clark, M. Volkovs, and L. Aolita, Probabilistic simulation of quantum circuits using a deep-learning architecture, Physical Review A 104, 032610 (2021).  
[19] Y.-H. Zhang and M. Di Ventra, Transformer quantum state: A multipurpose model for quantum many-body problems, Physical Review B 107 (2023).  
[20] K. Sprague and S. Czischek, Variational Monte Carlo with large patched transformers, Communications Physics 7, 90 (2024).  
[21] P. Cha, P. Ginsparg, F. Wu, J. Carrasquilla, P. L. McMahon, and E.-A. Kim, Attention-based Quantum Tomography, Machine Learning: Science and Technology 3, 01LT01 (2022).  
[22] L. L. Viteritti, R. Rende, and F. Becca, Transformer variational wave functions for frustrated quantum spin systems, Phys. Rev. Lett. 130, 236401 (2023).  
[23] L. L. Viteritti, R. Rende, A. Parola, S. Goldt, and F. Becca, Transformer wave function for the shastrysutherland model: emergence of a spin-liquid phase (2024), arXiv:2311.16889 [cond-mat.str-el].  
[24] H. Lange, G. Bornet, G. Emperauger, C. Chen, T. Lahaye, S. Kienle, A. Browaeys, and A. Bohrdt, Transformer neural networks and quantum simulators: a hybrid approach for simulating strongly correlated systems, (2024).  
[25] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and I. Polosukhin, Attention is all you need, in Advances in Neural Information Processing Systems, Vol. 2017-Decem (2017) pp. 5999–6009, arxiv:1706.03762.  
[26] C. Zhang, C. Zhang, S. Zheng, Y. Qiao, C. Li, M. Zhang, S. K. Dam, C. M. Thwal, Y. L. Tun, L. L. Huy, D. kim, S.- H. Bae, L.-H. Lee, Y. Yang, H. T. Shen, I. S. Kweon, and C. S. Hong, A complete survey on generative ai (aigc): Is chatgpt from gpt-4 to gpt-5 all you need? (2023), arXiv:2303.11717 [cs.AI].  
[27] R. Gozalo-Brizuela and E. C. Garrido-Merchan, Chatgpt is not all you need. a state of the art review of large generative ai models (2023), arXiv:2301.04655 [cs.LG].  
[28] S. Wu, O. Irsoy, S. Lu, V. Dabravolski, M. Dredze, S. Gehrmann, P. Kambadur, D. Rosenberg, and G. Mann, BloombergGPT: A Large Language Model for Finance (2023), arxiv:2303.17564 [cs, q-fin].  
[29] T. Brown, B. Mann, N. Ryder, M. Subbiah, J. D. Kaplan, P. Dhariwal, A. Neelakantan, P. Shyam, G. Sastry, A. Askell, S. Agarwal, A. Herbert-Voss, G. Krueger, T. Henighan, R. Child, A. Ramesh, D. Ziegler, J. Wu, C. Winter, C. Hesse, M. Chen, E. Sigler, M. Litwin, S. Gray, B. Chess, J. Clark, C. Berner, S. McCandlish, A. Radford, I. Sutskever, and D. Amodei, Language models are few-shot learners, in Advances in Neural Information Processing Systems, Vol. 33, edited by H. Larochelle, M. Ranzato, R. Hadsell, M. Balcan, and H. Lin (Curran Associates, Inc., 2020) pp. 1877–1901.  
[30] H. Touvron, T. Lavril, G. Izacard, X. Martinet, M.-A. Lachaux, T. Lacroix, B. Rozi\`ere, N. Goyal, E. Hambro, F. Azhar, A. Rodriguez, A. Joulin, E. Grave, and G. Lample, LLaMA: Open and Efficient Foundation Lan-  
guage Models (2023), arxiv:2302.13971 [cs].  
[31] K. Nakaji, L. B. Kristensen, J. A. Campos-Gonzalez-Angulo, M. G. Vakili, H. Huang, M. Bagherimehrab, C. Gorgulla, F. Wong, A. McCaskey, J.-S. Kim, T. Nguyen, P. Rao, and A. Aspuru-Guzik, The generative quantum eigensolver (gqe) and its application for ground state search (2024), arXiv:2401.09253 [quant-ph].  
[32] J. Kaplan, S. McCandlish, T. Henighan, T. B. Brown, B. Chess, R. Child, S. Gray, A. Radford, J. Wu, and D. Amodei, Scaling laws for neural language models (2020), arXiv:2001.08361 [cs.LG].  
[33] X. Wu, X. Liang, Y. Tian, F. Yang, C. Chen, Y.-C. Liu, M. K. Tey, and L. You, A concise review of Rydberg atom based quantum computation and quantum simulation, Chinese Physics B 30, 020305 (2021).  
[34] M. D. Lukin, M. Fleischhauer, R. Cote, L. M. Duan, D. Jaksch, J. I. Cirac, and P. Zoller, Dipole Blockade and Quantum Information Processing in Mesoscopic Atomic Ensembles, Physical Review Letters 87, 037901 (2001).  
[35] A. Browaeys and T. Lahaye, Many-body physics with individually controlled Rydberg atoms, Nature Physics 16, 132 (2020).  
[36] D. Jaksch, J. I. Cirac, P. Zoller, S. L. Rolston, R. Cˆot´e, and M. D. Lukin, Fast Quantum Gates for Neutral Atoms, Physical Review Letters 85, 2208 (2000).  
[37] M. Endres, H. Bernien, A. Keesling, H. Levine, E. R. Anschuetz, A. Krajenbrink, C. Senko, V. Vuletic, M. Greiner, and M. D. Lukin, Atom-by-atom assembly of defect-free one-dimensional cold atom arrays, Science 354, 1024 (2016).  
[38] S. Ebadi, T. T. Wang, H. Levine, A. Keesling, G. Semeghini, A. Omran, D. Bluvstein, R. Samajdar, H. Pichler, W. W. Ho, S. Choi, S. Sachdev, M. Greiner, V. Vuleti´c, and M. D. Lukin, Quantum phases of matter on a 256-atom programmable quantum simulator, Nature 595, 227 (2021).  
[39] W. Xu, A. V. Venkatramani, S. H. Cant´u, T. Sumarac, ˇ V. Kl¨usener, M. D. Lukin, and V. Vuleti´c, Fast Preparation and Detection of a Rydberg Qubit Using Atomic Ensembles, Physical Review Letters 127, 050501 (2021).  
[40] R. Samajdar, W. W. Ho, H. Pichler, M. D. Lukin, and S. Sachdev, Quantum phases of rydberg atoms on a kagome lattice, Proceedings of the National Academy of Sciences 118 (2021).  
[41] C. Miles, R. Samajdar, S. Ebadi, T. T. Wang, H. Pichler, S. Sachdev, M. D. Lukin, M. Greiner, K. Q. Weinberger, and E.-A. Kim, Machine learning discovery of new phases in programmable quantum simulator snapshots, Phys. Rev. Res. 5, 013026 (2023).  
[42] M. Kalinowski, R. Samajdar, R. G. Melko, M. D. Lukin, S. Sachdev, and S. Choi, Bulk and boundary quantum phase transitions in a square rydberg atom array, Phys. Rev. B 105, 174417 (2022).  
[43] S. Bravyi, D. P. DiVincenzo, R. I. Oliveira, and B. M. Terhal, The complexity of stoquastic local hamiltonian problems (2007), arXiv:quant-ph/0606140 [quant-ph].  
[44] E. Merali, I. J. S. De Vlugt, and R. G. Melko, Stochastic Series Expansion Quantum Monte Carlo for Rydberg Arrays (2023), arxiv:2107.00766.  
[45] W. Xu, A. V. Venkatramani, S. H. Cant´u, T. Sumarac, ˇ V. Kl¨usener, M. D. Lukin, and V. Vuleti´c, Fast preparation and detection of a rydberg qubit using atomic ensembles, Phys. Rev. Lett. 127, 050501 (2021).  
[46] C. Yun, S. Bhojanapalli, A. S. Rawat, S. J. Reddi, and S. Kumar, Are Transformers universal approximators of sequence-to-sequence functions? (2020), arxiv:1912.10077 [cs, stat].  
[47] T. N. Kipf and M. Welling, Semi-supervised classification with graph convolutional networks, in 5th International Conference on Learning Representations, ICLR 2017 - Conference Track Proceedings (2017) arxiv:1609.02907.  
[48] Y. Wang, Y. Sun, Z. Liu, S. E. Sarma, M. M. Bronstein, and J. M. Solomon, Dynamic graph cnn for learning on point clouds, ACM Trans. Graph. 38 (2019).  
[49] X. Glorot and Y. Bengio, Understanding the difficulty of training deep feedforward neural networks, in Proceedings of the Thirteenth International Conference on Artificial Intelligence and Statistics, Proceedings of Machine Learning Research, Vol. 9, edited by Y. W. Teh and M. Titterington (PMLR, Chia Laguna Resort, Sardinia, Italy, 2010) pp. 249–256.  
[50] I. Loshchilov and F. Hutter, Decoupled weight decay regularization, in International Conference on Learning Representations (2019).  
[51] I. Loshchilov and F. Hutter, SGDR: Stochastic gradient descent with warm restarts, in International Conference on Learning Representations (2017).  
[52] R. Samajdar, W. W. Ho, H. Pichler, M. D. Lukin, and S. Sachdev, Complex density wave orders and quantum phase transitions in a model of square-lattice rydberg atom arrays, Phys. Rev. Lett. 124, 103601 (2020).  
[53] G. Torlai, G. Mazzola, J. Carrasquilla, M. Troyer, R. Melko, and G. Carleo, Neural-network quantum state tomography, Nature Physics 14, 447 (2018).  
[54] M. Hibat-Allah, M. Ganahl, L. E. Hayward, R. G. Melko, and J. Carrasquilla, Recurrent neural network wave functions, Physical Review Research 2, 023358 (2020).  
[55] R. G. Melko, G. Carleo, J. Carrasquilla, and J. I. Cirac, Restricted Boltzmann machines in quantum physics, Nature Physics 15, 887 (2019).  
[56] S. Kothe and P. Kirton, Liouville space neural network representation of density matrices (2023), arXiv:2305.13992 [quant-ph].  
[57] S. R. White, Minimally entangled typical quantum states at finite temperature, Phys. Rev. Lett. 102, 190601 (2009).  
[58] D. Hendry, H. Chen, and A. Feiguin, Neural network representation for minimally entangled typical thermal states, Phys. Rev. B 106, 165111 (2022).  
[59] D. Fitzek and Y. H. Teoh, Rydberggpt (2024), code repository available at: https://github.com/PIQuIL/ RydbergGPT/tree/main.

## Appendix A: Estimating expectation values of off-diagonal operators

In this work, we estimate the ground state expectation values of two off-diagonal operators, $\left. \hat { \sigma } ^ { x } \right.$ and $\langle E \rangle$ , using samples inferred from our trained GPT model. Here, we provide more detail for how to arrive at equations Eq. (6) and $\mathrm { E q . ~ } ( 7 )$ .

Considering a general, off-diagonal operator $\hat { \mathcal { O } } ,$ we can write down its expectation value with respect to the probability distribution encoded in the trained GPT model,

$$
\langle \hat {\mathcal {O}} \rangle = \frac {\langle \Psi_ {\theta} | \hat {\mathcal {O}} | \Psi_ {\theta} \rangle}{\langle \Psi_ {\theta} | \Psi_ {\theta} \rangle},
$$

where $\Psi _ { \theta } ( { \pmb \sigma } ) = \sqrt { p _ { \theta } ( { \pmb \sigma } ) }$ is the wave function interpretation of the joint probability distribution. Inserting the identity in the numerator and the denominator, and multiplying by 1, the above expectation value can be equivalently written as

$$
\langle \hat {\mathcal {O}} \rangle = \frac {\sum_ {\pmb {\sigma}} | \langle \Psi_ {\theta} | \pmb {\sigma} \rangle | ^ {2} \times \frac {\langle \pmb {\sigma} | \hat {\mathcal {O}} | \Psi_ {\theta} \rangle}{\langle \pmb {\sigma} | \Psi_ {\theta} \rangle}}{\sum_ {\pmb {\sigma^ {\prime}}} | \langle \Psi_ {\theta} | \pmb {\sigma^ {\prime}} \rangle | ^ {2}}.
$$

$\frac { | \langle \Psi _ { \theta } | { \pmb \sigma } \rangle | ^ { 2 } } { \sum _ { { \pmb \sigma } \prime } | \langle \Psi _ { \theta } | { \pmb \sigma } \prime \rangle | ^ { 2 } }$ ability $P ( \pmb { \sigma } )$ which can be approximated using importance sampling. Here we also define the local estimator of our operator $\hat { \mathcal { O } } _ { : }$ ,

$$
\hat {\mathcal {O}} _ {\mathrm{loc}} (\pmb {\sigma}) = \frac {\langle \pmb {\sigma} | \hat {\mathcal {O}} | \Psi_ {\theta} \rangle}{\langle \pmb {\sigma} | \Psi_ {\theta} \rangle},
$$

such that the expectation value of $\hat { \mathcal { O } }$ can be estimated as

$$
\langle \hat {\mathcal {O}} \rangle \approx \frac {1}{N _ {s}} \sum_ {\boldsymbol {\sigma} \sim p _ {\theta} (\boldsymbol {\sigma})} \hat {\mathcal {O}} _ {\mathrm{loc}} (\boldsymbol {\sigma}).
$$

If we take $\hat { \mathcal { O } } = \hat { H }$ , then we have exactly recovered equation Eq. (7).

In order to arrive at equation Eq. (6), we will consider what happens when the off-diagonal operator $\hat { \mathcal { O } }$ acts on the bra $\langle \pmb { \sigma } |$ in the definition of $\bar { \mathcal { O } } _ { \mathrm { l o c } } ( \sigma )$ .

If our off-diagonal operator $\hat { \mathcal { O } }$ is purely off-diagonal, it will map a given configuration configuration $\pmb { \sigma }$ to a linear combination of some set of other configurations $\scriptstyle \left\{ { \pmb { \sigma } } ^ { \prime } \right\}$ , that is $\begin{array} { r } { \mathcal { \hat { O } } | \pmb { \sigma } \rangle = \sum _ { \{ \pmb { \sigma } \prime \} } \mathrm { C } _ { \mathcal { O } } ( \pmb { \sigma } \prime ) | \pmb { \sigma } \prime \rangle } \end{array}$ , and we can rewrite our expression for $\hat { \mathcal { O } } _ { \mathrm { l o c } } ( \pmb { \sigma } ) ~ \mathrm { a s } .$ ,

$$
\hat {\mathcal {O}} _ {\mathrm{loc}} (\boldsymbol {\sigma}) = \sum_ {\boldsymbol {\sigma} ^ {\prime} \in \mathrm{SSF} (\boldsymbol {\sigma})} \mathrm{C} _ {\mathcal {O}} (\boldsymbol {\sigma} ^ {\prime}) \frac {\Psi_ {\theta} (\boldsymbol {\sigma} ^ {\prime})}{\Psi_ {\theta} (\boldsymbol {\sigma})},
$$

where we have used the fact that $\Psi _ { \theta } ( \pmb { \sigma } ) = \langle \pmb { \sigma } | \Psi _ { \theta } \rangle$ .

We can note that if $\hat { \mathcal { O } } = \hat { \sigma } ^ { x }$ , then $\operatorname { S S F } ( \pmb { \sigma } )$ is the set of configurations connected to σ by a single spin flip (SSF) and $\mathrm { C } _ { \mathcal { O } } ( \pmb { \sigma } / ) = 1$ . Then it is clear that the inner sum in equation Eq. (6) takes the form of the equation above.