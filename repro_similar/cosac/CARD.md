# Reproduction card: COSAC (arXiv 2604.17693v3, NeurIPS 2026)

Card written 2026-12-02. Sources: arXiv HTML v3 (https://arxiv.org/html/2604.17693v3), with its embedded SVG/PNG figure assets, and the v3 PDF text (https://arxiv.org/pdf/2604.17693v3). I read the PDF text in memory in the browser and checked it against the HTML. Tables 1, 2, 4, 6, 7 and the M.5 table are identical in both. Nothing was run.

Legend used throughout:
- **[P]** = stated in the paper (verbatim or numerically exact).
- **[D]** = digitized by me from the vector coordinates of the paper's SVG figure, not printed in the paper. Accuracy: linear axes about ±0.001 absolute; log axes about ±1% relative. Validation: for every K, the per-K averages of the digitized Fig 7 grid reproduce Table 1 to 3 decimals (19/20 cells exact, 1 cell off by 0.001).
- **[L]** = a number printed inside a figure image (legend or bar label), so exact as printed.
- **[PROPOSED]** = not in the paper. This is my most literal choice and must be reported as a deviation.
- **[?]** = unreadable or unspecified.

---

## 0. Code and supplement search (done 2026-12-02)

| Where | Result |
|---|---|
| arXiv abs page v3 | No code link. Comment: "To appear at NeurIPS 2026; 10 main text pages". v1 2026-04-20 (467 KB), v2 2026-05-09 (139 KB), v3 2026-11-11 (1,321 KB). CC BY 4.0. cs.LG / cs.AI / cs.MA. |
| Paper checklist item 5 [P] | "The code is not currently included in the supplementary material. The paper provides algorithm pseudocode and the bandit, XOR, ARC, MBPP, and simulated robotic-assembly protocols…" |
| NeurIPS virtual page (neurips.cc/virtual/2026/poster/150611) | Poster, Fri 11 Dec 2026, Hall C1 #A706. No code, project page, slides or OpenReview link. |
| OpenReview (API search) | Forum `gs2iunr5fs`, venue "NeurIPS 2026 poster". The submission note has **no `supplementary_material` and no `code` field**. The forum page (reviews/rebuttal) sits behind a browser-verification challenge. I did not bypass it, so reviews were not read. |
| GitHub search API | `COSAC credit assignment` → 0 repos. `sequential aristocrat utility` → 0 repos. `COSAC` → 53 unrelated repos. |
| First author's GitHub (`shripaddeshmukh`) | Repos: personal site, UMass SLURM template, Counterpol, xrl_with_trajectories, wandb_result_collection, sarfa-saliency fork. Nothing COSAC-related. |
| Author site shripaddeshmukh.github.io | Lists COSAC (NeurIPS 2026 acceptance, arXiv). Links only to arXiv. |
| HF papers page | 404. |
| roboticscenter.ai listing | Links only to arXiv abs/PDF. |
| Baseline code found (useful) | MA-GRPO/MAGRPO (Liu et al., arXiv 2508.04652) links https://github.com/OpenMLRL/CoMLRL. C3 (arXiv 2603.06859): no code link on its abs page. |

**Conclusion: no official COSAC code, project page or supplement exists publicly. Everything must be implemented from the paper.** One hint from the figure filenames: `jax_capo_vs_fast_caseB_fict_free_auc.svg` and `jax_capo_vs_direct_auc_vs_rho.svg` suggest the bandit code was written in JAX, with an internal method name "CAPO".

---

## 1. Paper identity and method specification

**Title**: COSAC: Counterfactual Credit Assignment in Sequential Cooperative Teams
**Authors**: Shripad Deshmukh (Adobe Research; UMass), Jayakumar Subramanian, Raghavendra Addanki, Nikos Vlassis (Adobe Research; corresponding author). The work was done during a Summer 2025 Adobe internship.
**Venue**: NeurIPS 2026 (poster). arXiv 2604.17693v3 (2026-11-11).

### 1.1 Setting [P]
- There are K agents, fixed execution order 1..K, one shared team reward, and a contextual-bandit abstraction (no inter-step state dynamics).
- Context $x\sim\mathcal{D}$. Agent k has action set $\mathcal{A}_k$ with $|\mathcal{A}_k|=A$. It observes $a_{<k}=(a_1,\dots,a_{k-1})$ and samples $a_k\sim\pi_k(\cdot\mid a_{<k},x)$.
- Joint policy $\pi(a\mid x)=\prod_{k}\pi_{k}(a_{k}\mid a_{<k},x)$. Downstream policy $\pi_{>k}(\cdot\mid a_{\leq k})=\prod_{j>k}\pi_{j}(\cdot\mid a_{<j})$.
- Reward $R(a,x)\in[-R_{\max},R_{\max}]$ with mean $f(a,x)=\mathbb{E}[R\mid a,x]$. Objective: $\mathbb{E}_{a\sim\pi}[R]$.
- **Update order = execution order** (natural order). μ is the joint policy that collected the batch. $\pi^{(k-1)}$ is the joint policy when agent k is updated, with $\pi^{(0)}=\mu$. Under natural order, $\pi^{(k-1)}_{\geq k}=\mu_{\geq k}$.

### 1.2 Target credit: Sequential Aristocrat Utility (SeqAU) [P]
- Suffix-averaged utility: $\bar{U}_{k}(a_{k};a_{<k}):=\mathbb{E}_{a_{>k}\sim\pi_{>k}(\cdot\mid a_{\leq k})}[U_{k}(a_{<k},a_{k},a_{>k})]$.
- Eq. (1): $J_{k}(U_{k};\rho):=\mathbb{E}_{a_{<k}}\mathbb{E}_{a_{k}\sim\rho(\cdot\mid a_{<k})}\big[\bar{U}_{k}(a_{k};a_{<k})^{2}\big]$. Throughout the paper, $\rho(\cdot\mid a_{<k})=\pi_k(\cdot\mid a_{<k})$.
- Eq. (2), Theorem 2: $b_{k}^{*}(a_{<k})=\mathbb{E}_{a_{k}^{\prime}\sim\rho(\cdot\mid a_{<k}),\;a_{>k}^{\prime}\sim\pi_{>k}(\cdot\mid a_{<k},a_{k}^{\prime})}\bigl[R(a_{<k},a_{k}^{\prime},a_{>k}^{\prime})\bigr]$ and $g_{k}^{\mathrm{SeqAU}}=R-b_{k}^{*}(a_{<k})$.
- Eq. (3): $A_{k}^{\mathrm{SeqAU}}(a_{\leq k})=\mathbb{E}_{\pi}[R\mid a_{\leq k}]-\mathbb{E}_{\pi}[R\mid a_{<k}]$. **This is the reference credit used in every MSE experiment.** It is computed by exact marginalization in the bandit and XOR settings, and by Monte Carlo with 32 trajectories in the robotics settings.

### 1.3 COSAC estimator [P]
1. **Additive reward model.** Feature $\psi(a)\in\{0,1\}^{d}$, $d=KA$, built as a concatenation of per-agent one-hots. Batch matrix $\Psi\in\mathbb{R}^{N\times d}$ and reward vector $r\in\mathbb{R}^N$. Ridge solve:
   $$\hat{\varphi}=(\lambda I+\Psi^{\top}\Psi)^{-1}\Psi^{\top}r,\qquad \hat f(a)=\textstyle\sum_k\hat\varphi_k(a_k).$$
   This uses no intercept, which is consistent with the K−1 null directions noted in §5. At λ=0 it is the slate pseudoinverse.
2. **Upstream cancellation**, Eq. (4):
   $$\hat{A}_{k}^{\mathrm{LS}}(a_{\leq k})=\underbrace{\hat{\varphi}_{k}(a_{k})-\mathbb{E}_{a_{k}^{\prime}\sim\pi_{k}(\cdot\mid a_{<k})}[\hat{\varphi}_{k}(a_{k}^{\prime})]}_{D_{k}}+\underbrace{\sum_{j>k}\bigl(\mathbb{E}_{\pi_{>k}\mid a_{\leq k}}[\hat{\varphi}_{j}]-\mathbb{E}_{\pi_{>k}\mid a_{<k}}[\hat{\varphi}_{j}]\bigr)}_{I_{k}}$$
3. **Fictitious continuations** (policy forward passes only, with no reward calls and no importance weights). For each rollout n and $\ell=1..L$:
   $\tilde{a}_{>k}^{(n,\ell)}\sim\pi_{>k}^{(k-1)}(\cdot\mid a_{\leq k}^{(n)})$, and $(\tilde{a}_{k}^{(n,\ell)},\tilde{a}_{>k}^{\prime(n,\ell)})\sim\pi_{k}^{(k-1)}(\cdot\mid a_{<k}^{(n)})\cdot\pi_{>k}^{(k-1)}(\cdot\mid a_{<k}^{(n)},\tilde{a}_{k}^{(n,\ell)})$.
   Eq. (5):
   $$\hat{A}_{k}^{(n)}=\frac{1}{L}\sum_{\ell=1}^{L}\bigl[\hat{f}(a_{\leq k}^{(n)},\tilde{a}_{>k}^{(n,\ell)})-\hat{f}(a_{<k}^{(n)},\tilde{a}_{k}^{(n,\ell)},\tilde{a}_{>k}^{\prime(n,\ell)})\bigr]$$
4. **Sample reuse (Algorithm 1)**. The Q-set $\mathcal{Q}_k^{(n)}$ holds L fresh suffix draws conditioned on $a_{\le k}^{(n)}$. The V-set is $\mathcal{V}_1=\{a^{(m)}\}_{m=1}^N$, i.e. the N base rollouts for agent 1, and $\mathcal{V}_{k+1}\leftarrow\mathcal{Q}_k$, i.e. agent k's Q-set reused. This gives NKL continuations in total instead of 2NKL.
   - *Implementation reading*: the second term of Eq. (5) for agent k is $\frac{1}{|\mathcal V_k^{(n)}|}\sum_{v\in\mathcal V_k^{(n)}}\hat f(a_{<k}^{(n)},v)$. For k=1 this is the mean of $\hat f$ over all N base rollouts.
   - For k=K, the Q-set is trivial and the first term is $\hat f(a^{(n)})$.
5. **COSAC-Direct** (ablation): set $\hat I_k=0$ and use only $D_k$. In the bandit, $D_k$ is closed-form from the ridge $\hat\varphi$ and the known $\pi_k$.
6. **Interaction features** (XOR, MBPP): $\hat{f}(a)=\sum_{k}\hat{\varphi}_{k}(a_{k})+\sum_{k<\ell}\hat{\varphi}_{k\ell}(a_{k},a_{\ell})+\cdots$. Fit with the same ridge, and compute the credit via general Eq. (3) applied to $\hat f$, not Eq. (4).

### 1.4 Algorithm 1: one outer iteration [P]
Require: μ, λ, N, L, inner PPO step count M, learning rate η.
1. Sample N joint trajectories $\{(a^{(n)},R^{(n)})\}$ from μ, with one reward call each.
2. Build Ψ with $\Psi_{n,(k,a_k^{(n)})}=1$, then solve the ridge.
3. $\pi^{(0)}\leftarrow\mu$; $\mathcal V_1\leftarrow$ base rollouts.
4. For k = 1..K: for each n, draw $\mathcal Q_k^{(n)}$ (L suffixes from $\pi^{(k-1)}_{>k}=\mu_{>k}$) and compute $\hat A_k^{(n)}$ by Eq. (5). Then run **M PPO-clipped steps** on $\pi_k$ with advantages $\{\hat A_k^{(n)}\}$. Set $\pi^{(k)}\leftarrow(\pi^{(1)}_1..\pi^{(k)}_k,\mu_{k+1}..\mu_K)$ and $\mathcal V_{k+1}\leftarrow\mathcal Q_k$.
5. Return $\pi^{(K)}$.

Because all continuations come from μ under natural order, **every Q-set can be generated at the start of the iteration, before any update.** This is the key engineering simplification for the LLM runs.

Per-iteration cost [P]: one $O(d^3)$ ridge solve; NKL fictitious continuations; K·M policy updates. Real rollouts and reward calls are N, the same as MA-GRPO and HA-GRPO. C3 pays NKL extra reward calls (§4.5). Appendix M gives C3's environment calls per iteration as **N·(1+K·M_c3)**.

### 1.5 Training objective and clipping
- [P] "M PPO-clipped [Schulman et al., 2017] steps". ARC settings: PPO clip ε=0.2, **"verl-style dual clip 3.0 for negative advantages"**, KL-to-reference penalty β=1.0e-3, AdamW (wd 0.01, β=(0.9,0.99)), and advantage standardization **disabled** in the final ARC results. Robotics: "standardize advantages before each policy update".
- [PROPOSED] Literal verl form, with $r=\pi_\theta/\pi_{\text{old}}$ per token:
  - $\ell_1=-A r$, $\ell_2=-A\,\mathrm{clip}(r,1-\epsilon,1+\epsilon)$, $\ell_{\text{clip}}=\max(\ell_1,\ell_2)$.
  - If $A<0$: $\ell=\min(\ell_{\text{clip}},-3.0A)$.
  - Loss = token-mean of $\ell$ + $\beta\cdot$KL(π‖π_ref), using the k3 "low_var_kl" estimator, with π_ref = the base model with the LoRA adapter disabled.
  - Note that with M=1 inner step and π_old = current policy, r ≡ 1 at the single step, so clipping is inactive. The update is effectively vanilla PG + KL.
- Bandit [P]: "policy-gradient step size η=0.3". [PROPOSED] Tabular softmax logits, one vanilla PG step per agent per outer iteration: $\theta_k \mathrel{+}= \eta\cdot\frac1N\sum_n \hat A^{(n)}_k\nabla\log\pi_k(a^{(n)}_k\mid a^{(n)}_{k-1})$.

### 1.6 Theory, usable as numerical validation checks [P]
- Notation for the theory: $\varepsilon(a)=\hat f(a)-f(a)$; $\hat G=\Psi^\top\Psi/N$; $\hat\kappa^+$ is its smallest nonzero eigenvalue. $\hat G$ always has the K−1 null directions $\mathbf 1_{(k)}-\mathbf 1_{(j)}$.
- **Theorem 3** (bias): $|\Delta_{k}(a_{\leq k})|\leq\mathbb{E}_{\pi_{\geq k}\mid a_{<k}}\bigl[\delta_{k}^{\varepsilon}(a_{-k})\bigr]+\|\varepsilon\|_{\infty}\cdot\max_{a_{k},a_{k}^{\prime}}\bigl\|\pi_{>k}(\cdot\mid a_{<k},a_{k})-\pi_{>k}(\cdot\mid a_{<k},a_{k}^{\prime})\bigr\|_{1}$, with $\delta_{k}^{\varepsilon}(a_{-k})=\max_{a_{k},a_{k}^{\prime}}|\varepsilon(a_{<k},a_{k},a_{>k})-\varepsilon(a_{<k},a_{k}^{\prime},a_{>k})|$.
- **Theorem 4**, Eq. (6): $\mathrm{Var}(\hat{A}_{k}^{\mathrm{LS}}\mid\Psi)\leq\frac{2(1+m)R_{\max}^{2}}{\lambda+N\hat{\kappa}^{+}}+\frac{4m^{2}B^{2}}{L}$, with $m=K-k$ and fallback $B=\sqrt{N}R_{\max}/(2\sqrt{\lambda})$.
- Comparison rates: MA-GRPO variance $O(K\sigma_{\varphi}^{2}/N)$; HA-GRPO variance $O((\prod_{j<k}\mathbb{E}_{\mu}[Y_{j}^{2}])R_{\max}^{2}/N)$.

### 1.7 Baselines as described in the paper, with literal completions
| Method | Paper description [P] | Literal advantage [PROPOSED where not stated] |
|---|---|---|
| MA-GRPO (Liu et al., 2026) | "treats the trajectory-level reward as each agent's advantage, with no per-agent credit specialization" | $A^{(n)}=R^{(n)}-\frac1N\sum_m R^{(m)}$, shared by all agents, no std normalization. The M.5 worked example is consistent with this: reward 0.5 → advantage −0.016, so the batch mean is 0.516. |
| HA-GRPO (HAPPO-inspired, critic-free) | "reweights each rollout by the cumulative prefix ratio $\prod_{j<k}\pi_{j}^{(j)}/\mu_{j}$"; IS clip 5 (bandit) | $A_k^{(n)}=\min\!\big(\prod_{j<k}\pi^{(j)}_j(a^{(n)}_j\mid\cdot)/\mu_j(a^{(n)}_j\mid\cdot),\,5\big)\cdot(R^{(n)}-\bar R)$. For LLMs the ratio is sequence-level, i.e. a product of token ratios. The ARC/MBPP clip is unspecified; propose 5. |
| C3 (Chen et al., 2026) | "replays the downstream pipeline in the actual environment at one reward evaluation per replay"; replay count $M_{c3}$; calls $N(1+K M_{c3})$ | For each (n,k) and m=1..$M_{c3}$: resample $\tilde a_k\sim\pi_k(\cdot\mid a^{(n)}_{<k})$ and $\tilde a_{>k}\sim\pi_{>k}$, then make one real reward call $\tilde R^{(m)}$. Advantage $A_k^{(n)}=R^{(n)}-\frac1{M_{c3}}\sum_m\tilde R^{(m)}$. |

---

## 2. Every table and figure

### Figure 1 (§1): Overview of COSAC
Schematic with three steps: fit the additive reward model (one ridge solve over N rollouts); draw fictitious continuations; per-agent advantage $\hat A_k=D_k+I_k$, then update $\pi_k$ and move to agent k+1. **No numbers, nothing to reproduce.**

### Figure 2 (§6.1): Per-agent advantage MSE, log scale
Caption [P]: "averaged over 30 seeds (lower is better), as team size increases at λ_int=0, ρ=1 (left) and interaction strength increases at K=4, ρ=1 (right). … at K=16 its MSE is ≈2×, 30×, and 46× smaller than C3, MA-GRPO, and HA-GRPO, respectively; at λ_int=1 it is 0.92 versus 1.76 for C3."

What it measures: the mean over agents and rollouts of $(\hat A_k^{(n)}-A_k^{\rm SeqAU}(a^{(n)}_{\le k}))^2$, computed on a single pass.

Setting [P] (Table 4 "Estimation MSE"): COSAC estimator = closed-form ridge with λ=1e-3 and no fictitious samples; N=16; 30 seeds; A=4; σ=0.5; η=0.3; HA-GRPO IS clip 5; C3 $M_{c3}$=2; "single pass".

Left panel, λ_int=0, ρ=1 [D]:
| Method | K=2 | K=4 | K=8 | K=16 |
|---|---|---|---|---|
| COSAC | 0.149 | 0.200 | 0.325 | 0.350 |
| C3 | 0.223 | 0.373 | 0.602 | 0.742 |
| MA-GRPO | 1.01 | 2.45 | 5.48 | 10.1 |
| HA-GRPO | 1.22 | 2.89 | 7.19 | 16.2 |

Check: 0.742/0.350 = 2.1×, 10.1/0.350 = 29×, 16.2/0.350 = 46×. All consistent with the caption.

Right panel, K=4, ρ=1 [D]:
| Method | λ=0 | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|
| COSAC | 0.0301 | 0.185 | 0.329 | 0.574 | 0.919 (caption [P]: 0.92) |
| C3 | 1.19 | 1.04 | 1.16 | 1.40 | 1.76 (caption [P]: 1.76) |
| MA-GRPO | 2.49 | 2.53 | 2.91 | 3.56 | 4.48 |
| HA-GRPO | 3.03 | 3.13 | 3.75 | 4.88 | 6.61 |

### Table 1 (§6.1): Mean normalized regret per (K, method)
Caption [P]: "averaged over λ_int ∈ {0,0.25,0.5,0.75,1.0} and ρ ∈ {0,1,2}, 300 seeds/cell. Lower is better; bold marks the best method. MA-GRPO leads at K=2; COSAC has the lowest mean from K=4 onward, with a clearer advantage as the team grows."

Setting [P] (Table 4 "Optimization"): COSAC = fictitious-sample (Eq. 5) with L=64; ridge λ=1e-1; N=32; 300 seeds; K∈{2,4,6,8,10}; HA-GRPO IS clip 5; C3 $M_{c3}$=2; "real-env-matched" budget anchored to $T_{c3}=25$.

| Method | K=2 | K=4 | K=6 | K=8 | K=10 |
|---|---|---|---|---|---|
| MA-GRPO | **0.116±0.002** | 0.116±0.001 | 0.119±0.001 | 0.119±0.001 | 0.125±0.001 |
| HA-GRPO | 0.119±0.002 | 0.142±0.002 | 0.179±0.002 | 0.218±0.002 | 0.253±0.001 |
| C3 | 0.244±0.002 | 0.255±0.001 | 0.263±0.001 | 0.267±0.001 | 0.273±0.001 |
| COSAC | 0.125±0.002 | **0.115±0.001** | **0.107±0.001** | **0.103±0.001** | **0.102±0.001** |

Text claim [P]: "at K=10, it achieves 18% lower normalized regret" than MA-GRPO, i.e. (0.125−0.102)/0.125 = 18.4%.

### Figure 3 (§6.2): XOR game schematic
Two agents with $a_1,a_2\in\{0,1,2,3\}$. Agent 2 observes $a_1$. The parity reward g is +1 for equal parity and −1 otherwise (4×4 table of ±1). No numbers to reproduce.

### Table 2 (§6.3.1): ARC
Caption [P]: "AUC of the learning curve (left) and final team reward (right) on ARC, by reward-shaping coefficient α and method. Best per row bold; mean ± stderr, 10 questions. COSAC has the highest AUC at every α, while MA-GRPO has the higher mean final reward at α=1."

| α | AUC MA-GRPO | AUC HA-GRPO | AUC C3 | AUC COSAC | Final MA-GRPO | Final HA-GRPO | Final C3 | Final COSAC |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.663±0.022 | 0.658±0.050 | 0.564±0.023 | **0.721±0.029** | 0.838±0.043 | 0.844±0.095 | 0.650±0.112 | **0.910±0.039** |
| 0.5 | 0.689±0.019 | 0.646±0.057 | 0.629±0.029 | **0.747±0.012** | 0.897±0.047 | 0.852±0.086 | 0.806±0.072 | **0.925±0.028** |
| 1.0 | 0.738±0.006 | 0.678±0.056 | 0.615±0.026 | **0.757±0.023** | **0.922±0.027** | 0.813±0.079 | 0.625±0.081 | 0.903±0.038 |

- Models: 4 × Qwen/Qwen3-0.6B, each with its own LoRA adapter.
- Data: the 10 ARC questions listed in M.2. One "seed" = one question.
- Training: T=25 iterations, N=8 (C3: N=2, $M_{c3}$=1), L=4.
- Decoding: temperature 1.0, top_p 1.0, max_new_tokens 128, thinking disabled.
- Abstract claim "17% lower training regret than the best critic-free baseline" = α=0: (0.337−0.279)/0.337 = 17.2%, using MA-GRPO 1−0.663 vs COSAC 1−0.721.

### Figure 4 (§6.3.2): Coding pipeline schematic
Input: task + unit tests. Four LLM agents:
1. Planner: "Outline the algorithm / Note edge cases".
2. Implementer: "Write the Python code / Follow the plan".
3. Reviewer: "Inspect the candidate / Report defects".
4. Finalizer: "Revise the program / Return final code".

Output: unit-test pass rate = team reward R. No numbers.

### Figure 5 (§6.3.2): MBPP training regret 1−AUC
Caption [P]: "(10 tasks, three paired seeds; mean ± standard error; lower is better). COSAC's 61% reduction shows faster learning from unit-test feedback."

Bars [L]: COSAC **0.052**, MA-GRPO **0.133**. Error bars are consistent with the AUC SEs in the text [P]: COSAC AUC 0.948±0.011, MA-GRPO 0.867±0.014.

Other text claims [P]:
- Paired t-test on 30 task–seed cells, p=0.051.
- Same final reward in 22 of 30 paired runs.
- Task 606 drives 81% of the mean-AUC gain.
- Without 606, regret is reduced by 24%. Over the 10 tasks the record is four wins, two ties, four losses.

Setting: Qwen3-1.7B × 4 stages with LoRA; 30 iterations; 12 rollouts/iteration; L=4; LR: MA-GRPO 5e-6, COSAC 2e-5.

### Table 3 (App. A): Notation reference
No numeric content.

### Algorithm 1 (App. E)
Transcribed in §1.4.

### Figure 6 (App. G): Per-agent advantage MSE at K=16 (log-scale bars)
Same run as Fig 2 left at K=16. Agent index 0..15 [D]:

| Method | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| COSAC | 0.257 | 0.365 | 0.354 | 0.390 | 0.333 | 0.317 | 0.563 | 0.462 | 0.339 | 0.363 | 0.316 | 0.268 | 0.330 | 0.341 | 0.334 | 0.269 | 0.350 |
| C3 | 1.96 | 1.34 | 0.866 | 0.768 | 1.14 | 1.07 | 0.635 | 0.761 | 0.616 | 0.575 | 0.497 | 0.416 | 0.407 | 0.398 | 0.312 | 0.123 | 0.743 |
| MA-GRPO | 9.74 | 10.4 | 9.87 | 10.1 | 10.4 | 10.1 | 9.84 | 10.1 | 9.80 | 10.4 | 10.4 | 10.3 | 10.0 | 9.64 | 10.1 | 10.2 | 10.1 |
| HA-GRPO | 9.74 | 12.4 | 12.1 | 13.4 | 14.9 | 14.7 | 14.5 | 14.9 | 16.3 | 17.6 | 18.9 | 19.5 | 19.0 | 18.8 | 20.0 | 21.5 | 16.1 |

The means match the Fig 2 K=16 points. HA-GRPO equals MA-GRPO at agent 0, as expected since the IS ratio is 1 when no upstream agent has been updated.

### Figure 7 (App. I): Per-cell normalized regret vs λ_int (y-axis label "AUC")
Rows K∈{2,4,6,8,10}, columns ρ∈{0,1,2}, 300 seeds per curve, SE bars. Values [D], columns λ_int = 0 / 0.25 / 0.5 / 0.75 / 1.0:

| K | ρ | COSAC | MA-GRPO | HA-GRPO | C3 |
|---|---|---|---|---|---|
| 10 | 0 | .060 .060 .083 .103 .122 | .080 .084 .108 .128 .146 | .183 .202 .227 .265 .290 | .246 .247 .264 .268 .264 |
| 10 | 1 | .070 .077 .092 .110 .122 | .092 .098 .117 .134 .156 | .204 .215 .242 .278 .297 | .260 .261 .269 .272 .277 |
| 10 | 2 | .099 .104 .124 .145 .155 | .113 .121 .144 .166 .182 | .238 .238 .278 .306 .333 | .280 .282 .295 .306 .298 |
| 8 | 0 | .065 .064 .091 .100 .114 | .080 .081 .105 .118 .134 | .158 .166 .187 .217 .250 | .245 .243 .261 .259 .254 |
| 8 | 1 | .076 .077 .092 .109 .130 | .091 .096 .112 .125 .146 | .180 .185 .211 .239 .266 | .259 .256 .264 .263 .265 |
| 8 | 2 | .103 .106 .118 .142 .152 | .111 .122 .133 .162 .175 | .206 .207 .240 .276 .289 | .283 .284 .285 .297 .289 |
| 6 | 0 | .073 .071 .100 .104 .120 | .084 .086 .104 .115 .127 | .131 .138 .165 .169 .194 | .245 .240 .254 .254 .255 |
| 6 | 1 | .082 .080 .102 .113 .114 | .095 .094 .120 .125 .130 | .147 .156 .176 .192 .208 | .258 .252 .264 .256 .250 |
| 6 | 2 | .104 .117 .119 .156 .150 | .115 .128 .142 .160 .160 | .169 .177 .198 .229 .239 | .278 .283 .285 .293 .273 |
| 4 | 0 | .085 .084 .108 .112 .126 | .091 .091 .106 .107 .119 | .108 .109 .132 .131 .148 | .246 .239 .255 .241 .243 |
| 4 | 1 | .094 .095 .108 .122 .127 | .104 .101 .111 .121 .115 | .120 .119 .136 .152 .150 | .257 .252 .254 .249 .230 |
| 4 | 2 | .116 .122 .129 .146 .156 | .119 .129 .129 .141 .147 | .143 .149 .164 .184 .183 | .272 .280 .265 .277 .263 |
| 2 | 0 | .112 .102 .127 .116 .114 | .114 .101 .118 .099 .091 | .115 .100 .120 .104 .095 | .253 .231 .257 .220 .208 |
| 2 | 1 | .115 .112 .122 .127 .123 | .119 .116 .110 .118 .097 | .119 .119 .115 .120 .104 | .262 .254 .240 .236 .207 |
| 2 | 2 | .132 .134 .146 .152 .141 | .133 .135 .127 .136 .121 | .135 .138 .130 .140 .127 | .277 .267 .263 .263 .229 |

SE bars were not digitized; they are visually about ≤0.003 for most points and somewhat larger at K=2.

### Figure 8 (App. J): Direct-effect ablation, regret vs ρ (y-axis label "AUC regret")
Rows K∈{2,4,8}, columns λ_int∈{0,0.25,0.5,0.75,1.0}. Legend [L]: "COSAC" and "COSAC-Direct (T=25)". 300 seeds per point. Setting (Table 4 "Direct-effect ablation"): fictitious-sample, L=64, λ=1e-1, N=32, ρ∈{0,5,10,20}, budget anchored to COSAC-Direct $T_{anchor}=25$.

Values [D], columns ρ = 0 / 5 / 10 / 20:

| K | λ_int | COSAC | COSAC-Direct |
|---|---|---|---|
| 2 | 0 | .277 .417 .441 .427 | .248 .433 .517 .506 |
| 2 | 0.25 | .313 .411 .463 .451 | .275 .418 .538 .528 |
| 2 | 0.5 | .283 .401 .452 .485 | .255 .413 .523 .555 |
| 2 | 0.75 | .287 .396 .456 .452 | .269 .412 .517 .517 |
| 2 | 1.0 | .299 .407 .465 .460 | .279 .411 .523 .520 |
| 4 | 0 | .282 .505 .588 .590 | .238 .529 .698 .700 |
| 4 | 0.25 | .309 .512 .595 .595 | .263 .532 .706 .712 |
| 4 | 0.5 | .293 .503 .600 .615 | .254 .513 .705 .718 |
| 4 | 0.75 | .302 .503 .608 .642 | .266 .505 .696 .731 |
| 4 | 1.0 | .296 .484 .603 .612 | .262 .507 .683 .700 |
| 8 | 0 | .284 .569 .699 .706 | .236 .602 .823 .827 |
| 8 | 0.25 | .310 .570 .705 .694 | .260 .592 .826 .821 |
| 8 | 0.5 | .309 .569 .714 .720 | .263 .589 .823 .827 |
| 8 | 0.75 | .317 .564 .726 .724 | .275 .575 .826 .823 |
| 8 | 1.0 | .319 .558 .715 .726 | .279 .569 .808 .817 |

Qualitative claim [P]: at ρ=0 COSAC-Direct matches or slightly beats COSAC. COSAC pulls ahead by ρ=10, with a wider gap at ρ=20.

**Fig 8 regret values (0.24–0.83) are on a different scale from Fig 7/Table 1 (0.06–0.33).** The most plausible reason is the much shorter budget (T=25 for both methods vs 25(1+2K) iterations in Table 1) plus near-deterministic initial policies at large ρ. See open question Q2.

### Table 4 (App. K): Hyperparameters per experiment [P]
| | Estimation MSE | Optimization | Direct-effect ablation |
|---|---|---|---|
| COSAC estimator | ridge | fict.-sample | fict.-sample |
| Ridge λ | $10^{-3}$ | $10^{-1}$ | $10^{-1}$ |
| Fict. samples L | — | 64 | 64 |
| Rollouts N per iter | 16 | 32 | 32 |
| Seeds | 30 | 300 | 300 |
| Team sizes K | {2,4,8,16} | {2,4,6,8,10} | {2,4,8} |
| λ_int values | 0 (vs K) / 0–1 (sweep at K=4) | 0–1 | 0–1 |
| ρ values | {1} | {0,1,2} | {0,5,10,20} |
| HA-GRPO IS clip | 5 | 5 | — |
| C3 replay count $M_{c3}$ | 2 | 2 | — |
| Iteration budget | single pass | real-env-matched | real-env-matched |

Shared by all bandit experiments [P]: A=4, η=0.3, observation noise σ=0.5, exact-marginalization ground truth. The budget rule is $T_m\times$(per-iteration real-env cost) = constant, anchored to $T_{c3}=25$ (main comparison) or to COSAC-Direct with $T_{anchor}=25$ (ablation). The paper also says "C3's $O(K^2)$ per-iteration replay cost therefore reduces its effective T". See open question Q3.

### Table 5 (App. L): XOR credit identification [P]
Caption: "COSAC with agent-wise features versus the same features plus pairwise interactions, fitted on the same 64 noisy rollouts in each of 200 games (mean ± standard error). Held-out R² measures reward fit; SeqAU advantage MSE measures credit error. … bold marks the better mean within each λ_xor."

| λ_xor | Features | Held-out R² ↑ | Agent 1 MSE ↓ | Agent 2 MSE ↓ |
|---|---|---|---|---|
| 0.00 | Agent-wise | **0.707±0.008** | **0.061±0.006** | **0.026±0.002** |
| 0.00 | + pairwise | 0.682±0.009 | 0.067±0.007 | 0.099±0.004 |
| 0.25 | Agent-wise | 0.542±0.010 | 0.055±0.005 | 0.128±0.003 |
| 0.25 | + pairwise | **0.560±0.010** | **0.047±0.005** | **0.116±0.004** |
| 0.50 | Agent-wise | 0.286±0.017 | 0.082±0.007 | 0.452±0.010 |
| 0.50 | + pairwise | **0.479±0.013** | **0.051±0.004** | **0.206±0.006** |
| 0.75 | Agent-wise | 0.165±0.018 | 0.141±0.014 | 0.998±0.022 |
| 0.75 | + pairwise | **0.557±0.009** | **0.063±0.005** | **0.366±0.012** |
| 1.00 | Agent-wise | 0.184±0.018 | 0.240±0.029 | 1.742±0.032 |
| 1.00 | + pairwise | **0.643±0.008** | **0.106±0.011** | **0.643±0.020** |

The row λ_xor=1.00 + pairwise has R² = 0.643 and agent-2 MSE = 0.643, the same digits in two different metrics. This is transcribed exactly and may be a coincidence or a typo (Q8).

### Table 6 (App. L): XOR policy optimization [P]
Caption: "Normalized-regret AUC under matched reward-call budgets across 100 seeds (mean ± standard error)… bold marks the better COSAC feature set at each λ_xor."

| Method | λ_xor=0 | λ_xor=1 |
|---|---|---|
| COSAC (agent-wise) | **0.160±0.010** | 0.144±0.007 |
| COSAC (+ pairwise) | 0.183±0.013 | **0.084±0.001** |
| MA-GRPO | 0.215±0.013 | 0.104±0.002 |
| HA-GRPO | 0.215±0.012 | 0.103±0.002 |
| C3 | 0.460±0.012 | 0.274±0.003 |

Budget [P]: COSAC, MA-GRPO and HA-GRPO run 60 iterations × 16 rollouts; C3 runs 12 iterations. Check: 60·16 = 960 = 12·16·(1+2·2), which confirms C3 cost = N(1+K·M_c3) with M_c3=2.

### Figure 9 (App. M): ARC learning curves
Panels α=0 (left), 0.5 (center), 1 (right). Mean ± stderr over 10 questions. y = average reward, x = training iteration 1..25. Values at iterations 1..25 [D]:

```
alpha=0.0
MA-GRPO : .587 .568 .503 .464 .439 .442 .484 .522 .573 .570 .606 .603 .648 .654 .710 .714 .748 .766 .797 .798 .821 .824 .828 .828 .829   (mean .653, last .829)
HA-GRPO : .587 .568 .514 .489 .468 .467 .493 .507 .559 .586 .634 .640 .625 .604 .645 .695 .735 .755 .768 .803 .815 .799 .807 .806 .831   (mean .648, last .831)
C3      : .400 .392 .412 .400 .500 .450 .483 .458 .587 .600 .542 .483 .554 .621 .679 .637 .621 .612 .600 .650 .596 .596 .612 .658 .692   (mean .553, last .692)
COSAC   : .542 .510 .512 .484 .500 .515 .556 .584 .603 .644 .705 .718 .752 .740 .771 .755 .792 .814 .851 .861 .872 .877 .889 .900 .909   (mean .706, last .909)
alpha=0.5
MA-GRPO : .598 .581 .533 .504 .485 .492 .527 .579 .633 .626 .645 .646 .682 .690 .719 .729 .742 .744 .773 .786 .820 .821 .843 .855 .879   (mean .677, last .879)
HA-GRPO : .625 .587 .515 .464 .434 .445 .459 .516 .580 .608 .607 .595 .605 .624 .678 .692 .718 .699 .716 .726 .763 .791 .819 .827 .844   (mean .637, last .844)
C3      : .465 .461 .484 .495 .593 .581 .597 .514 .556 .560 .590 .593 .657 .664 .706 .611 .609 .623 .644 .701 .674 .752 .729 .759 .771   (mean .616, last .771)
COSAC   : .598 .568 .551 .524 .530 .553 .586 .609 .624 .658 .722 .765 .770 .742 .727 .764 .819 .867 .872 .884 .906 .906 .921 .921 .942   (mean .733, last .942)
alpha=1.0
MA-GRPO : .609 .601 .566 .547 .539 .551 .576 .605 .657 .669 .706 .704 .749 .756 .809 .805 .815 .806 .840 .852 .869 .864 .881 .884 .902   (mean .726, last .902)
HA-GRPO : .576 .558 .532 .514 .506 .503 .536 .574 .631 .627 .648 .652 .683 .692 .720 .726 .731 .733 .748 .781 .788 .802 .802 .816 .818   (mean .668, last .818)
C3      : .437 .446 .467 .487 .575 .604 .629 .567 .583 .571 .600 .571 .575 .600 .650 .646 .600 .617 .683 .737 .675 .683 .675 .746 .700   (mean .605, last .700)
COSAC   : .594 .589 .576 .562 .559 .582 .610 .648 .664 .709 .727 .784 .804 .815 .786 .775 .811 .836 .860 .866 .885 .889 .882 .891 .897   (mean .744, last .897)
```

- **Inconsistency:** every curve mean is 0.010–0.015 below the Table 2 AUC, and several last points differ from Table 2 "final". The plotted curves are probably smoothed (a trailing average lowers the mean of a rising curve), or the AUC/final are computed differently. See Q5.
- At α=0, MA-GRPO and HA-GRPO coincide at iterations 1–2. This implies paired seeds across methods.

### Small table in App. M.5: per-agent advantages on one ARC rollout [P]
This is the worked example on question 4 (AKDE&ED_2008_4_21, gold A).
- Selections: agent 0 A, agent 1 D, agent 2 D, agent 3 A.
- Team reward 0.5 under both reward components, with the A/D tie broken toward A.

| | Agent 0 | Agent 1 | Agent 2 | Agent 3 |
|---|---|---|---|---|
| MA-GRPO common advantage | −0.016 | −0.016 | −0.016 | −0.016 |
| COSAC per-agent advantage | +0.040 | −0.109 | −0.109 | +0.138 |

This is an illustration from one N=8 batch. The other 7 rollouts are not given, so the exact values cannot be regenerated; only the sign pattern can be checked.

### Table 7 (App. N): MBPP tasks and training-reward AUC [P]
Mean over 3 seeds per task.

| MBPP ID | Programming task | COSAC AUC ↑ | MA-GRPO AUC ↑ |
|---|---|---|---|
| 589 | Find perfect squares between two numbers | .798 | .667 |
| 242 | Count characters in a string | .994 | .994 |
| 170 | Sum list entries between two indices | .885 | .889 |
| 56 | Test whether a number is one less than twice its reverse | .940 | .971 |
| 419 | Round list entries and multiply their sum by list length | .978 | .993 |
| 435 | Find the last digit of a number | .979 | .972 |
| 796 | Sum dictionary values | 1.000 | 1.000 |
| 249 | Find the intersection of two arrays | .970 | .883 |
| 606 | Convert degrees to radians | .964 | .305 |
| 797 | Sum odd numbers in an interval | .971 | .994 |
| Mean across 10 tasks | | .948 | .867 |

Derived checks (my arithmetic on the [P] cells):
- Mean gain is 0.081. Task 606 contributes 0.659/0.81 = 81%.
- Without 606: COSAC 0.9462 vs MA-GRPO 0.9294, regret 0.0538 vs 0.0706, a 24% reduction.
- Win/tie/loss over 10 tasks = 4/2/4.

### Figure 10 (App. O.1): Peg-board schematic
Five stations; arm k seats its peg in one of 4 holes of column k and sees upstream pegs; inspection reward = pegs seated in target holes. No numbers.

### Figure 11 (App. O.1): Peg-board advantage MSE
10 seeds; dot = deterministic, open square = jitter. Values [D], also printed as bar labels [L] in the HTML PNG (panels A/B of `results/robotics/peg_det_vs_stoch.png`):

| Method | Deterministic | Placement jitter |
|---|---|---|
| COSAC | 0.0000 | 0.0013 |
| C3 | 0.0116 | 0.0132 |
| MA-GRPO | 0.0355 | 0.0383 |
| HA-GRPO | 0.0365 | 0.0392 |

The PNG title is "Peg-board (K=5, A=4): …". The deterministic panel is subtitled "(heterogeneous)" and the stochastic one "(place_noise=0.8)".

### Figure 12 (App. O.1): Peg-board training curves
Mean team reward over 60 iterations, 10 seeds, shaded bands. Caption [P]: COSAC AUC 0.944 (det) and 0.909 (jitter) vs MA-GRPO 0.892 and 0.879. Legend [L], reg = 1−AUC:

| Method | Det reg | Jitter reg |
|---|---|---|
| COSAC | 0.056 | 0.091 |
| COSAC-Direct | 0.052 | 0.089 |
| MA-GRPO | 0.108 | 0.121 |
| HA-GRPO | 0.103 | 0.121 |
| C3 | 0.096 | (not plotted) |

Curves start near 0.23 at iteration 1 and approach about 1.0 (det) or about 0.93–0.97 (jitter) [D, visual only].

### Figure 13 (App. O.2): Balanced-loading schematic
Five stations; a block is placed on one of 4 seats on a pivoting beam; the reward is how level the beam settles. The schematic notes "station 4 brings it level, station 5 stacks on seat +2". No numbers.

### Figure 14 (App. O.2): Balanced-loading advantage MSE
8 seeds. Values [D] and [L]:

| Method | Deterministic | Placement jitter |
|---|---|---|
| COSAC | 0.064 | 0.053 |
| C3 | 0.079 | 0.064 |
| MA-GRPO | 0.148 | 0.152 |
| HA-GRPO | 0.147 | 0.157 |

### Figure 15 (App. O.2): Balanced-loading training curves
60 iterations, 10 seeds. Caption [P]: COSAC AUC 0.963 (det) and 0.950 (jitter) vs MA-GRPO 0.950 and 0.927. Text: under jitter, COSAC final reward 0.977 vs MA-GRPO 0.980 and HA-GRPO 0.989. Legend [L], reg:

| Method | Det reg | Jitter reg |
|---|---|---|
| COSAC | 0.037 | 0.050 |
| COSAC-Direct | 0.035 | 0.056 |
| MA-GRPO | 0.050 | 0.073 |
| HA-GRPO | 0.045 | 0.065 |

The text says COSAC and COSAC-Direct beat "the three comparison methods" (deterministic), but no C3 curve is in the PNG (Q10).

---

## 3. Settings

### 3.1 Tasks and data
| Task | Data source | Generation |
|---|---|---|
| Sequential bandit | Synthetic | $f(a)=\sum_{k}\varphi_{k}(a_{k})+\lambda_{\mathrm{int}}\sum_{k<\ell}g_{k\ell}(a_{k},a_{\ell})$. Agent-wise and pairwise terms are drawn per seed "at matched variance". A=4, noise σ=0.5. Initial policy: Eq. (9), $\pi_{k}(a\mid c)\propto\pi^{\mathrm{base}}_{k}(a\mid c)\exp(\rho\,\mathbf{1}[a=c])$ with $\pi^{\mathrm{base}}_k(\cdot\mid c)\sim\mathrm{Dirichlet}(\mathbf 1)$, where c is the immediately upstream action. The first agent is Dirichlet(1), independent of ρ. |
| XOR | Synthetic | $R(a_{1},a_{2})=(1-\lambda_{\mathrm{xor}})(\varphi_{1}(a_{1})+\varphi_{2}(a_{2}))+\lambda_{\mathrm{xor}}g(a_{1},a_{2})+\xi$. g=+1 if $a_1+a_2$ is even, else −1. $\xi\sim\mathcal N(0,0.5^2)$. The additive and XOR parts are variance matched. Pairwise features: 16 indicators $\mathbf 1[(a_1,a_2)=(u,v)]$. |
| ARC | 10 fixed questions, **fully transcribed in App. M.2** (question, choices, gold), so no dataset is strictly needed. IDs: Mercury_7041633 (C), Mercury_7085243 (A), Mercury_7024483 (D), AKDE&ED_2008_4_21 (A), Mercury_7212345 (D), MCAS_1998_4_3 (C), MCAS_1999_8_34 (A), MDSA_2008_5_30 (A), TAKS_2009_8_9 (A), Mercury_7084298 (D) | Reward $r(v,g;\alpha)=\alpha r_{\rm ind}+(1-\alpha)r_{\rm cons}$ with $r_{\mathrm{ind}}=\frac1K\sum_k\mathbf 1[v_k=g]$, $r_{\mathrm{cons}}=\mathbf 1[\mathrm{mode}(v)=g]\cdot\mathrm{agree}(v)$, $\mathrm{agree}(v)=\frac1K\sum_k\mathbf 1[v_k=\mathrm{mode}(v)]$, and $v_k\in\{A,B,C,D,\mathrm{none}\}$. Mode ties are "broken arbitrarily" (toward A in the example). |
| MBPP | MBPP task IDs 589, 242, 170, 56, 419, 435, 796, 249, 606, 797 (in the `full` config: 589 = validation; 606, 796, 797 = train; the rest = test) | Reward = pass fraction of the final program on the task's unit tests. No intermediate reward. Training and evaluation use the same task (training-reward AUC). |
| Robotics | PyBullet, K=5, A=4 high-level placement primitives | Peg-board: "heterogeneous weighted fraction of correctly placed pegs" (additive). Balanced loading: levelness after settling, depending on total torque, with multiple solutions. Jitter = Gaussian, std 0.8 × object width. **Scene geometry, weights and reward formula are not given.** |

### 3.2 Models (exact HF ids)
- `Qwen/Qwen3-0.6B`: ARC, 4 agents, separate LoRA each. Cached locally.
- `Qwen/Qwen3-1.7B`: MBPP, 4 stages, separate LoRA each. Cached locally.
- "frozen MiniLM encoder (Wang et al., 2020)". The checklist calls it Apache 2.0, so the most literal id is `sentence-transformers/all-MiniLM-L6-v2` [PROPOSED; the paper gives no id].

### 3.3 Hyperparameters

ARC [P] (App. M.3):
- LoRA r=64, α=32, dropout 0, targets q,k,v,o,gate,up,down.
- T=25. N=8 (C3: N=2, $M_{c3}$=1, giving 10 env calls/iter). L=4. PPO inner steps 1 per iteration per agent. LoRA LR 1.0e-6.
- Clip ε=0.2, dual clip 3.0. KL β=1.0e-3. AdamW wd 0.01, betas (0.9, 0.99).
- max_new_tokens=128, temperature 1.0, top_p 1.0, do_sample=True, `apply_chat_template(enable_thinking=False)`.
- K=4; pass_reasoning_downstream=True; α∈{0, 0.5, 1}.
- Advantage standardization off. COSAC clusters = {A,B,C,D,none}; λ_ridge=1.0.
- 10 seeds (one prompt per seed).
- System and user prompts are verbatim in App. M.4. Agents are indexed 0..3 in the prompt, and the prior block for agent 0 is "No teammates have voted yet."

MBPP [P] (App. N):
- Qwen3-1.7B × 4 with separate LoRA. 30 iterations, 12 rollouts/iteration, 3 seeds, L=4.
- LR: MA-GRPO 5e-6 ("default"), COSAC 2e-5 (=K× to offset roughly 1/K advantage magnitude). Neither was tuned on these tasks.
- Per task and agent, MiniLM bins persist across iterations, starting with 4 and adding adaptively up to 8. Centroids are updated.
- Features: agent-wise + all pairwise bin indicators, fitted by a decayed running ridge with γ=0.97.
- State stored is about 1.4 MB per task at maximum bins.
- SE is computed across the 3 seed-level means (after averaging over the 10 tasks).

Robotics [P]:
- MSE against MC reference advantages using 32 sampled trajectories; 10 seeds (peg) or 8 seeds (beam).
- Training: 60 iterations, 10 seeds.
- COSAC LR and sampling settings tuned per task and variant, then frozen for all methods. Advantages standardized.

Bandit and XOR: see Table 4 and App. L above.

### 3.4 Compute reported [P]
- ARC only: 4× NVIDIA TITAN X Maxwell (sm_52, 12 GB), one agent per GPU. bf16 compute cast to fp32 (no native bf16 on sm_52). 48 GB CPU RAM.
- Slurm wall-time budgets: COSAC 3 h and C3 3 h; MA-GRPO 1.5 h and HA-GRPO 1.5 h. It is not stated whether these budgets are per run or per sweep.
- No compute is reported for bandit, XOR, MBPP or robotics.

---

## 4. Implementation plan (from scratch)

### 4.1 Modules
```
cosac_repro/
  core/credit.py      # ridge fit (agent-wise / +pairwise / running-decayed), Eq.4 closed form, Eq.5 MC with Q/V reuse, COSAC-Direct
  core/baselines.py   # MA-GRPO, HA-GRPO (cum. IS, clip), C3 (replays, budget N(1+K*M))
  core/metrics.py     # AUC, regret variants, MSE vs oracle, paired t-test, SE conventions
  bandit/env.py       # reward tables (phi, g), Markov tabular policies, Eq.(9) init, exact SeqAU oracle via chain marginals
  bandit/run.py       # MSE single pass (Fig2/6), optimization (Tab1/Fig7), ablation (Fig8); JAX vmap over seeds
  xor/run.py          # Tab5 identification, Tab6 optimization
  llm/agents.py       # 1 base model + K LoRA adapters (PEFT), sampling (HF generate for ARC; vLLM+LoRA for MBPP)
  llm/ppo.py          # token-level PPO w/ dual clip, KL k3 to adapter-disabled ref, AdamW
  llm/arc.py          # prompts M.4 verbatim, answer parser, reward M.1, categories {A,B,C,D,none}
  llm/mbpp.py         # role prompts, code extraction, sandboxed unit tests, MiniLM bins, pairwise running ridge
  robotics/scenes.py  # PyBullet peg-board + balanced beam (re-created), det / jitter
  robotics/run.py
  report/align.py     # fills section-7 templates from result JSONs
```

### 4.2 Data flow per iteration (LLM case)
1. Sample N base trajectories under μ, agent by agent. Each downstream agent sees upstream text. Parse each output into an action category (ARC) or an embedding bin (MBPP).
2. Call the reward N times (C3 additionally makes N·K·M_c3 replay calls).
3. Fit the ridge on Ψ.
4. **Before any update**, generate all Q-sets from μ: for every k and n, L suffix continuations from agent k+1..K conditioned on the realized $a^{(n)}_{\le k}$ text. Parse them into categories or bins, which need no reward calls. V-sets are the reused sets.
5. Compute $\hat A_k^{(n)}$ (Eq. 5) for all k and n.
6. For k=1..K: one PPO step on agent k's LoRA using its N base outputs and their advantages. For HA-GRPO, compute the IS ratio of upstream agents updated earlier in this iteration.
7. Log the mean team reward of the base batch, which gives the training curve.

### 4.3 Validation checks (run before the full grids)
1. Bandit oracle: compare exact $A^{\rm SeqAU}$ via chain marginals against brute-force enumeration for K≤6.
2. Eq. 5 → Eq. 4 as L→∞, and Theorem 3: for additive f with λ_int=0 and large N, COSAC MSE → 0.
3. Theorem 4: the empirical $\mathrm{Var}(\hat A\mid\Psi)$ stays below the bound (6).
4. Fig 6 property: the HA-GRPO advantage equals the MA-GRPO advantage at agent 1.
5. Our Fig 7 grid averaged over (λ, ρ) must equal our Table 1, the same identity that holds for the paper.
6. C3 budget: XOR 12×80 = 60×16. ARC C3 calls = 10 per iteration.
7. ARC reward on the M.5 example → 0.5 under both components, with tie-break toward A (first occurrence).
8. ARC parser: "Answer: A." is parsed as A, and a missing answer is "none".
9. Paired seeds: the iteration-1 batch is identical across MA-GRPO and HA-GRPO for the same question.
10. MBPP: recompute 0.948, 0.867, 61%, 24%, 81% and 4/2/4 from the per-task AUCs.

### 4.4 Unspecified details and the most literal choice (all [PROPOSED])
| # | Detail | Literal choice |
|---|---|---|
| U1 | Bandit φ_k, g_kℓ distribution and "matched variance" | i.i.d. N(0,1) entries, centered. Rescale $\sum_{k<\ell} g$ so its variance under the uniform joint equals that of $\sum_k\varphi_k$. Then f = Σφ + λ_int·Σg. |
| U2 | Bandit policy conditioning | Tabular $\pi_k(a\mid a_{k-1})$ (4×4 logits), exactly the Eq. (9) structure. A full-prefix table is infeasible at K=16 (4^15 rows). This keeps exact SeqAU tractable via chain marginals and pairwise marginals. |
| U3 | **"Normalized regret"** (Table 1, Figs 7/8, Table 6) | Compute $\frac{f^*-J(\pi_t)}{f^*-f_{\min}}$ averaged over iterations, plus two alternatives: normalize by $f^*-J(\pi_0)$, or by $f^*-J(\text{uniform})$. Use $J$ exact, $f^*$ by enumeration (4^10 ≈ 1.05M at K=10). Pick the definition that reproduces the MA-GRPO and HA-GRPO K=2 cells, and report all three. |
| U4 | Bandit PPO steps M and update form | One vanilla PG step with η=0.3 per agent per iteration, in natural order. |
| U5 | C3 per-iteration cost (paper says both N(1+K·M_c3) and "O(K²)") | N(1+K·M_c3), which is consistent with XOR and ARC. Other methods run T = 25(1+2K) iterations: 125/225/325/425/525 for K = 2/4/6/8/10. |
| U6 | C3 credit formula; "prefix-filtering" mentioned in App. G | $R^{(n)}-$mean of M_c3 replay rewards. Also implement a prefix-filtering variant (batch rollouts sharing $a_{<k}$) for the MSE study, and report which matches Fig 6. |
| U7 | MA-GRPO advantage normalization (bandit, XOR) | R − batch mean, no std, as for ARC. |
| U8 | HA-GRPO clip in LLM runs; ratio level | Sequence-level product, upper clip 5. |
| U9 | XOR: ridge λ, φ distribution, policy draw, size of held-out batch | λ=1e-3 (identification) and 0.1 (optimization), mirroring Table 4. φ_k ~ N(0,1) with φ1+φ2 rescaled to variance 1 under uniform. π_1 ~ Dir(1), π_2(·\|a_1) ~ Dir(1). Held-out batch = 64 fresh rollouts; R² against noisy rewards. MSE averaged uniformly over 4 (agent 1) and 16 (agent 2) prefix-action cells. |
| U10 | ARC: per-batch ridge or running ridge | Per-batch ridge (N=8, d=20, λ=1). No running statistics, since those are described only for MBPP. |
| U11 | ARC: KL estimator, loss aggregation | k3 (low_var_kl) in the loss; token-mean. |
| U12 | ARC: "AUC" and "final" | AUC = mean over t=1..25 of the batch-mean team reward per question, then mean ± SE over 10 questions. Final = batch-mean reward at t=25. Also compute trapezoid and smoothed variants (Q5). |
| U13 | ARC: RNG seeds; which question goes with which seed | Seed s = index of the question in the M.2 list (0..9). Use the same seed for all methods (paired). |
| U14 | ARC: answer parsing | Last match of `Answer:\s*([ABCD])`. Otherwise "none". |
| U15 | MBPP role prompts, chat format, thinking mode | Minimal prompts written from Figure 4's role text. enable_thinking=False. Each stage sees the task text, the test signature (first assert) and all upstream outputs. The finalizer must output one ```python block. |
| U16 | MBPP decoding | temperature 1.0, top_p 1.0 (as ARC), max_new_tokens 512. |
| U17 | MBPP PPO/LoRA/KL settings other than LR | Reuse ARC M.3 values: r64/α32, clip 0.2, dual 3.0, β=1e-3, AdamW, 1 PPO step. |
| U18 | MBPP binning ("adds bins adaptively up to eight") and ridge λ | Online k-means on the 384-d normalized MiniLM embedding. Open a new bin when the cosine distance to the nearest centroid exceeds 0.3 and the count is below 8. Centroid update with step 1/count. Running sufficient statistics $G\leftarrow\gamma G+\Psi^\top\Psi$, $b\leftarrow\gamma b+\Psi^\top r$ with γ=0.97; solve with λ=1.0 (ARC value). |
| U19 | MBPP COSAC credit with pairwise features | General Eq. (3) on $\hat f$, using Q and V continuations (Eq. 5) with L=4. |
| U20 | MBPP test harness | Subprocess with a 10 s timeout per program; reward = passed asserts / total asserts in `test_list` (plus `test_setup_code` and `challenge_test_list`? Literal: `test_list` only). |
| U21 | Robotics scenes, weights, beam geometry, reward formula, N per iteration, tuned LR | Re-create in PyBullet DIRECT. Peg weights w_k drawn heterogeneous, e.g. Dir(1)×5. Beam with 4 seats at {−2,−1,+1,+2}; reward = 1 − \|tilt\|/tilt_max after a 2 s settle. N=16. Tune COSAC LR on {0.1, 0.3, 1.0} per task and variant, then freeze for all methods. **Label all robotics results "re-created scene".** |
| U22 | ARC dataset split for the 10 IDs | Not needed (text is in the paper). Optionally verify against `allenai/ai2_arc` ARC-Easy and ARC-Challenge. |

---

## 5. One-week single-A800 plan

Run the paper's exact settings. Every experiment fits at full scale except robotics, where the specification is missing (no compute problem). **No cut is needed for compute.** Estimates are mine: A800 80 GB, bf16, vLLM + PEFT.

| Paper item | Runs | GPU-h (est.) | Exact setting fits? | Notes |
|---|---|---|---|---|
| Fig 2 + Fig 6 (MSE) | 30 seeds × (4 K + 5 λ) × 4 methods, single pass | <0.1 | yes | CPU fine |
| Table 1 + Fig 7 | 5 K × 5 λ × 3 ρ × 300 seeds × 4 methods = 90,000 runs; T = 25 (C3) or 25(1+2K) | 1–2 | yes | JAX vmap over seeds. COSAC dominates, with about 2.4e11 categorical draws at K=10 |
| Fig 8 (App J) | 3 K × 5 λ × 4 ρ × 300 × 2 methods = 36,000 runs, T=25 | 0.2 | yes | |
| Table 5 | 5 λ_xor × 200 games × 2 feature sets | 0 (CPU seconds) | yes | |
| Table 6 | 2 λ_xor × 100 seeds × 5 methods | 0 (CPU minutes) | yes | |
| Table 2 + Fig 9 + M.5 | 3 α × 10 questions × 4 methods = 120 runs × 25 iterations | 14–20 | yes | Per iteration: COSAC 32 base + 192 Q-set generations of ≤128 tokens (7 chained rounds), about 25–30 s; MA/HA about 15 s; C3 about 12 s. About 6–13 min per run. Run 3–4 processes concurrently on one base model → 5–7 h wall |
| Fig 5 + Table 7 | 10 tasks × 3 seeds × 2 methods = 60 runs × 30 iterations | 25–45 | yes | COSAC per iteration: 48 base + 288 Q-set generations of ≤512 tokens, LoRA hot-swap in vLLM, 4×PPO on 12 sequences, about 60–80 s/iteration → 30–40 min/run. MA-GRPO about 20 min/run. 2–3 concurrent → 12–20 h wall |
| Figs 11/12/14/15 | 2 tasks × 2 variants × (MSE: 10 or 8 seeds; train: 10 seeds × 5 methods × 60 iterations) | 0 (CPU 5–20 core-h) | spec missing → **"re-created scene" label** | Cache the deterministic reward table (4^5 = 1024 joint actions) |
| Smoke tests, debugging, reruns | | 10 | | |
| **Total** | | **≈50–77 GPU-h (central ~60)** | | Uses ~30–45% of the 168 h GPU week. CPU jobs run in parallel |

Minimal labelled cut, only if MBPP throughput falls below estimate (e.g. vLLM LoRA swap is impossible and HF generate is ~3× slower): **"MBPP-2seed"** (2 of 3 seeds, 40 runs), reported as a cut. Everything else stays at full scale.

Calendar, cheapest first:
- **Day 1**: bandit and XOR core plus oracle, validations 1–6. Run Fig 2/6, Tables 5/6, Fig 8, Table 1/Fig 7 (about 2 GPU-h). Settle U3 (normalized regret) against the paper's cells.
- **Day 2**: ARC pipeline, validations 7–9, smoke test (1 question × 4 methods × 3 iterations). Launch the 120-run grid overnight.
- **Day 3**: ARC alignment (Table 2, Fig 9, M.5 signs). Build the MBPP pipeline (prompts, sandbox, MiniLM bins, running pairwise ridge) and smoke test.
- **Days 4–5**: MBPP grid of 60 runs. In parallel on CPU: PyBullet scenes and the robotics MSE and training runs.
- **Day 6**: reruns or fixes; robotics alignment.
- **Day 7**: buffer; fill the section 7 templates; write-up.

---

## 6. Download list
| Asset | HF id / source | Size | Licence | Gated | Status |
|---|---|---|---|---|---|
| Qwen3-0.6B | `Qwen/Qwen3-0.6B` | 1,503,300,328 B (model.safetensors) | Apache-2.0 | no | **cached** |
| Qwen3-1.7B | `Qwen/Qwen3-1.7B` | 4,063,515,592 B (2 shards) | Apache-2.0 | no | **cached** |
| MiniLM encoder | `sentence-transformers/all-MiniLM-L6-v2` [PROPOSED id] | 90,868,376 B (model.safetensors only; repo total about 931 MiB including ONNX/OpenVINO, so fetch only safetensors + config + tokenizer) | Apache-2.0 | no | needed (MBPP) |
| MBPP | `google-research-datasets/mbpp`, config `full` | download 236,069 B | CC BY 4.0 | no | needed (10 tasks + tests) |
| ARC | `allenai/ai2_arc` (ARC-Easy 762,935 B; ARC-Challenge 449,460 B) | about 1.2 MB | CC BY-SA 4.0 | no | optional: the 10 questions are transcribed in App. M.2 |
| PyBullet | pip `pybullet` | about 100 MB wheel (approximate) | zlib | no | needed (robotics, CPU) |
| JAX (CUDA 12) | pip `jax[cuda12]` | about 1 GB with CUDA libs (approximate) | Apache-2.0 | no | optional; numpy/PyTorch also work |
| sentence-transformers | pip | small | Apache-2.0 | no | needed (MBPP) |
| MA-GRPO reference code | github.com/OpenMLRL/CoMLRL | — | see repo | no | optional, to cross-check the baseline |

No gated assets and no closed APIs are needed.

---

## 7. Alignment templates (fill "ours"; diff = ours − reported)

### 7.1 Table 1 (normalized regret, mean±SE over 300 seeds × 15 cells)
| cell | reported | ours | diff | note |
|---|---|---|---|---|
| MA-GRPO K=2 | 0.116±0.002 | | | best at K=2 |
| MA-GRPO K=4 | 0.116±0.001 | | | |
| MA-GRPO K=6 | 0.119±0.001 | | | |
| MA-GRPO K=8 | 0.119±0.001 | | | |
| MA-GRPO K=10 | 0.125±0.001 | | | |
| HA-GRPO K=2 | 0.119±0.002 | | | |
| HA-GRPO K=4 | 0.142±0.002 | | | |
| HA-GRPO K=6 | 0.179±0.002 | | | |
| HA-GRPO K=8 | 0.218±0.002 | | | |
| HA-GRPO K=10 | 0.253±0.001 | | | |
| C3 K=2 | 0.244±0.002 | | | |
| C3 K=4 | 0.255±0.001 | | | |
| C3 K=6 | 0.263±0.001 | | | |
| C3 K=8 | 0.267±0.001 | | | |
| C3 K=10 | 0.273±0.001 | | | |
| COSAC K=2 | 0.125±0.002 | | | |
| COSAC K=4 | 0.115±0.001 | | | best |
| COSAC K=6 | 0.107±0.001 | | | best |
| COSAC K=8 | 0.103±0.001 | | | best |
| COSAC K=10 | 0.102±0.001 | | | best |
| claim: COSAC vs MA-GRPO at K=10 | −18% | | | |

### 7.2 Table 2 (ARC, mean±SE over 10 questions)
| cell | reported | ours | diff | note |
|---|---|---|---|---|
| AUC α=0 MA-GRPO | 0.663±0.022 | | | |
| AUC α=0 HA-GRPO | 0.658±0.050 | | | |
| AUC α=0 C3 | 0.564±0.023 | | | |
| AUC α=0 COSAC | 0.721±0.029 | | | best |
| AUC α=0.5 MA-GRPO | 0.689±0.019 | | | |
| AUC α=0.5 HA-GRPO | 0.646±0.057 | | | |
| AUC α=0.5 C3 | 0.629±0.029 | | | |
| AUC α=0.5 COSAC | 0.747±0.012 | | | best |
| AUC α=1 MA-GRPO | 0.738±0.006 | | | |
| AUC α=1 HA-GRPO | 0.678±0.056 | | | |
| AUC α=1 C3 | 0.615±0.026 | | | |
| AUC α=1 COSAC | 0.757±0.023 | | | best |
| Final α=0 MA-GRPO | 0.838±0.043 | | | |
| Final α=0 HA-GRPO | 0.844±0.095 | | | |
| Final α=0 C3 | 0.650±0.112 | | | |
| Final α=0 COSAC | 0.910±0.039 | | | best |
| Final α=0.5 MA-GRPO | 0.897±0.047 | | | |
| Final α=0.5 HA-GRPO | 0.852±0.086 | | | |
| Final α=0.5 C3 | 0.806±0.072 | | | |
| Final α=0.5 COSAC | 0.925±0.028 | | | best |
| Final α=1 MA-GRPO | 0.922±0.027 | | | best |
| Final α=1 HA-GRPO | 0.813±0.079 | | | |
| Final α=1 C3 | 0.625±0.081 | | | |
| Final α=1 COSAC | 0.903±0.038 | | | |
| claim: regret reduction vs best baseline (α=0) | 17% | | | (1−AUC) |

### 7.3 App. M.5 small table (sign check only)
| cell | reported | ours | diff | note |
|---|---|---|---|---|
| MA-GRPO adv, agents 0–3 | −0.016 ×4 | | | depends on the unseen batch |
| COSAC adv agent 0 | +0.040 | | | sign + |
| COSAC adv agent 1 | −0.109 | | | sign − |
| COSAC adv agent 2 | −0.109 | | | sign − |
| COSAC adv agent 3 | +0.138 | | | sign + |

### 7.4 Table 5 (XOR identification, 200 games)
| cell | reported | ours | diff | note |
|---|---|---|---|---|
| λ0 agent-wise R² | 0.707±0.008 | | | |
| λ0 agent-wise MSE1 | 0.061±0.006 | | | |
| λ0 agent-wise MSE2 | 0.026±0.002 | | | |
| λ0 +pair R² | 0.682±0.009 | | | |
| λ0 +pair MSE1 | 0.067±0.007 | | | |
| λ0 +pair MSE2 | 0.099±0.004 | | | |
| λ0.25 agent-wise R² | 0.542±0.010 | | | |
| λ0.25 agent-wise MSE1 | 0.055±0.005 | | | |
| λ0.25 agent-wise MSE2 | 0.128±0.003 | | | |
| λ0.25 +pair R² | 0.560±0.010 | | | |
| λ0.25 +pair MSE1 | 0.047±0.005 | | | |
| λ0.25 +pair MSE2 | 0.116±0.004 | | | |
| λ0.5 agent-wise R² | 0.286±0.017 | | | |
| λ0.5 agent-wise MSE1 | 0.082±0.007 | | | |
| λ0.5 agent-wise MSE2 | 0.452±0.010 | | | |
| λ0.5 +pair R² | 0.479±0.013 | | | |
| λ0.5 +pair MSE1 | 0.051±0.004 | | | |
| λ0.5 +pair MSE2 | 0.206±0.006 | | | |
| λ0.75 agent-wise R² | 0.165±0.018 | | | |
| λ0.75 agent-wise MSE1 | 0.141±0.014 | | | |
| λ0.75 agent-wise MSE2 | 0.998±0.022 | | | |
| λ0.75 +pair R² | 0.557±0.009 | | | |
| λ0.75 +pair MSE1 | 0.063±0.005 | | | |
| λ0.75 +pair MSE2 | 0.366±0.012 | | | |
| λ1 agent-wise R² | 0.184±0.018 | | | |
| λ1 agent-wise MSE1 | 0.240±0.029 | | | |
| λ1 agent-wise MSE2 | 1.742±0.032 | | | |
| λ1 +pair R² | 0.643±0.008 | | | |
| λ1 +pair MSE1 | 0.106±0.011 | | | |
| λ1 +pair MSE2 | 0.643±0.020 | | | same digits as R² (Q8) |

### 7.5 Table 6 (XOR optimization, 100 seeds)
| cell | reported | ours | diff | note |
|---|---|---|---|---|
| COSAC agent-wise λ0 | 0.160±0.010 | | | |
| COSAC agent-wise λ1 | 0.144±0.007 | | | |
| COSAC +pair λ0 | 0.183±0.013 | | | |
| COSAC +pair λ1 | 0.084±0.001 | | | lowest |
| MA-GRPO λ0 | 0.215±0.013 | | | |
| MA-GRPO λ1 | 0.104±0.002 | | | |
| HA-GRPO λ0 | 0.215±0.012 | | | |
| HA-GRPO λ1 | 0.103±0.002 | | | |
| C3 λ0 | 0.460±0.012 | | | 12 iterations |
| C3 λ1 | 0.274±0.003 | | | 12 iterations |

### 7.6 Table 7 + Fig 5 (MBPP, AUC mean over 3 seeds)
| cell | reported | ours | diff | note |
|---|---|---|---|---|
| 589 COSAC | .798 | | | |
| 589 MA-GRPO | .667 | | | |
| 242 COSAC | .994 | | | |
| 242 MA-GRPO | .994 | | | |
| 170 COSAC | .885 | | | |
| 170 MA-GRPO | .889 | | | |
| 56 COSAC | .940 | | | |
| 56 MA-GRPO | .971 | | | |
| 419 COSAC | .978 | | | |
| 419 MA-GRPO | .993 | | | |
| 435 COSAC | .979 | | | |
| 435 MA-GRPO | .972 | | | |
| 796 COSAC | 1.000 | | | |
| 796 MA-GRPO | 1.000 | | | |
| 249 COSAC | .970 | | | |
| 249 MA-GRPO | .883 | | | |
| 606 COSAC | .964 | | | |
| 606 MA-GRPO | .305 | | | drives 81% of the gain |
| 797 COSAC | .971 | | | |
| 797 MA-GRPO | .994 | | | |
| Mean COSAC | .948 (±0.011) | | | |
| Mean MA-GRPO | .867 (±0.014) | | | |
| Fig 5 regret COSAC | 0.052 | | | |
| Fig 5 regret MA-GRPO | 0.133 | | | |
| regret reduction | 61% | | | |
| paired t-test p (30 cells) | 0.051 | | | exploratory |
| same final reward | 22/30 | | | |
| reduction without 606 | 24% | | | |
| W/T/L over tasks | 4/2/4 | | | |

### 7.7 Fig 2 (MSE, [D])
| cell | reported | ours | diff | note |
|---|---|---|---|---|
| L: COSAC K=2/4/8/16 | 0.149 / 0.200 / 0.325 / 0.350 | | | |
| L: C3 K=2/4/8/16 | 0.223 / 0.373 / 0.602 / 0.742 | | | |
| L: MA-GRPO K=2/4/8/16 | 1.01 / 2.45 / 5.48 / 10.1 | | | |
| L: HA-GRPO K=2/4/8/16 | 1.22 / 2.89 / 7.19 / 16.2 | | | |
| R: COSAC λ=0/.25/.5/.75/1 | 0.0301 / 0.185 / 0.329 / 0.574 / 0.919 | | | 0.92 [P] |
| R: C3 λ=0/.25/.5/.75/1 | 1.19 / 1.04 / 1.16 / 1.40 / 1.76 | | | 1.76 [P] |
| R: MA-GRPO λ=0/.25/.5/.75/1 | 2.49 / 2.53 / 2.91 / 3.56 / 4.48 | | | |
| R: HA-GRPO λ=0/.25/.5/.75/1 | 3.03 / 3.13 / 3.75 / 4.88 / 6.61 | | | |
| ratio C3/COSAC @K=16 | ≈2× [P] | | | |
| ratio MA/COSAC @K=16 | 30× [P] | | | |
| ratio HA/COSAC @K=16 | 46× [P] | | | |

### 7.8 Fig 6 (K=16 per agent, [D]); compare per agent and in the mean
| cell | reported (agents 0..15) | ours | diff | note |
|---|---|---|---|---|
| COSAC | .257 .365 .354 .390 .333 .317 .563 .462 .339 .363 .316 .268 .330 .341 .334 .269 | | | flat |
| C3 | 1.96 1.34 .866 .768 1.14 1.07 .635 .761 .616 .575 .497 .416 .407 .398 .312 .123 | | | decreasing |
| MA-GRPO | 9.74 10.4 9.87 10.1 10.4 10.1 9.84 10.1 9.80 10.4 10.4 10.3 10.0 9.64 10.1 10.2 | | | flat |
| HA-GRPO | 9.74 12.4 12.1 13.4 14.9 14.7 14.5 14.9 16.3 17.6 18.9 19.5 19.0 18.8 20.0 21.5 | | | increasing |

### 7.9 Fig 7 (wide format; reported = the §2 Fig 7 grid [D])
Template: one row per (K, ρ, method), all 60 rows below. Columns: λ=0 rep, ours, λ=.25 rep, ours, λ=.5 rep, ours, λ=.75 rep, ours, λ=1 rep, ours. Acceptance: our per-K averages must equal our Table 1 (identity), and each cell should be within 2×SE of the reported value.

| K | ρ | method | λ0 rep | ours | λ.25 rep | ours | λ.5 rep | ours | λ.75 rep | ours | λ1 rep | ours |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 0 | COSAC | .060 | | .060 | | .083 | | .103 | | .122 | |
| 10 | 0 | MA-GRPO | .080 | | .084 | | .108 | | .128 | | .146 | |
| 10 | 0 | HA-GRPO | .183 | | .202 | | .227 | | .265 | | .290 | |
| 10 | 0 | C3 | .246 | | .247 | | .264 | | .268 | | .264 | |
| 10 | 1 | COSAC | .070 | | .077 | | .092 | | .110 | | .122 | |
| 10 | 1 | MA-GRPO | .092 | | .098 | | .117 | | .134 | | .156 | |
| 10 | 1 | HA-GRPO | .204 | | .215 | | .242 | | .278 | | .297 | |
| 10 | 1 | C3 | .260 | | .261 | | .269 | | .272 | | .277 | |
| 10 | 2 | COSAC | .099 | | .104 | | .124 | | .145 | | .155 | |
| 10 | 2 | MA-GRPO | .113 | | .121 | | .144 | | .166 | | .182 | |
| 10 | 2 | HA-GRPO | .238 | | .238 | | .278 | | .306 | | .333 | |
| 10 | 2 | C3 | .280 | | .282 | | .295 | | .306 | | .298 | |
| 8 | 0 | COSAC | .065 | | .064 | | .091 | | .100 | | .114 | |
| 8 | 0 | MA-GRPO | .080 | | .081 | | .105 | | .118 | | .134 | |
| 8 | 0 | HA-GRPO | .158 | | .166 | | .187 | | .217 | | .250 | |
| 8 | 0 | C3 | .245 | | .243 | | .261 | | .259 | | .254 | |
| 8 | 1 | COSAC | .076 | | .077 | | .092 | | .109 | | .130 | |
| 8 | 1 | MA-GRPO | .091 | | .096 | | .112 | | .125 | | .146 | |
| 8 | 1 | HA-GRPO | .180 | | .185 | | .211 | | .239 | | .266 | |
| 8 | 1 | C3 | .259 | | .256 | | .264 | | .263 | | .265 | |
| 8 | 2 | COSAC | .103 | | .106 | | .118 | | .142 | | .152 | |
| 8 | 2 | MA-GRPO | .111 | | .122 | | .133 | | .162 | | .175 | |
| 8 | 2 | HA-GRPO | .206 | | .207 | | .240 | | .276 | | .289 | |
| 8 | 2 | C3 | .283 | | .284 | | .285 | | .297 | | .289 | |
| 6 | 0 | COSAC | .073 | | .071 | | .100 | | .104 | | .120 | |
| 6 | 0 | MA-GRPO | .084 | | .086 | | .104 | | .115 | | .127 | |
| 6 | 0 | HA-GRPO | .131 | | .138 | | .165 | | .169 | | .194 | |
| 6 | 0 | C3 | .245 | | .240 | | .254 | | .254 | | .255 | |
| 6 | 1 | COSAC | .082 | | .080 | | .102 | | .113 | | .114 | |
| 6 | 1 | MA-GRPO | .095 | | .094 | | .120 | | .125 | | .130 | |
| 6 | 1 | HA-GRPO | .147 | | .156 | | .176 | | .192 | | .208 | |
| 6 | 1 | C3 | .258 | | .252 | | .264 | | .256 | | .250 | |
| 6 | 2 | COSAC | .104 | | .117 | | .119 | | .156 | | .150 | |
| 6 | 2 | MA-GRPO | .115 | | .128 | | .142 | | .160 | | .160 | |
| 6 | 2 | HA-GRPO | .169 | | .177 | | .198 | | .229 | | .239 | |
| 6 | 2 | C3 | .278 | | .283 | | .285 | | .293 | | .273 | |
| 4 | 0 | COSAC | .085 | | .084 | | .108 | | .112 | | .126 | |
| 4 | 0 | MA-GRPO | .091 | | .091 | | .106 | | .107 | | .119 | |
| 4 | 0 | HA-GRPO | .108 | | .109 | | .132 | | .131 | | .148 | |
| 4 | 0 | C3 | .246 | | .239 | | .255 | | .241 | | .243 | |
| 4 | 1 | COSAC | .094 | | .095 | | .108 | | .122 | | .127 | |
| 4 | 1 | MA-GRPO | .104 | | .101 | | .111 | | .121 | | .115 | |
| 4 | 1 | HA-GRPO | .120 | | .119 | | .136 | | .152 | | .150 | |
| 4 | 1 | C3 | .257 | | .252 | | .254 | | .249 | | .230 | |
| 4 | 2 | COSAC | .116 | | .122 | | .129 | | .146 | | .156 | |
| 4 | 2 | MA-GRPO | .119 | | .129 | | .129 | | .141 | | .147 | |
| 4 | 2 | HA-GRPO | .143 | | .149 | | .164 | | .184 | | .183 | |
| 4 | 2 | C3 | .272 | | .280 | | .265 | | .277 | | .263 | |
| 2 | 0 | COSAC | .112 | | .102 | | .127 | | .116 | | .114 | |
| 2 | 0 | MA-GRPO | .114 | | .101 | | .118 | | .099 | | .091 | |
| 2 | 0 | HA-GRPO | .115 | | .100 | | .120 | | .104 | | .095 | |
| 2 | 0 | C3 | .253 | | .231 | | .257 | | .220 | | .208 | |
| 2 | 1 | COSAC | .115 | | .112 | | .122 | | .127 | | .123 | |
| 2 | 1 | MA-GRPO | .119 | | .116 | | .110 | | .118 | | .097 | |
| 2 | 1 | HA-GRPO | .119 | | .119 | | .115 | | .120 | | .104 | |
| 2 | 1 | C3 | .262 | | .254 | | .240 | | .236 | | .207 | |
| 2 | 2 | COSAC | .132 | | .134 | | .146 | | .152 | | .141 | |
| 2 | 2 | MA-GRPO | .133 | | .135 | | .127 | | .136 | | .121 | |
| 2 | 2 | HA-GRPO | .135 | | .138 | | .130 | | .140 | | .127 | |
| 2 | 2 | C3 | .277 | | .267 | | .263 | | .263 | | .229 | |

### 7.10 Fig 8 (wide format; reported = the §2 Fig 8 grid [D])
| K | λ | method | ρ0 rep | ours | ρ5 rep | ours | ρ10 rep | ours | ρ20 rep | ours |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 0 | COSAC | .277 | | .417 | | .441 | | .427 | |
| 2 | 0 | COSAC-Direct | .248 | | .433 | | .517 | | .506 | |
| 2 | 0.25 | COSAC | .313 | | .411 | | .463 | | .451 | |
| 2 | 0.25 | COSAC-Direct | .275 | | .418 | | .538 | | .528 | |
| 2 | 0.5 | COSAC | .283 | | .401 | | .452 | | .485 | |
| 2 | 0.5 | COSAC-Direct | .255 | | .413 | | .523 | | .555 | |
| 2 | 0.75 | COSAC | .287 | | .396 | | .456 | | .452 | |
| 2 | 0.75 | COSAC-Direct | .269 | | .412 | | .517 | | .517 | |
| 2 | 1.0 | COSAC | .299 | | .407 | | .465 | | .460 | |
| 2 | 1.0 | COSAC-Direct | .279 | | .411 | | .523 | | .520 | |
| 4 | 0 | COSAC | .282 | | .505 | | .588 | | .590 | |
| 4 | 0 | COSAC-Direct | .238 | | .529 | | .698 | | .700 | |
| 4 | 0.25 | COSAC | .309 | | .512 | | .595 | | .595 | |
| 4 | 0.25 | COSAC-Direct | .263 | | .532 | | .706 | | .712 | |
| 4 | 0.5 | COSAC | .293 | | .503 | | .600 | | .615 | |
| 4 | 0.5 | COSAC-Direct | .254 | | .513 | | .705 | | .718 | |
| 4 | 0.75 | COSAC | .302 | | .503 | | .608 | | .642 | |
| 4 | 0.75 | COSAC-Direct | .266 | | .505 | | .696 | | .731 | |
| 4 | 1.0 | COSAC | .296 | | .484 | | .603 | | .612 | |
| 4 | 1.0 | COSAC-Direct | .262 | | .507 | | .683 | | .700 | |
| 8 | 0 | COSAC | .284 | | .569 | | .699 | | .706 | |
| 8 | 0 | COSAC-Direct | .236 | | .602 | | .823 | | .827 | |
| 8 | 0.25 | COSAC | .310 | | .570 | | .705 | | .694 | |
| 8 | 0.25 | COSAC-Direct | .260 | | .592 | | .826 | | .821 | |
| 8 | 0.5 | COSAC | .309 | | .569 | | .714 | | .720 | |
| 8 | 0.5 | COSAC-Direct | .263 | | .589 | | .823 | | .827 | |
| 8 | 0.75 | COSAC | .317 | | .564 | | .726 | | .724 | |
| 8 | 0.75 | COSAC-Direct | .275 | | .575 | | .826 | | .823 | |
| 8 | 1.0 | COSAC | .319 | | .558 | | .715 | | .726 | |
| 8 | 1.0 | COSAC-Direct | .279 | | .569 | | .808 | | .817 | |

### 7.11 Fig 9 (ARC curves)
| cell | reported | ours | diff | note |
|---|---|---|---|---|
| per (α, method): 25-point curve | §2 Fig 9 vectors [D] | | | report Pearson r and max abs dev |
| per (α, method): curve mean | see §2 (e.g. COSAC α0 .706) | | | Table 2 AUC is 0.010–0.015 higher (Q5) |
| per (α, method): last point | see §2 | | | |

### 7.12 Robotics (Figs 11, 12, 14, 15) — "re-created scene"
| cell | reported | ours | diff | note |
|---|---|---|---|---|
| Peg MSE det COSAC / C3 / MA / HA | 0.0000 / 0.0116 / 0.0355 / 0.0365 | | | [L] |
| Peg MSE jitter COSAC / C3 / MA / HA | 0.0013 / 0.0132 / 0.0383 / 0.0392 | | | [L] |
| Peg AUC det COSAC / Direct / MA / HA / C3 | 0.944 / 0.948 / 0.892 / 0.897 / 0.904 | | | 1−reg [L] |
| Peg AUC jitter COSAC / Direct / MA / HA | 0.909 / 0.911 / 0.879 / 0.879 | | | |
| Beam MSE det COSAC / C3 / MA / HA | 0.064 / 0.079 / 0.148 / 0.147 | | | [L] |
| Beam MSE jitter COSAC / C3 / MA / HA | 0.053 / 0.064 / 0.152 / 0.157 | | | [L] |
| Beam AUC det COSAC / Direct / MA / HA | 0.963 / 0.965 / 0.950 / 0.955 | | | |
| Beam AUC jitter COSAC / Direct / MA / HA | 0.950 / 0.944 / 0.927 / 0.935 | | | |
| Beam jitter final COSAC / MA / HA | 0.977 / 0.980 / 0.989 | | | [P] |

### 7.13 Config alignment (Table 4, App. M.3, App. N)
For every hyperparameter in §3.3 and Table 4, record: used value, = paper?, and the deviation id (U-number). These must all be ticked before the grids are launched.

---

## 8. Open questions affecting reproduction
- **Q1 (highest impact). "Normalized regret" is never defined** (Table 1, Figs 7/8, Table 6). It is unclear whether it is computed against f* and f_min, J(π_0), or uniform, and whether it is averaged over iterations or over reward calls. Mitigation: U3, compute all three and fit to the paper's cells.
- **Q2.** Fig 8 regrets (0.24–0.83) are on a different scale from Fig 7 (0.06–0.33). This is presumably due to T=25 vs 25(1+2K), and also because high ρ makes initial policies near-deterministic, but it is not stated.
- **Q3.** C3 budget: App. E/M give N(1+K·M_c3) (linear in K), while App. K says "C3's O(K²) per-iteration replay cost". This sets T for every other method in Table 1.
- **Q4.** The bandit COSAC "ridge" estimator for MSE ("closed-form ridge solver to probe the direct-effect behavior"). It is unclear whether it is the full Eq. (4) with exact expectations, or D_k only. Also whether a within-pass sequential update happens. Fig 6 shows HA-GRPO error growing with agent index, which implies upstream updates inside the "single pass".
- **Q5.** ARC AUC and final definitions. The digitized Fig 9 curve means are 0.010–0.015 below the Table 2 AUC for all 12 (α, method) pairs, and some last points differ (C3 α=0: plot 0.692 vs table 0.650). The plotted curves might be smoothed, or AUC/final might be computed on different data.
- **Q6. ARC learning rate of 1e-6 with LoRA (B=0 init) and one PPO step × 25 iterations** moves the policy very little in theory. The reported curves rise from about 0.55 to about 0.9. If our curves stay flat, the gap lies in an unreported detail: LoRA init, LR schedule, loss reduction, or whether the reward rises partly through sampling noise. This is the largest risk for Table 2.
- **Q7.** ARC: whether the ridge is per-batch or running, and the HA-GRPO clip value and ratio level.
- **Q8.** Table 5, row λ_xor=1 + pairwise: R²=0.643 and agent-2 MSE=0.643 have identical digits. This may be a coincidence or a transcription error in the paper.
- **Q9.** MBPP: the paper gives no role prompts, decoding settings, max tokens, ridge λ, adaptive-bin rule, PPO/KL settings or LoRA rank. The Fig 5 and Table 7 cells depend heavily on these, and task 606 alone drives 81% of the gain, so the result is highly sensitive.
- **Q10.** Robotics: no scene geometry, weights, reward formula, N or tuned LR is given. Results can only be qualitative ("re-created scene"). The text mentions a C3 comparison in beam-deterministic training that is absent from the PNG.
- **Q11.** C3 implementation in the bandit (App. G mentions "prefix-filtering effective-sample-size loss"), compared with the replay description in §4.1.
- **Q12.** MiniLM checkpoint id. The licence (Apache 2.0) points to `sentence-transformers/all-MiniLM-L6-v2`.
- **Q13.** Hardware numerics: the paper ran ARC in fp32 on Maxwell; we will use bf16 on A800. This should matter little but it is a deviation.

---

## Sources
- https://arxiv.org/html/2604.17693v3 (full text, tables, SVG/PNG figure assets)
- https://arxiv.org/pdf/2604.17693v3 (text cross-check)
- https://arxiv.org/abs/2604.17693v3 (versions, comments)
- https://neurips.cc/virtual/2026/poster/150611
- OpenReview API search → forum gs2iunr5fs (NeurIPS 2026 poster, no supplementary material)
- https://shripaddeshmukh.github.io/ and the GitHub API (user `shripaddeshmukh`; repository searches)
- https://arxiv.org/abs/2603.06859 (C3), https://arxiv.org/abs/2508.04652 (MAGRPO; code github.com/OpenMLRL/CoMLRL)
- HF API: Qwen/Qwen3-0.6B, Qwen/Qwen3-1.7B, sentence-transformers/all-MiniLM-L6-v2, google-research-datasets/mbpp, allenai/ai2_arc
