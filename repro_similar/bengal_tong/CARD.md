# Reproduction card: Ben-Gal & Tong, "Marginal-Contribution Policy Gradients under Filtered Feedback for Multi-Agent LLMs" (arXiv 2604.22785v3)

Card written 2026-12-02. Nothing was run and nothing was downloaded except the paper itself (HTML v3, PDF v3, and the SVG figure files of the HTML build, all read as web pages).

**Sources used for every number below**
- HTML v3: https://arxiv.org/html/2604.22785v3. Full text extracted machine-side. Math is taken from the LaTeX `alttext`, so equations are copied from the source.
- PDF v3: https://arxiv.org/pdf/2604.22785v3 (40 pages). Text was extracted with PyMuPDF and every numeric table grid was checked against it automatically: 17 of 17 numeric tables match. Table 1 and the inline example are not numeric grids.
- Figures 2–4 are SVGs in the HTML build. Their plotted values were recovered from the vector geometry, calibrated on tick marks and cross-checked against Table 6 and Table 14 values that the paper also prints. They are marked "≈".
- Licence: the paper is **CC BY 4.0**. Tables and equations are transcribed under that licence, with attribution to Ben-Gal & Tong (2026), arXiv:2604.22785v3.

**Known HTML/PDF discrepancies (use the PDF)**
- §7.1 cites "(Table 3)" for the 18 confirmation cells in the HTML, and the captions of Tables 8 and 9 say "κ(X) as in Table 3". The PDF says **Table 2** in both places. This is a LaTeXML artefact: Tables 2 and 3 share one float.
- Figure 3 in the HTML shows the same SVG twice. The PDF has one image with two panels, "form (a), theory" and "form (b), GRPO". The caption calls them "Top" and "Bottom".
- In the Figure 2 top row, the third panel is printed as "(b) GRPO form: SNR / SNR(S)". It should read (c).

---

## 0. Code-release search (done 2026-12-02)

| Where | Result |
|---|---|
| arXiv abs page v3 | No code, data or project link. Comments: "40 pages, 4 figures, 18 tables". Licence CC BY 4.0. Versions: v1 3 Apr 2026 (22 KB), v2 8 Sep 2026 (33 KB), v3 14 Nov 2026 (150 KB). |
| PDF v3 hyperlinks | Only `https://arxiv.org/abs/2604.22785v3`. |
| Web search (title, arXiv id, v1 title "CoFi-PGMA: Counterfactual Policy Gradients under Filtered Feedback for Multi-Agent LLMs") | Only arXiv, alphaXiv, deeplearn.org and chatpaper mirrors. No repository. |
| GitHub repository search ("CoFi-PGMA"; "filtered feedback multi-agent marginal contribution") | 0 repositories. |
| Paper text | Mentions internal files `PREDICTIONS.md`, `PREDICTIONS_2.md`, `PREDICTIONS_3.md` "in the code (repository)". Not public. |
| Related, but a different paper | C3 (arXiv 2603.06859): github.com/EIT-EAST-Lab/C3. CCPO (arXiv 2603.21563): github.com/bhai114/ccpo. Not usable for this reproduction. |

**Conclusion:** no public code exists. Everything below is a from-paper reimplementation.

---

## 1. Paper identity and method specification

### 1.1 Identity

| Field | Value |
|---|---|
| Title | Marginal-Contribution Policy Gradients under Filtered Feedback for Multi-Agent LLMs |
| arXiv | 2604.22785v3 (14 Nov 2026), cs.LG, DOI 10.48550/arXiv.2604.22785 |
| Authors | Elai Ben-Gal (Dept. of Mathematics, Stanford). The second author is listed as "Stela Tong" on the arXiv listing and as "Yunjin Tong" (Graduate School of Business, Stanford) in the paper's title block. |
| Earlier title (v1) | "CoFi-PGMA: Counterfactual Policy Gradients under Filtered Feedback for Multi-Agent LLMs" |
| Claim in one line | In routed multi-agent LLM systems with one rewarded output, winner-take-all is biased by the displaced competitor return. Any reward-minus-baseline signal whose baseline ignores the agent's own output is gradient-correct, and its variance splits into irreducible + baseline-mismatch + noise terms. A removal-contribution estimate (DR-agree) beats shared reward in pre-registered nine-agent GSM8K training (p = 7.5·10⁻⁵) and tolerates 2× the learning rate. |
| Main experimental objects | Llama-3.2-3B-Instruct agents, each with its own LoRA adapter. A learned hashed-embedding router. GSM8K, plus SVAMP for one measurement. A tabular toy routed system. |

### 1.2 System model (§3)

Notation: random variables are uppercase, realizations lowercase, estimators carry a hat. Agents sit in layers $\ell\in\{1,\ldots,L\}$, with $N_{\ell}=\{1,\dots,K_{\ell}\}$. Agents in a layer observe the history $H_{\ell}$ (the prompt plus all earlier-layer outputs) and act conditionally independently, $A_{\ell}^{(i)}\sim\pi_{\theta_{i}}(\cdot\mid H_{\ell})$:

$$\mathbb{P}_{\theta}\left(A_{\ell}^{(N_{\ell})}=a^{(N_{\ell})}\mid H_{\ell}=h\right)=\prod_{i\in N_{\ell}}\pi_{\theta_{i}}\left(a^{(i)}\mid h\right). \tag{1}$$

- Mechanism: $Y=M(H_{1},A,\xi)$. Bounded reward $G=r(H_{1},Y)$. Objective $J_{\mathrm{sys}}(\theta)=\mathbb{E}_{\theta}[G]$.
- Score: $\Psi_{i}=\nabla_{\theta_{i}}\log\pi_{\theta_{i}}(A_{\ell}^{(i)}\mid H_{\ell})$. Assumptions: $\mathbb{E}\lVert\Psi_{i}\rVert^{2}<\infty$, gradients and expectations can be interchanged, everything is on-policy.
- Training signal: agent $i$ updates along $\Psi_{i}X_{i}$. $X_i$ is **gradient-correct** iff $\mathbb{E}[\Psi_{i}X_{i}]=\nabla_{\theta_{i}}J_{\mathrm{sys}}$. Shared reward $X_i=G$ is gradient-correct.
- Allocation rule: $X_{i}=\alpha_{i}G$ with $\alpha_{i}\in[0,1]$, $\sum_i\alpha_i=1$. Private utility is $U_{i}(\theta)=\mathbb{E}_{\theta}[\alpha_{i}G]$, and $J_{\mathrm{sys}}=\sum_{i}U_{i}$.

**Proposition 1 (the reward's law does not identify contribution).** There are two systems with the same policies and the same law of $G$ in which

$$\mathbb{E}[G\mid H,A^{(1)}]-\mathbb{E}[G\mid H] \tag{2}$$

is nonconstant in one and zero a.s. in the other. Construction (App. C.1): $A^{(1)},A^{(2)}\sim$ Bernoulli(1/2), $r(h,y)=y$, and $M$ deploys $A^{(1)}$ or $A^{(2)}$.

### 1.3 Routed systems and the winner-take-all bias (§3.1, App. D)

A single layer has $N=\{1..K\}$. The router draws $I\sim p(\cdot\mid H,A^{(1:K)})$ and deploys $Y=A^{(I)}$. Softmax routing with uniform exploration:

$$p_{j}=(1-\epsilon)\,\frac{e^{s(H,A^{(j)})/\tau}}{\sum_{k=1}^{K}e^{s(H,A^{(k)})/\tau}}+\frac{\epsilon}{K}, \tag{3}$$

with $R^{(j)}:=r(H,A^{(j)})$ and $G=R^{(I)}$. Winner-take-all (W) is $\alpha_{i}=\mathbf{1}_{\{I=i\}}$. Define

$$D_{i}:=\sum_{j\neq i}p_{j}R^{(j)},\qquad d_{i}(H,A^{(i)}):=\mathbb{E}[D_{i}\mid H,A^{(i)}],\qquad\bar{d}_{i}(H):=\mathbb{E}\left[D_{i}\mid H\right].$$

**Theorem 1 (the winner-take-all bias is the displaced return).** If the router depends on $\theta_i$ only through the candidates, then

$$\mathbb{E}\left[\mathbf{1}_{\{I=i\}}\Psi_{i}G\right]=\nabla_{\theta_{i}}U_{i}, \tag{4}$$

$$b_{i}=-\nabla_{\theta_{i}}\sum_{j\neq i}U_{j}=-\mathbb{E}\left[\Psi_{i}\left(d_{i}(H,A^{(i)})-\bar{d}_{i}(H)\right)\right]. \tag{5}$$

$b_i=0$ iff $d_i-\bar d_i$ is $L^2$-orthogonal to every coordinate of $\Psi_i$. Two sufficient conditions: $\mathbb{E}[D_{i}\mid H,A^{(i)}]=\mathbb{E}[D_{i}\mid H]$, or a router that is candidate-blind for $i$. **A uniform router (used in the nine-agent study) makes W unbiased.**

App. D:
- **Proposition 6.** Selection makes private utility risk-sensitive. Example: $K=2$, $\epsilon=0$, $\tau=1$, $s=R$, $R^{(2)}=c$. Then $U_1^{\rm safe}=\tfrac12\mathrm{sigmoid}(\tfrac12-c)$ and $U_1^{\rm risky}=\tfrac12\mathrm{sigmoid}(1-c)$.
- **Remark 2.** The converse of Theorem 1 holds when the score is complete, as in a tabular softmax.
- **Proposition 7.** Directional inflation under monotone routing: with $s=\kappa(R)$ for increasing $\kappa$ and $\zeta_{w_i}(h,r)$ nondecreasing in $r$,

$$w_{i}^{\top}b_{i}\geq 0,\qquad\mathbb{E}\left[\mathbf{1}_{\{I=i\}}\,w_{i}^{\top}\Psi_{i}G\right]\geq w_{i}^{\top}\nabla_{\theta_{i}}J_{\mathrm{sys}}. \tag{25}$$

Inline example (two routed agents, $p=(0.8,0.2)$): reproduced as table T0 in §2.

### 1.4 Marginal contribution (§4)

Fix one layer. $v:2^N\to\mathbb R$. **Totality** means $\sum_{i\in S}\Delta_i=v(S)$ for every $S$.

**Proposition 2.** With $v(\varnothing)=0$, the following are equivalent: (i) scalars satisfying totality exist; (ii)

$$v(S\cup\{i,j\})-v(S\cup\{i\})=v(S\cup\{j\})-v(S); \tag{6}$$

(iii) $v$ is additive. In that case $\Delta_i=v(\{i\})$. Remark 1 gives the counterexample $v(\{1\})=v(\{2\})=0$, $v(\{1,2\})=1$.

**Proposition 3.** Ordered totality,

$$\sum_{k=1}^{m}\Delta_{i_{k}\mid\{i_{1},\dots,i_{k-1}\}}=v(T) \tag{23}$$

for every ordering, forces $\Delta_{i\mid S}=v(S\cup\{i\})-v(S)$. This set of values is the "contribution field".

**Evaluation rules.** $q^{\rho}(S):=\mathbb{E}[G^{\rho}_{S}\mid H,A^{(S)}]$,

$$v^{\rho}(S):=q^{\rho}(S)-q^{\rho}(\varnothing),\qquad\Delta^{\rho}_{i\mid S}:=v^{\rho}(S\cup\{i\})-v^{\rho}(S)=q^{\rho}(S\cup\{i\})-q^{\rho}(S); \tag{7}$$

$$q^{\mathrm{ret}}(S):=\mathbb{E}\left[G\mid H,A^{(S)}\right] \tag{8}$$

The retention rule averages omitted agents under their current policies. The removal rule deletes omitted agents and runs the reduced system (for a router: routing over the remaining candidates). Every retention entry is a valid signal. Under removal, only the leave-one-out entry $\Delta^{\rm rem}_{i\mid N\setminus\{i\}}$ is guaranteed valid. In the two-agent example, $\Delta^{\rm rem}_1=0.8(R^{(1)}-R^{(2)})$.

### 1.5 Valid training signals and variance (§5)

**Lemma 1 (baseline invariance).** If

$$\mathbb{E}[B_{i}\mid H,A^{(i)}]=\mathbb{E}\left[B_{i}\mid H\right], \tag{9}$$

then

$$\mathbb{E}\left[\Psi_{i}\left(G-B_{i}\right)\right]=\nabla_{\theta_{i}}J_{\mathrm{sys}}. \tag{10}$$

The same holds for $B_i(S)$ with a random background $S\perp A^{(i)}\mid H$.

**Corollary 1.** For every $S\subseteq N\setminus\{i\}$:

$$\mathbb{E}\left[\Psi_{i}\,\Delta^{\mathrm{ret}}_{i\mid S}\right]=\mathbb{E}\left[\Psi_{i}\left(G-q^{\mathrm{ret}}(S)\right)\right]=\nabla_{\theta_{i}}J_{\mathrm{sys}}. \tag{11}$$

**Proposition 4.** Let $\omega_{i}:=\lVert\Psi_{i}\rVert^{2}$, $\bar{\omega}_{i}:=\mathbb{E}[\omega_{i}\mid H]$, and $B^{\star}_{T}:=\mathbb{E}[\omega_{i}G\mid H,A^{(T)}]/\bar{\omega}_{i}$.
- (i) For nested $S\subseteq T$: $\mathbb{E}[\mathrm{Var}(G\mid H,A^{(T)})]\le\mathbb{E}[\mathrm{Var}(G\mid H,A^{(S)})]$.
- (ii) Best baseline:

$$\operatorname{tr}\operatorname{Cov}\left(\Psi_{i}(G-B)\right)=\operatorname{tr}\operatorname{Cov}\left(\Psi_{i}(G-B^{\star}_{T})\right)+\mathbb{E}\left[\bar{\omega}_{i}\left(B-B^{\star}_{T}\right)^{2}\right]. \tag{12}$$

- (iii) Three-term decomposition. Let $\bar g:=\mathbb{E}[G\mid H,A^{(N)}]$, $\mathbb{E}[X\mid H,A^{(N)}]=\bar g-\beta$ with $\beta=\beta(H,A^{(N\setminus\{i\})})$, $\zeta:=X-(\bar g-\beta)$ and $B^\star:=B^\star_{N\setminus\{i\}}$. Then

$$\operatorname{tr}\operatorname{Cov}\left(\Psi_{i}X\right)=\underbrace{\operatorname{tr}\operatorname{Cov}\left(\Psi_{i}(\bar{g}-B^{\star})\right)}_{\text{irreducible}}+\underbrace{\mathbb{E}\left[\bar{\omega}_{i}(\beta-B^{\star})^{2}\right]}_{\text{baseline mismatch}}+\underbrace{\mathbb{E}\left[\omega_{i}\zeta^{2}\right]}_{\text{noise}}. \tag{13}$$

Shared reward has $\beta=0$ and noise $\nu:=G-\bar g$ (router noise). Step-size argument (Bottou et al.): an SGD step along an unbiased $u$ increases an $L$-smooth $J$ in expectation when $\eta<2\lVert\nabla J\rVert^2/(L\,\mathbb E\lVert u\rVert^2)$. So a smaller second moment tolerates a larger learning rate.

### 1.6 Learning contributions with a masked critic (§6)

Draw a background $S$ independently of $(A^{(N)},G)$ given $H$, and fit $\hat q_\phi(H,m(S),A^{(S)})$:

$$\mathcal{L}(\phi)=\mathbb{E}\left[\left(G-\hat{q}_{\phi}\left(H,m(S),A^{(S)}\right)\right)^{2}\right]. \tag{14}$$

**Lemma 2.**

$$\hat{q}_{\phi}\!\left(H,m(S),A^{(S)}\right)=\mathbb{E}\left[G\mid H,A^{(S)}\right] \tag{15}$$

**Proposition 5.** With $\widehat\Delta_{i\mid S}:=G-\hat q_\phi(S)$ and a critic that excludes $A^{(i)}$:

$$\mathbb{E}\left[\Psi_{i}\,\widehat{\Delta}_{i\mid S}\right]=\nabla_{\theta_{i}}J_{\mathrm{sys}}, \tag{16}$$

$$\mathbb{E}\left[\widehat{\Delta}_{i\mid S}\,\Big|\,H,A^{(S\cup\{i\})}\right]-\Delta_{i\mid S}=\mathbb{E}\left[G\mid H,A^{(S)}\right]-\hat{q}_{\phi}(S). \tag{17}$$

The critic *difference* $\hat q(S\cup\{i\})-\hat q(S)$ is not covered.

> No experiment in the paper trains the masked critic (14). Table 4's text says "the exercise says nothing … about the masked critic". It is theory only, and nothing needs reproducing.

### 1.7 Removal contributions under routing (§6.1, App. E, App. F)

Selection does not change a candidate's expected reward:

$$\mathbb{E}\left[R^{(j)}\mid H,A^{(1:K)},I=j\right]=\mathbb{E}\left[R^{(j)}\mid H,A^{(j)}\right]=:g_{j}(H,A^{(j)}), \tag{18}$$

so $\bar g=\sum_j p_jg_j$.

**Removed propensities (App. E).** Rule (3) is re-run on the $K-1$ survivors; this is not a renormalisation of $p_j$:

$$p_{j}=(1-\epsilon)\frac{w_{j}}{\sum_{k=1}^{K}w_{k}}+\frac{\epsilon}{K},\qquad p_{j}^{-i}=(1-\epsilon)\frac{w_{j}}{\sum_{k\neq i}w_{k}}+\frac{\epsilon}{K-1}\quad(j\neq i),\qquad w_j=e^{s(H,A^{(j)})/\tau}.$$

The removal contribution is $\Delta_{i}^{\mathrm{rem}}:=\sum_{j}p_{j}g_{j}-\sum_{j\neq i}p_{j}^{-i}g_{j}$.

**Corollary 2.**

$$\mathbb{E}\left[\Psi_{i}\left(G-G^{-i}_{\mathrm{route}}\right)\right]=\nabla_{\theta_{i}}J_{\mathrm{sys}}, \tag{19}$$

This remains valid with any fixed or cross-fitted predictor of $(H,A^{(-i)})$ in place of $G^{-i}_{\rm route}$. In particular, the plug-in signal $G-\sum_{j\ne i}p^{-i}_j\hat\mu_j$ is gradient-correct, but it is not unbiased for $\Delta^{\rm rem}_i$.

**Doubly robust (DR) estimator.**

$$\widehat{g}_{j}=\widehat{\mu}_{j}+\frac{\mathbf{1}_{\{I=j\}}}{p_{j}}\left(G-\widehat{\mu}_{j}\right),\qquad\widehat{\Delta}_{i}^{\mathrm{rem}}=\sum_{j=1}^{K}p_{j}\widehat{g}_{j}-\sum_{j\neq i}p_{j}^{-i}\widehat{g}_{j}. \tag{20}$$

- **Corollary 3.** Under (18) and $p_j\ge p_{\min}>0$, with known $p_j$ and $p^{-i}_j$, $\widehat\Delta^{\rm rem}_i$ is conditionally unbiased for $\Delta^{\rm rem}_i$ for any fixed or cross-fitted $\hat\mu$.
- **Corollary 4.** If the router and a bounded $\hat\mu$ are fixed during the update, and the **exact** factual propensities are used without flooring or clipping, then $\mathbb{E}[\Psi_i\widehat\Delta^{\rm rem}_i]=\nabla_{\theta_i}J_{\rm sys}$ and (13) applies with $\beta=\sum_{j\ne i}p^{-i}_jg_j$. App. C.12 shows that a floored denominator $\max\{p_j,c\}$ breaks this.
- Centered representation (App. E), with $w_{ij}=p_j-\mathbf 1_{\{j\ne i\}}p^{-i}_j$:

$$\widehat{\Delta}_{i}^{\mathrm{rem}}-\Delta_{i}^{\mathrm{rem}}=\sum_{j=1}^{K}w_{ij}\frac{\mathbf{1}_{\{I=j\}}}{p_{j}}\left(G-g_{j}\right)+\sum_{j=1}^{K}w_{ij}\left(1-\frac{\mathbf{1}_{\{I=j\}}}{p_{j}}\right)\left(\widehat{\mu}_{j}-g_{j}\right).$$

**Hybrid signal (H).** It keeps the propensity-cancelled control variate and drops the $p^{-i}_j/p_j$ ratio:

$$X_{i}^{\mathrm{H}}=G-\widehat{\mu}_{I}+\sum_{j=1}^{K}p_{j}\widehat{\mu}_{j}-\sum_{j\neq i}p_{j}^{-i}\,\widehat{\mu}_{j}^{-i}. \tag{21}$$

- **Corollary 5.** With router and outcome models fixed during the update, $\hat\mu_j$ bounded functions of $(H,A^{(1:K)})$, $\hat\mu^{-i}_j$ bounded functions of $(H,A^{(-i)})$, and exact $p_j$: $X^{\rm H}_i$ is gradient-correct, with $\beta=\sum_{j\ne i}p^{-i}_j\hat\mu^{-i}_j$ and $\mathbb E[\zeta^2\mid H,A^{(1:K)}]=\mathrm{Var}(G-\hat\mu_I\mid H,A^{(1:K)})$.
- Its bias for attribution is $\mathbb E[X^{\rm H}_i\mid H,A^{(1:K)}]=\Delta^{\rm rem}_i+\sum_{j\ne i}p^{-i}_j(g_j-\hat\mu^{-i}_j)$.

**Noise of DR vs H (App. F).**

$$\zeta^{\mathrm{DR}}=\frac{w_{iI}}{p_{I}}\,(G-\widehat{\mu}_{I})-\sum_{j}w_{ij}\,(g_{j}-\widehat{\mu}_{j}),\qquad\frac{w_{iI}}{p_{I}}=1-\mathbf{1}_{\{I\neq i\}}\frac{p_{I}^{-i}}{p_{I}},$$

and $\zeta^{\rm H}=(G-\hat\mu_I)-\sum_jp_j(g_j-\hat\mu_j)$. As the router concentrates on $i$, DR's noise approaches $\frac{K}{\epsilon}\sum_{j\ne i}(p^{-i}_j)^2(R^{(j)}-\hat\mu_j)^2$, while H's stays below $e^2$, where $e:=\max_j|R^{(j)}-\hat\mu_j|$.

**The family between H and DR (App. F; prediction C6).**

$$X_{s,\lambda}=X_s-\lambda C_s,\qquad C_s=\sum_{j\ne i}p^{-i}_{s,j}\frac{\mathbf 1_{\{I_s=j\}}}{p_{s,j}}(G_s-\hat\mu^{-i}_{s,j}).$$

$X_s$ is the H signal. Every $X_{s,\lambda}$ is gradient-correct. At $\lambda=1$ the conditional mean is $\Delta^{\rm rem}_i$. If $\hat\mu_j=\hat\mu^{-i}_j$, then $X_1=\widehat\Delta^{\rm rem}_i$.

### 1.8 The m-slate centred update (App. F; Algorithm 1)

There are $m$ slates and slate $s$ holds one completion of every agent. Given $(H,\mathcal A)$, the pairs $(I_s,G_s)$ are independent across slates. For agent $i$:

$$u=\frac{1}{m}\sum_{s=1}^{m}\Psi_{s}\Bigl(X_{s}-\frac{1}{m-1}\sum_{t\neq s}X_{t}\Bigr)=\frac{1}{m}\sum_{s=1}^{m}\widetilde{\Psi}_{s}X_{s},\qquad\widetilde{\Psi}_{s}:=\Psi_{s}-\frac{1}{m-1}\sum_{t\neq s}\Psi_{t}, \tag{26}$$

$$\mathbb{E}\left[X_{s}\mid H,\mathcal{A}\right]=\bar{g}_{s}-\beta_{s},\qquad\beta_{s}\text{ a function of }(H,\mathcal{A}^{(-i)}). \tag{27}$$

**Proposition 8.**
- (i) $\mathbb E[u]=\nabla_{\theta_i}J_{\rm sys}$.
- (ii) If the $\zeta_s$ are conditionally uncorrelated across slates, then

$$\mathbb{E}\left\lVert u\right\rVert^{2}=\mathbb{E}\,\Bigl\lVert\frac{1}{m}\sum_{s}\widetilde{\Psi}_{s}(\bar{g}_{s}-\beta_{s})\Bigr\rVert^{2}+\frac{1}{m^{2}}\sum_{s}\mathbb{E}\left[\widetilde{\omega}_{s}\,\mathbb{E}\left[\zeta_{s}^{2}\mid H,\mathcal{A}\right]\right]. \tag{28}$$

- (iii) Proposition 4(iii) holds per completion.

**Remark 3.** (27) must exclude agent $i$'s completions on *all* slates from $\beta_s$. If $\beta_t$ reads $A^{(i)}_s$ ($s\ne t$), the centred update has bias $\frac{1}{m(m-1)}\sum_{s\ne t}\mathbb E[\Psi_s\beta_t]$. Over 40 small routed systems this bias has median 17% of $\lVert\nabla J\rVert$, is zero in 3, and reaches at most 2.1×. A term with conditional mean zero given $(H,\mathcal A)$, such as the control variate in (21), may read every completion.

### 1.9 Optimal allocation of exact counterfactual evaluations (App. B, C.13)

An exact evaluation returns $Y_{i\mid S}$ (mean $\Delta_{i\mid S}$, variance $\sigma^2_{i\mid S}$, cost $c_{i\mid S}$), run with probability $p_{i\mid S}$. The corrected estimate $\widetilde\Delta=\widehat\Delta+\frac{Z}{p}(Y-\widehat\Delta)$ is unbiased with MSE $(\sigma^2+\eta^2)/p-\eta^2$, where $\eta:=\widehat\Delta-\Delta$ and $a_i:=\lVert\Psi_i\rVert$.

**Theorem 2 (oracle).**

$$p_{i\mid S}^{\star}=\min\left\{1,\;\lambda\,\frac{a_{i}\sqrt{\sigma_{i\mid S}^{2}+\eta_{i\mid S}^{2}}}{\sqrt{c_{i\mid S}}}\right\},\qquad\text{with $\lambda$ set by the budget.} \tag{22}$$

**Theorem 3 (matching lower bound).**

$$\mathcal{R}(p)\geq\sum_{(i,S)\in\mathcal{A}}a_{i}^{2}\sigma_{i\mid S}^{2}+\frac{\left(\sum_{(i,S)\in\mathcal{U}}a_{i}\sqrt{\sigma_{i\mid S}^{2}+\eta_{i\mid S}^{2}}\sqrt{c_{i\mid S}}\right)^{2}}{C_{\mathcal{U}}}-\sum_{(i,S)\in\mathcal{U}}a_{i}^{2}\eta_{i\mid S}^{2}, \tag{24}$$

with $\lambda=C_{\mathcal U}/\sum_{\mathcal U}a_i\sqrt{\sigma^2+\eta^2}\sqrt c$.

### 1.10 Operational signal catalogue

The routed layer has K agents and m = 4 slates. The table gives every signal that appears in any table, for agent $i$ on slate $s$. Write $\hat\mu$ for the outcome model and $p, p^{-i}$ for the slate's propensities.

| Name in paper | Formula (per slate) | Outcome model(s) | Used in |
|---|---|---|---|
| SR (shared reward) | $X=G$ | – | all |
| W (winner-take-all) | $X=\mathbf 1_{\{I=i\}}G$ | – | T2, T3, T6–T9, T12, T17, T18 |
| Plug-in removal (learned) | $G-\sum_{j\ne i}p^{-i}_j\hat\mu_j$ | learned $\hat\mu_j$ (router sigmoid). It reads only candidate j, so $\hat\mu^{-i}_j=\hat\mu_j$. | T8, T9 |
| Plug-in removal (baseline only), agreement | $G-\sum_{j\ne i}p^{-i}_j\hat\mu^{-i}_j$ | $\hat\mu^{-i}_j$ = agreement share computed **without agent i's completions** (pool = the other 7 completions) | T8–T10 |
| Plug-in removal, oracle (∗) | $G-\sum_{j\ne i}p^{-i}_jR^{(j)}$ | true grades | T8, T9 |
| PL / PLo (toy) | same as plug-in | noisy / true reward | T6, T7, F2 |
| Control variate only (CV) | $G-\hat\mu_I+\sum_jp_j\hat\mu_j$ | $\hat\mu_j$ = agreement share among the prompt's other **11** completions | T8–T10, C3, C4 |
| Hybrid, learned | eq. (21) | learned $\hat\mu$ in both terms | T8, T9, C4 |
| **H** (hybrid, agreement) | eq. (21) | $\hat\mu_j$: share of the other 11 completions with candidate j's final answer. $\hat\mu^{-i}_j$: the same share without agent i's completions (7). $\hat\mu_j=0$ if j has no parseable answer. | T2, T8–T11, T13, T18 |
| **DR** (DR removal, "submitted") | eq. (20) | learned $\hat\mu$ (router sigmoid) | T2, T8–T12, T15, F3, F4 |
| **DR-agree** (DR removal, agreement), K=3 | eq. (20) | for agent i's signal on slate g: $\hat\mu_j$ = fraction of the prompt's 12 completions **other than candidate j and agent i's slate-g completion** whose final answer equals candidate j's (pool 11 if j = i, 10 otherwise) | T8, T9, T12, T15, F3, F4 |
| DR-agree, nine agents | $\frac{\widehat{\mu}_{i}}{9}-\sum_{j\neq i}\frac{\widehat{\mu}_{j}}{72}+\mathbf{1}_{\{I=i\}}\bigl(G-\widehat{\mu}_{i}\bigr)-\frac{1}{8}\,\mathbf{1}_{\{I\neq i\}}\bigl(G-\widehat{\mu}_{I}\bigr)$ (eq. (20) with $p_j=1/9$, $p^{-i}_j=1/8$; verified algebraically) | $\hat\mu_j$ = share of the prompt's other answers (**34 or 35**) with answer j's final number; 0 if none | T3, T17, T18 |
| DRo (exact removal contribution, ∗) | $\sum_jp_jR^{(j)}-\sum_{j\ne i}p^{-i}_jR^{(j)}$ (DR with logged grades as $\hat\mu$) | oracle: grades of all candidates, graded offline | T2, T6–T10, T15, T18, F2, F3 |
| Expected reward (∗) $=\overline{\rm SR}$ | $\sum_jp_jR^{(j)}$ (SR without router noise) | oracle | T8, T9, T15 |
| $\overline{\rm PL}$ | plug-in oracle without router noise: $\sum_jp_jR^{(j)}-\sum_{j\ne i}p^{-i}_jR^{(j)}$? **unspecified, see §8** | oracle | T15 |
| DR, constant $\hat\mu$ (toy) | eq. (20) with $\hat\mu\equiv 1/2$ (inferred: the λ = 1 end of the shrinkage curve coincides with the "const. μ̂" marker, 1.49 = Table 6) | constant | T6, T7, F2 |
| DR, shrinkage (toy, Fig. 2) | eq. (20) with $\hat\mu=(1-\lambda)R+\lambda/2$, $\lambda\in\{0,0.2,0.4,0.6,0.8,1\}$ (errors $\lambda^2/4$ = 0, .01, .04, .09, .16, .25 match the plot) | – | F2 |
| DR, Gaussian noise (toy) | $\hat\mu=\mathrm{clip}_{[0,1]}(R+\sigma Z)$, Z a fixed draw per (history, agent, action). σ ≤ 0.6 gives 13 points (consistent with σ = 0, 0.05, …, 0.6), plus σ ∈ {0.8, 1, 1.5, 2, 3}. The default noisy model is σ = 0.3, with MSE 0.048. | – | T6, T7, F2 |
| RL / RLo (retention leave-one-out) | $G-q^{\rm ret}(N\setminus\{i\})$, with $q^{\rm ret}$ built from the noisy / true outcome model. **Estimator unspecified for GSM8K (§8).** | noisy / oracle | T6, F2, P2 |
| $X_\lambda$ | $X^{\rm H}-\lambda C$ (§1.7), λ ∈ {0.1, 1} | H's models | C6 |
| Best baseline | $G-B^\star$ | – | T1 only |

### 1.11 Update forms (§7, App. G, App. J)

**Algorithm 1 (one training step in a routed layer), as printed:**
0. Require: prompt $H$; agents $\pi_{\theta_i}$, one LoRA adapter each; router $p$ and outcome model $\hat\mu$, fixed during the step.
1. Each agent $i$ writes $m$ answers $A^{(i)}_s\sim\pi_{\theta_i}(\cdot\mid H)$ with scores $\Psi_{i,s}$. Slate $s$ holds answer $s$ of every agent.
2. On each slate $s$ the router draws $I_s\sim p_s$ by (3) and deploys $A^{(I_s)}_s$.
3. Only deployed answers are graded: $G_s=1$ if the final number is correct, else 0.
4. Each agent $i$ gets a signal $X_{i,s}$ per slate from $G_s,I_s,p_s$ (and, for DR and H, from $\hat\mu$ and $p^{-i}_s$).
5. Centre each signal by the mean of its other $m-1$: $u_{i}=\frac{1}{m}\sum_{s}\Psi_{i,s}\bigl(X_{i,s}-\frac{1}{m-1}\sum_{t\neq s}X_{i,t}\bigr)$ (26).
6. Each agent takes one AdamW ascent step along $u_i$ on its own adapter, with no standardization and no clipping.

**Form (a), "plain" / "RLOO form": used for Table 11 training, the nine-agent training, all κ measurements and the toy form (a).**
- Loss for agent $i$ on one prompt: $-\frac{1}{m}\sum_{s}a_{s}\log\pi_{\theta_{i}}(A_{s}^{(i)}\mid H)$, with $a_{s}=X_{s}-\frac{1}{m-1}\sum_{t\neq s}X_{t}$ and $\log\pi$ the **sequence-sum** log-probability.
- No standardization, no token normalisation, no gradient-norm clipping, no length term.
- AdamW (β = 0.9, 0.999; no weight decay), one step per update. In the nine-agent study a step is taken even when all four advantages are zero.

**Form (b), "GRPO form": used for the first-study training (Table 12, Fig. 4).**
- $\mathrm{Adv}_{i,g}=(X_{i,g}-\overline{X}_{i})/\max\{\operatorname{sd}(X_{i,1:m}),10^{-6}\}$, with the sample standard deviation.
- The loss sums token log-probabilities of the group's $m$ completions weighted by the advantages, divided by the group's total token count.
- The PPO clip (0.2) is inactive because of one gradient step per fresh rollout (ratio ≡ 1).
- Plus, with coefficient 0.02, the mean sampled-token log-probability (expected gradient $0.02\,\nabla_\theta\mathbb E[1/T]$, a weak length term).
- AdamW 1e-5, no weight decay, per-agent gradient-norm clip 1.0.

**Score of the sampling distribution.** Token log-probabilities are those of the *sampling* distribution: temperature-scaled logits restricted to the top-p nucleus, $\log\pi(a_t)=z_{a_t}/T-\log\sum_{v\in\mathcal N_t}e^{z_v/T}$. The output layer runs in fp32, for sampling and for scoring. The loss mask includes EOS.
- Design cells and first study: nucleus recomputed at rescoring.
- Confirmation cells and all later training: the nucleus recorded at generation time (token set and scaled logits). The measured score is *centred*: each token's exact expectation under the recorded generation-time distribution is subtracted. Training uses the uncentred score on the recorded set.

**Measured quantity κ(X)** = Σ over prompts, agents and cells of $\mathbb E_I\lVert u_X\rVert^2$, divided by the same sum for SR. It is exact over the router's $3^4$ draws per prompt in the confirmation cells and in Table 8. Tables 14 and 15 and Figure 3 instead use the logged router draw and the trCov ratio. "Form (b)" measurements apply GRPO standardization to the same rollouts.

---

## 2. Every table and figure: what it measures, the reported grid, and its setting

Conventions:
- "∗" marks oracle diagnostics (graded offline, not usable signals).
- "†" is the paper's own marker. Bold cells are the paper's bold.
- Brackets are 95% intervals as printed.
- No cell in any table is unreadable. All grids were transcribed from the HTML and checked number-by-number against the PDF text.
- Figure values are geometric read-outs (≈).

The experiments form five studies. Each table belongs to one of them.

| Study | Tables / figures | Policies / runs |
|---|---|---|
| S0 Analytic + toy | T0, T1 (as tests), T6, T7, Fig. 2, Remark 3 | CPU only |
| S1 First study, "design cells" | T5, T8, T12, T14, T15, T16, Fig. 3, Fig. 4 | 3 SR GRPO-form policies (seeds 1–3), 150 updates. Agents 2 and 3 had **bf16 adapters (bug)**. Checkpoints 25, 88 and 150. Plus GRPO training runs of DR (3), DR-agree (3) and W (2 finished). |
| S2 Confirmation study | T2, T4, T9, T10, T13 (C1–C11), C10/SVAMP | 3 new policies (seeds 4–6; SR assumed, U9), fp32 adapters, recorded nucleus. Checkpoints 25 and 150 on 3 prompt lists, giving 18 cells. |
| S3 Three-agent plain-update training | T11, T13 (T1–T4) | 7 seeds (11–16, 18) × {SR, H, DR}, 500 updates after a 25-update warm-up, lr 1e-5 |
| S4 Nine-agent teams (pre-registered, PREDICTIONS_3.md) | T3, T17, T18 | 21 teams × 500 updates, 5 learning rates, uniform router |

### Figure 1 (schematic)

Caption: "Agents act in layers, conditionally independently given the history $H_\ell$; the mechanism $M$ deploys one output $Y$, which alone is rewarded. Each agent receives a training signal $X_i$ (dashed): $X_i=G$ under shared reward, $X_i=\alpha_iG$ under an allocation rule."

- Content: two layers (agents $\pi_{\theta_1..\theta_{K_1}}$, then $\pi_{\theta_1..\theta_{K_2}}$), histories $H_1\to H_2\to H_3$, then $M$, $\xi$, $Y$, $G$, and dashed $X_i$ arrows back to the agents.
- No numbers. To reproduce, redraw it. There is nothing to align.

### T0: inline example table in §3.1 (unnumbered)

Two routed agents; the router deploys agent 1's answer w.p. 0.8, agent 2's w.p. 0.2. Rewards are in {0,1}.

| (R^(1), R^(2)) | shared reward (mean) | winner-take-all pays agent 1 | agent 1's contribution | displaced return |
|---|---|---|---|---|
| (1, 1) | 1.0 | 0.8 | 0 | 0.8 |
| (1, 0) | 0.8 | 0.8 | 0.8 | 0 |
| (0, 1) | 0.2 | 0 | −0.8 | 0.8 |

Measures the identity "W pays = contribution + displaced return" in every row. Columns:
- shared reward (mean) = $0.8R^{(1)}+0.2R^{(2)}$
- W pays agent 1 = $0.8R^{(1)}$
- agent 1's contribution = $\Delta^{\rm rem}_1=0.8(R^{(1)}-R^{(2)})$
- displaced return = $0.8R^{(2)}$

Reproduce analytically: 0 GPU.

### Table 1: Training signals for agent i in a routed layer

Caption: "Training signals for agent $i$ in a routed layer. Gradient-correct signals differ only in $\beta$ and $\zeta$ (Proposition 4(iii)); $\nu=G-\bar g$ is router noise; $\zeta^{\rm DR}$: Appendix F. Abbreviations mark the signals of Section 7; DR-agree is DR with the agreement model of Section 7.1."

| Signal | X_i | Gradient-correct | Baseline β; noise ζ in (13) |
|---|---|---|---|
| Winner-take-all (W) | $\mathbf{1}_{\{I=i\}}G$ | no (Thm. 1) | not covered (biased) |
| Shared reward (SR) | $G$ | yes | $0$; $\nu$ |
| Shared, prompt baseline | $G-B(H)$ | yes (Lem. 1) | $B(H)$; $\nu$ |
| Retention residual | $G-\hat{q}(S)$ | yes (Prop. 5) | $\hat{q}(S)$; $\nu$ |
| Critic difference | $\hat{q}(S\cup\{i\})-\hat{q}(S)$ | not guaranteed | – |
| Retention leave-one-out | $G-q^{\mathrm{ret}}(N\setminus\{i\})$ | yes (Cor. 1) | $q^{\mathrm{ret}}(N\setminus\{i\})$; $\nu$ |
| Plug-in removal | $G-\sum_{j\neq i}p_{j}^{-i}\widehat{\mu}_{j}^{-i}$ | yes (Cor. 2) | $\sum_{j\neq i}p_{j}^{-i}\widehat{\mu}_{j}^{-i}$; $\nu$ |
| DR removal (DR, DR-agree) | $\widehat{\Delta}_{i}^{\mathrm{rem}}$, eq. (20) | yes (Cor. 4) | $\sum_{j\neq i}p_{j}^{-i}g_{j}$; $\zeta^{\mathrm{DR}}$, with $p_{j}^{-i}/p_{j}$ |
| Hybrid (H) | $X_{i}^{\mathrm{H}}$, eq. (21) | yes (Cor. 5) | $\sum_{j\neq i}p_{j}^{-i}\widehat{\mu}_{j}^{-i}$; $\nu-(\widehat{\mu}_{I}-\sum_{j}p_{j}\widehat{\mu}_{j})$ |
| Best baseline | $G-B^{\star}$ | yes (Prop. 4) | $B^{\star}$; $\nu$ |

- Measures: nothing empirical. It is a classification.
- Reproduction: turn it into exact unit tests on the toy system. Relative bias $\lVert\mathbb E u-\nabla J\rVert/\lVert\nabla J\rVert$ should be 0 (machine precision) for every "yes" row and > 0 for W. For the critic difference, exhibit an instance with nonzero bias.

### Table 2: κ(X), confirmation cells (main text)

Caption: "Gradient noise relative to shared reward, $\kappa(X)$; below 1 is quieter (95% intervals over prompts). ∗Exact contribution, graded offline; not a usable signal. All signals: Table 9."

| Signal | update 25 | update 150 |
|---|---|---|
| W (biased) | 0.59 [0.56, 0.63] | 0.60 [0.56, 0.64] |
| **H** | **0.66** [0.63, 0.70] | **0.80** [0.76, 0.83] |
| DR | 1.90 [1.75, 2.07] | 15.4 [13.7, 17.4] |
| DRo∗ | 0.26 [0.25, 0.27] | 0.48 [0.45, 0.51] |

- **Measures:** $\kappa(X)$, defined in §1.11 (pooled ratio of mean squared centred updates, form (a)). Exact over the router's $3^4$ draws. Centred score.
- **Setting (S2):**
  - Llama-3.2-3B-Instruct, three agents, one LoRA each, learned router.
  - Three policies (seeds 4–6), trained with the App. G recipe (GRPO form, 150 updates) with two changes: fp32 adapters, and scoring on the recorded nucleus. The training signal is not restated; SR is assumed (U9).
  - Checkpoints u = 25 (router just warmed up, adapters untouched) and u = 150.
  - Three prompt lists of 256 GSM8K *training* problems. Most literal reading: lists B, C, D. See §8.
  - Each cell is 256 prompts × 3 agents × 4 completions. 18 cells in total.
- **Rows:**
  - W = $\mathbf 1\{I=i\}G$.
  - H = eq. (21) with agreement models (11 / 7 completions).
  - DR = eq. (20) with the router's learned $\hat\mu$.
  - DRo = exact removal contribution from offline grades.
- Interval: "95% intervals over prompts". Bootstrap details are unspecified; see §8.
- Identical to rows of Table 9.

### Table 3: Nine-agent teams (main text)

Caption: "Nine-agent teams: mean accuracy gain over the untrained agent, and collapsed copies (gain < −0.05). Bold: best at that rate. Top three rates: the pre-registered test. †Rate used with three agents."

| Rate | Teams | Mean gain SR | Mean gain W | Mean gain DR-agree | Collapsed SR | Collapsed W | Collapsed DR-agree |
|---|---|---|---|---|---|---|---|
| 5·10^−6 | 5 | +0.003 | +0.021 | **+0.046** | 0/10 | 0/10 | 0/10 |
| 10^−5 † | 5 | +0.028 | **+0.065** | +0.049 | 0/10 | 0/10 | 0/10 |
| 2·10^−5 | 5 | −0.117 | +0.024 | **+0.083** | 4/10 | 1/10 | 0/10 |
| 4·10^−5 | 3 | −0.452 | −0.109 | **−0.075** | 6/6 | 3/6 | 3/6 |
| 8·10^−5 | 3 | −0.584 | −0.560 | **−0.497** | 6/6 | 6/6 | 5/6 |

- **Measures:** greedy accuracy of a copy on the 1,319 GSM8K test problems after update 500, minus the untrained accuracy for its role. Untrained accuracy is 809/1,319 for role 2 and 735/1,319 for role 3. The mean is over the copies at that rate. Collapsed means gain < −0.05. Denominators: 10 = 5 teams × 2 roles; 6 = 3 teams × 2 roles.
- **Setting (S4, App. J):**
  - Team: seats 1–3 are role 1, untrained, answering from a fixed pool of 12 pre-generated answers per training problem, drawn without replacement. Seats 4–6 are three bit-identical copies of role 2; seats 7–9 are three copies of role 3.
  - Signals SR, W and DR-agree are assigned to the copies of a role by a committed random permutation.
  - Uniform router: $p_j=1/9$, and $1/8$ after removal.
  - m = 4. Form (a) with sequence-sum log-probability. AdamW (0.9, 0.999), no weight decay, 500 updates of one prompt each. No checkpoint selection.
  - 21 teams: 5 each at 5·10⁻⁶, 10⁻⁵, 2·10⁻⁵ (the test) and 3 each at 4·10⁻⁵, 8·10⁻⁵.
- **Pre-registered (PREDICTIONS_3.md):**
  - H1 DR-agree > SR: **held**, 24/30 positive, mean +0.088, p = 7.5·10⁻⁵.
  - H2 DR-agree > W: **failed**, 21/30, mean +0.023, p = 0.071.
  - H3 W > SR: not tested, because of the fixed order.
  - Futility check after 6 teams (continue if T > 0): T = 12.2.
  - Sensitivity, all 5 rates: p = 1.3·10⁻⁶.
- **Test statistic:**
  - $T=\sum_b d_b/s_b$ over 30 blocks (team × role at the three test rates). $d_b$ = DR-agree gain − SR gain. $s_b$ = SD of all gains in the block's rate and role.
  - One-sided exact p = share of the $2^{30}$ sign patterns with $\sum_b e_bd_b/s_b\ge T$.

### Table 4: Optimal allocation of exact evaluations on logged slates (App. G)

Caption: "Allocating exact evaluations on logged slates: risk relative to uniform allocation at the same budget $B$ (expected share of slates evaluated), pooled over the confirmation cells. Oracle: (22) with the true errors. Leverage: allocation by $\sum_ia^2_{i,s}$, no evaluation used. Feasible: two-stage rule with a uniform pilot and a proxy fitted on it; “pilot, no feature”: the same without the correction feature."

| Estimate | B=0.10 oracle | B=0.10 feasible | B=0.25 oracle | B=0.25 leverage | B=0.25 pilot, no feature | B=0.25 feasible | B=0.50 oracle | B=0.50 feasible |
|---|---|---|---|---|---|---|---|---|
| DR (learned model) | 0.07 | 0.50 | 0.05 | 0.90 | 1.00 | 0.24 | 0.02 | 0.12 |
| DR (agreement model) | 0.03 | 0.32 | 0.01 | 0.74 | 0.84 | 0.17 | 0.00 | 0.07 |
| Plug-in (learned model) | 0.48 | 0.75 | 0.38 | 0.67 | 0.82 | 0.65 | 0.18 | 0.43 |
| Plug-in (agreement model) | 0.38 | 0.66 | 0.27 | 0.71 | 0.86 | 0.55 | 0.09 | 0.36 |

- **Setting:**
  - Offline, on the 18 confirmation cells: N = 1,024 slates per cell, 18,432 slates in total.
  - Evaluating a slate grades its 2 unselected candidates and returns the exact removal contribution of all 3 agents. So $\sigma^2=0$, the cost is equal per slate, and the slate weight is $w_s=\sum_ia^2_{i,s}\eta^2_{i,s}$.
  - $\eta$ = error of the learned signal (DR or plug-in, learned or agreement $\hat\mu$) against exact removal. $a_{i,s}$ = norm of agent $i$'s centred score on slate s.
  - Risk is $\sum_sw_s(1/p_s-1)$ under $\sum_sp_s=BN$.
- **Feasible rule:**
  - A uniform pilot spends 1/5 of the budget.
  - Per agent, regress $\eta^2$ on the "squared propensity correction" (observable without grading).
  - The rest of the budget follows (22) with the fitted proxy, with a floor of 0.2B.
- Intervals resample prompts, one resample per prompt list. Run once.
- **Pre-registered (3, all held):**
  - feasible < uniform;
  - feasible recovers ≥ ½ of the oracle's reduction (got 0.80 [0.72, 0.85]);
  - the oracle ratio is smaller for DR than for plug-in (0.05 vs 0.38).

### Table 5: Length calibration (App. G)

Caption: "Length calibration, agent 1/2/3. Greedy: first 256 test problems; sampled: 128 training problems, m = 4. †Selected configuration."

| Prompts | L | Greedy accuracy at cap L (a1/a2/a3) | Sampled truncation (a1/a2/a3) | Answer parsed, finished (a1/a2/a3) |
|---|---|---|---|---|
| v1 | 96 | 0.438/0.164/0.273 | 0.037/0.393/0.127 | 0.996/0.633/1.000 |
| v1 | 128 | 0.465/0.285/0.324 | 0.012/0.211/0.064 | 0.996/0.726/1.000 |
| v1 | 160 | 0.465/0.355/0.344 | 0.002/0.105/0.039 | 0.996/0.761/1.000 |
| v1 | 256 | 0.465/0.422/0.359 | 0.000/0.008/0.010 | 0.996/0.796/1.000 |
| v1 | 512 | 0.465/0.426/0.363 | 0.000/0.000/0.004 | 0.996/0.801/1.000 |
| v2 | 96 | 0.410/0.211/0.129 | 0.146/0.572/0.020 | 0.935/0.966/1.000 |
| v2 | 128 | 0.469/0.379/0.129 | 0.082/0.357/0.008 | 0.941/0.979/1.000 |
| v2 | 160 | 0.496/0.504/0.129 | 0.035/0.186/0.000 | 0.944/0.985/1.000 |
| v2 | 256 | 0.504/0.609/0.129 | 0.002/0.025/0.000 | 0.945/0.988/1.000 |
| v2 | 512 | 0.504/0.629/0.129 | 0.000/0.006/0.000 | 0.945/0.988/1.000 |
| v3 | 96 | 0.531/0.605/0.555 | 0.016/0.055/0.045 | 1.000/0.987/1.000 |
| v3 | 128 † | 0.531/0.633/0.562 | 0.006/0.020/0.018 | 1.000/0.988/1.000 |
| v3 | 160 | 0.531/0.641/0.562 | 0.004/0.004/0.012 | 1.000/0.988/1.000 |
| v3 | 256 | 0.531/0.645/0.562 | 0.002/0.002/0.004 | 1.000/0.988/1.000 |
| v3 | 512 | 0.531/0.645/0.562 | 0.002/0.002/0.002 | 1.000/0.988/1.000 |

- **Setting:**
  - Base model with no adapters, three prompt sets v1–v3.
  - Greedy generation with a 512-token cap on the first 256 GSM8K test problems.
  - Sampled generation (training temperatures and top-p, m = 4) on 128 training problems.
  - Statistics at smaller caps L are derived from the 512-cap generations as prefixes.
  - Calibration used the **bf16** output head. With the fp32 head the frozen agent-1 accuracy is 0.516 on the same 256 problems and 0.513 on all 1,319.
- **Rule (fixed in advance):** take the smallest L at which, for every agent:
  - sampled truncation ≤ 5%,
  - answer parses in ≥ 95% of finished completions,
  - capped greedy accuracy ≥ 0.30 and within 0.05 of uncapped.
  - Result: v3, L = 128.
- **Sanity override, recorded before data:** the rule requires uncapped accuracy ≥ 0.55 for agents 1 and 2. It failed for agent 1 (0.531) and was overridden.
- **Reproduction caveat:** v1, v2 and v3 prompt texts are not published. We can only rebuild a "v3-like" prompt set. Rows v1/v2 cannot be matched, and v3 is matched only approximately.

### Table 6: Toy system (App. H)

Caption: "Toy system: mean and [min, max] over eight instances. Relative bias is $\lVert\mathbb Eu-\nabla J\rVert/\lVert\nabla J\rVert$."

| Signal | rel. bias (a) | var/SR (a) | SNR (a) | var/SR (b) | SNR (b) |
|---|---|---|---|---|---|
| SR | 0 [0, 0] | 1.00 [1.00, 1.00] | 0.026 [0.012, 0.046] | 1.00 [1.00, 1.00] | 0.026 [0.012, 0.046] |
| W | 0.79 [0.32, 1.54] | 1.06 [0.62, 1.90] | 0.054 [0.031, 0.103] | 1.05 [0.63, 1.83] | 0.054 [0.031, 0.104] |
| PL | 0 [0, 0] | 0.93 [0.83, 1.01] | 0.028 [0.012, 0.055] | 1.69 [1.13, 2.76] | 0.019 [0.005, 0.047] |
| PLo | 0 [0, 0] | 0.91 [0.85, 0.96] | 0.029 [0.012, 0.054] | 1.41 [1.09, 1.74] | 0.022 [0.008, 0.047] |
| DR, noisy μ̂ | 0 [0, 0] | 0.47 [0.32, 0.80] | 0.061 [0.015, 0.120] | 2.32 [1.42, 3.97] | 0.067 [0.029, 0.122] |
| DR, constant μ̂ | 0 [0, 0] | 1.49 [0.66, 4.28] | 0.027 [0.003, 0.069] | 2.07 [1.33, 3.45] | 0.030 [0.014, 0.062] |
| DRo | 0 [0, 0] | 0.29 [0.23, 0.35] | 0.090 [0.039, 0.156] | 2.26 [1.52, 3.14] | 0.087 [0.057, 0.144] |
| RL | 0 [0, 0] | 0.88 [0.83, 0.92] | 0.030 [0.013, 0.055] | 1.91 [1.19, 3.30] | 0.038 [0.024, 0.066] |
| RLo | 0 [0, 0] | 0.85 [0.80, 0.88] | 0.031 [0.014, 0.057] | 1.76 [1.20, 2.46] | 0.045 [0.028, 0.073] |

- **Setting:**
  - K = 3 agents, each a tabular softmax over 3 actions per history. 4–6 histories per instance, 8 instances.
  - Every (history, agent, action) has a fixed reward in {0,1} and a fixed router score.
  - Router (3) with τ = 0.7, ε = 0.03. m = 4 slates.
  - Form (a) = centred plain update (26), computed **exactly**: pairwise moments for one-slate signals, enumeration over slate multisets for RL.
  - Form (b) = GRPO-standardized, Monte Carlo with 10⁶ prompts per instance.
  - Noisy $\hat\mu$ = true reward + fixed Gaussian noise (sd 0.3), clipped to [0,1], giving MSE 0.048 on the deployed candidate. PL and RL use it.
  - With deterministic rewards, DR with the true $\hat\mu$ equals DRo.
- **SNR:** not defined in the paper. The printed values are consistent with $\mathrm{SNR}=\lVert\mathbb Eu\rVert^2/\operatorname{tr}\operatorname{Cov}(u)$, per instance: e.g., DRo $0.090/0.026=3.46\approx1/0.29$, and PL $0.028/0.026\approx1/0.93$. Adopt this definition.
- **Reproduction caveat:** the instance generator (reward probabilities, score distribution, history distribution, initial logits, seeds) is unspecified. Cell-level equality is not attainable, only distributional agreement (see §8). Rel. bias = 0 for unbiased signals is exact and must match.

### Figure 2: Toy system, outcome-model error and router sweeps (App. H)

Caption: "Toy system. Top: variance relative to SR against outcome-model error. Bottom: sweeps over τ and ε. In the figure, S is SR."

Top row (three panels; x = $\mathbb E[(\hat\mu_I-R_I)^2]$; y = ratio to S).
- Curves:
  - DR with Gaussian $\hat\mu$ noise, σ ≤ 0.6 (solid, 13 points)
  - noise extension σ ∈ {0.8, 1, 1.5, 2, 3} (dashed)
  - PL and RL with Gaussian noise
  - DR shrinkage $\hat\mu=(1-\lambda)R+\lambda/2$ (dotted)
  - "DR, min-max over instances" shaded band in (a)
  - a "const. $\hat\mu$" marker
- Panel (a) carries two vertical lines: "DR=S shrink: 0.148" and "DR=S noise: 0.220". These are the errors at which DR's variance equals SR's.

_Values ≈, read from the SVG vector geometry (tick-calibrated); not printed in the paper._

| Panel | Curve | Points ≈ (x = μ̂ error, y = ratio to S) |
|---|---|---|
| (a) RLOO form: trCov/trCov(S) | DR, Gaussian μ̂ noise σ≤0.6 (13 pts) | (0.000, 0.29); (0.001, 0.29); (0.005, 0.31); (0.012, 0.33); (0.022, 0.37); (0.034, 0.42); (0.048, 0.47); (0.066, 0.54); (0.083, 0.61); (0.103, 0.68); (0.120, 0.75); (0.138, 0.81); (0.155, 0.85) |
| (a) RLOO form: trCov/trCov(S) | DR, noise extension σ∈{0.8,1,1.5,2,3} | (0.217, 0.99); (0.268, 1.12); (0.345, 1.38); (0.383, 1.57); (0.422, 1.84) |
| (a) RLOO form: trCov/trCov(S) | PL, Gaussian μ̂ noise σ≤0.6 | (0.000, 0.91); (0.001, 0.90); (0.005, 0.90); (0.012, 0.90); (0.022, 0.90); (0.034, 0.91); (0.048, 0.93); (0.066, 0.95); (0.083, 0.97); (0.103, 1.00); (0.120, 1.02); (0.138, 1.04); (0.155, 1.06) |
| (a) RLOO form: trCov/trCov(S) | PL, noise extension | (0.217, 1.15); (0.268, 1.22); (0.345, 1.33); (0.383, 1.38); (0.422, 1.44) |
| (a) RLOO form: trCov/trCov(S) | RL, Gaussian μ̂ noise σ≤0.6 | (0.000, 0.85); (0.001, 0.85); (0.005, 0.85); (0.012, 0.86); (0.022, 0.86); (0.034, 0.87); (0.048, 0.88); (0.066, 0.90); (0.083, 0.91); (0.103, 0.93); (0.120, 0.94); (0.138, 0.96); (0.155, 0.97) |
| (a) RLOO form: trCov/trCov(S) | RL, noise extension | (0.217, 1.03); (0.268, 1.08); (0.345, 1.14); (0.383, 1.17); (0.422, 1.21) |
| (a) RLOO form: trCov/trCov(S) | DR, shrinkage μ̂=(1−λ)R+λ/2 | (0.000, 0.29); (0.010, 0.34); (0.040, 0.48); (0.090, 0.72); (0.160, 1.06); (0.250, 1.49) |
| (b) GRPO form: trCov/trCov(S) | DR, Gaussian μ̂ noise σ≤0.6 (13 pts) | (0.000, 2.26); (0.001, 2.43); (0.005, 2.41); (0.012, 2.38); (0.022, 2.36); (0.034, 2.34); (0.048, 2.32); (0.066, 2.30); (0.084, 2.29); (0.103, 2.28); (0.120, 2.27); (0.138, 2.26); (0.155, 2.25) |
| (b) GRPO form: trCov/trCov(S) | DR, noise extension σ∈{0.8,1,1.5,2,3} | (0.217, 2.22); (0.268, 2.20); (0.345, 2.17); (0.383, 2.16); (0.422, 2.15) |
| (b) GRPO form: trCov/trCov(S) | PL, Gaussian μ̂ noise σ≤0.6 | (0.000, 1.41); (0.001, 1.69); (0.005, 1.69); (0.012, 1.69); (0.022, 1.69); (0.034, 1.69); (0.048, 1.69); (0.066, 1.69); (0.084, 1.68); (0.103, 1.68); (0.120, 1.68); (0.138, 1.68); (0.155, 1.68) |
| (b) GRPO form: trCov/trCov(S) | PL, noise extension | (0.217, 1.67); (0.268, 1.67); (0.345, 1.67); (0.383, 1.66); (0.422, 1.65) |
| (b) GRPO form: trCov/trCov(S) | RL, Gaussian μ̂ noise σ≤0.6 | (0.000, 1.76); (0.001, 1.94); (0.005, 1.93); (0.012, 1.93); (0.022, 1.92); (0.034, 1.92); (0.048, 1.92); (0.066, 1.91); (0.084, 1.91); (0.103, 1.91); (0.120, 1.91); (0.138, 1.91); (0.155, 1.91) |
| (b) GRPO form: trCov/trCov(S) | RL, noise extension | (0.217, 1.90); (0.268, 1.90); (0.345, 1.90); (0.383, 1.90); (0.422, 1.89) |
| (b) GRPO form: trCov/trCov(S) | DR, shrinkage μ̂=(1−λ)R+λ/2 | (0.000, 2.26); (0.010, 2.30); (0.040, 2.19); (0.090, 2.16); (0.160, 2.14); (0.250, 2.07) |
| (c, printed '(b)') GRPO form: SNR/SNR(S) | DR, Gaussian μ̂ noise σ≤0.6 (13 pts) | (0.000, 3.63); (0.001, 3.31); (0.006, 3.20); (0.012, 3.08); (0.022, 2.95); (0.034, 2.82); (0.049, 2.69); (0.066, 2.56); (0.084, 2.44); (0.103, 2.34); (0.120, 2.26); (0.138, 2.19); (0.155, 2.12) |
| (c, printed '(b)') GRPO form: SNR/SNR(S) | DR, noise extension σ∈{0.8,1,1.5,2,3} | (0.217, 1.90); (0.268, 1.74); (0.345, 1.51); (0.383, 1.39); (0.422, 1.28) |
| (c, printed '(b)') GRPO form: SNR/SNR(S) | PL, Gaussian μ̂ noise σ≤0.6 | (0.000, 0.81); (0.001, 0.71); (0.006, 0.71); (0.012, 0.71); (0.022, 0.71); (0.034, 0.70); (0.049, 0.70); (0.066, 0.69); (0.084, 0.68); (0.103, 0.67); (0.120, 0.66); (0.138, 0.66); (0.155, 0.65) |
| (c, printed '(b)') GRPO form: SNR/SNR(S) | PL, noise extension | (0.217, 0.63); (0.268, 0.62); (0.345, 0.58); (0.383, 0.57); (0.422, 0.55) |
| (c, printed '(b)') GRPO form: SNR/SNR(S) | RL, Gaussian μ̂ noise σ≤0.6 | (0.000, 1.84); (0.001, 1.66); (0.006, 1.64); (0.012, 1.62); (0.022, 1.60); (0.034, 1.57); (0.049, 1.54); (0.066, 1.50); (0.084, 1.47); (0.103, 1.44); (0.120, 1.41); (0.138, 1.39); (0.155, 1.36) |
| (c, printed '(b)') GRPO form: SNR/SNR(S) | RL, noise extension | (0.217, 1.28); (0.268, 1.24); (0.345, 1.16); (0.383, 1.11); (0.422, 1.09) |
| (c, printed '(b)') GRPO form: SNR/SNR(S) | DR, shrinkage μ̂=(1−λ)R+λ/2 | (0.000, 3.63); (0.010, 2.84); (0.040, 2.13); (0.090, 1.59); (0.160, 1.35); (0.250, 1.14) |

Bottom row: 2 × 3 panels. Rows are the τ ∈ {0.3, 0.5, 0.7, 1} sweep (ε = 0.03) and the ε ∈ {0.01, 0.03, 0.1, 0.3} sweep (τ = 0.7). Columns are (a) RLOO trCov ratio, (b) GRPO trCov ratio, (c) GRPO SNR ratio. Log y-axis. Legend: S (reference), DR, DR_o, DR (const. $\hat\mu$), PL, PL_o, RL, RL_o, W.

Monte Carlo: 10⁵ prompts per instance in the sweeps. Consistency check: the τ = 0.7 / ε = 0.03 points equal Table 6 (DR 0.47, DRo 0.29, W 1.06, PL 0.93, RL 0.88, DR-const 1.49).

_Values ≈, read from the SVG vector geometry (tick-calibrated); not printed in the paper._

| Panel | Sweep | Curve | Values ≈ at the 4 sweep points |
|---|---|---|---|
| (a) RLOO trCov/trCov(S) | τ ∈ {0.3,0.5,0.7,1}, ε=0.03 | DR (noisy μ̂) | 1.80, 0.72, 0.47, 0.35 |
| (a) RLOO trCov/trCov(S) | τ ∈ {0.3,0.5,0.7,1}, ε=0.03 | DRo | 0.49, 0.36, 0.29, 0.23 |
| (a) RLOO trCov/trCov(S) | τ ∈ {0.3,0.5,0.7,1}, ε=0.03 | DR (const. μ̂) | 7.95, 2.86, 1.49, 0.93 |
| (a) RLOO trCov/trCov(S) | τ ∈ {0.3,0.5,0.7,1}, ε=0.03 | PL | 0.92, 0.92, 0.93, 0.94 |
| (a) RLOO trCov/trCov(S) | τ ∈ {0.3,0.5,0.7,1}, ε=0.03 | PLo | 0.88, 0.90, 0.91, 0.91 |
| (a) RLOO trCov/trCov(S) | τ ∈ {0.3,0.5,0.7,1}, ε=0.03 | RL | 0.84, 0.87, 0.88, 0.90 |
| (a) RLOO trCov/trCov(S) | τ ∈ {0.3,0.5,0.7,1}, ε=0.03 | RLo | 0.78, 0.82, 0.85, 0.87 |
| (a) RLOO trCov/trCov(S) | τ ∈ {0.3,0.5,0.7,1}, ε=0.03 | W | 1.41, 1.20, 1.06, 0.95 |
| (b) GRPO trCov/trCov(S) | τ ∈ {0.3,0.5,0.7,1}, ε=0.03 | DR (noisy μ̂) | 2.77, 2.49, 2.32, 2.15 |
| (b) GRPO trCov/trCov(S) | τ ∈ {0.3,0.5,0.7,1}, ε=0.03 | DRo | 2.58, 2.38, 2.26, 2.15 |
| (b) GRPO trCov/trCov(S) | τ ∈ {0.3,0.5,0.7,1}, ε=0.03 | DR (const. μ̂) | 2.61, 2.27, 2.06, 1.88 |
| (b) GRPO trCov/trCov(S) | τ ∈ {0.3,0.5,0.7,1}, ε=0.03 | PL | 2.01, 1.81, 1.68, 1.57 |
| (b) GRPO trCov/trCov(S) | τ ∈ {0.3,0.5,0.7,1}, ε=0.03 | PLo | 1.64, 1.50, 1.41, 1.33 |
| (b) GRPO trCov/trCov(S) | τ ∈ {0.3,0.5,0.7,1}, ε=0.03 | RL | 2.38, 2.08, 1.91, 1.76 |
| (b) GRPO trCov/trCov(S) | τ ∈ {0.3,0.5,0.7,1}, ε=0.03 | RLo | 2.12, 1.89, 1.76, 1.64 |
| (b) GRPO trCov/trCov(S) | τ ∈ {0.3,0.5,0.7,1}, ε=0.03 | W | 1.37, 1.18, 1.05, 0.94 |
| (c, printed '(b)') GRPO SNR/SNR(S) | τ ∈ {0.3,0.5,0.7,1}, ε=0.03 | DR (noisy μ̂) | 1.75, 2.24, 2.66, 3.07 |
| (c, printed '(b)') GRPO SNR/SNR(S) | τ ∈ {0.3,0.5,0.7,1}, ε=0.03 | DRo | 2.27, 3.01, 3.60, 4.15 |
| (c, printed '(b)') GRPO SNR/SNR(S) | τ ∈ {0.3,0.5,0.7,1}, ε=0.03 | DR (const. μ̂) | 1.08, 1.10, 1.14, 1.23 |
| (c, printed '(b)') GRPO SNR/SNR(S) | τ ∈ {0.3,0.5,0.7,1}, ε=0.03 | PL | 0.63, 0.67, 0.70, 0.72 |
| (c, printed '(b)') GRPO SNR/SNR(S) | τ ∈ {0.3,0.5,0.7,1}, ε=0.03 | PLo | 0.73, 0.78, 0.81, 0.84 |
| (c, printed '(b)') GRPO SNR/SNR(S) | τ ∈ {0.3,0.5,0.7,1}, ε=0.03 | RL | 1.21, 1.39, 1.52, 1.63 |
| (c, printed '(b)') GRPO SNR/SNR(S) | τ ∈ {0.3,0.5,0.7,1}, ε=0.03 | RLo | 1.35, 1.63, 1.82, 1.99 |
| (c, printed '(b)') GRPO SNR/SNR(S) | τ ∈ {0.3,0.5,0.7,1}, ε=0.03 | W | 1.98, 2.10, 2.12, 2.07 |
| (a) RLOO trCov/trCov(S) | ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 | DR (noisy μ̂) | 0.49, 0.47, 0.42, 0.33 |
| (a) RLOO trCov/trCov(S) | ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 | DRo | 0.30, 0.29, 0.27, 0.22 |
| (a) RLOO trCov/trCov(S) | ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 | DR (const. μ̂) | 1.70, 1.49, 1.16, 0.83 |
| (a) RLOO trCov/trCov(S) | ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 | PL | 0.93, 0.93, 0.93, 0.94 |
| (a) RLOO trCov/trCov(S) | ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 | PLo | 0.91, 0.91, 0.91, 0.92 |
| (a) RLOO trCov/trCov(S) | ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 | RL | 0.88, 0.88, 0.89, 0.90 |
| (a) RLOO trCov/trCov(S) | ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 | RLo | 0.85, 0.85, 0.86, 0.87 |
| (a) RLOO trCov/trCov(S) | ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 | W | 1.08, 1.06, 1.02, 0.91 |
| (b) GRPO trCov/trCov(S) | ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 | DR (noisy μ̂) | 2.34, 2.31, 2.24, 2.07 |
| (b) GRPO trCov/trCov(S) | ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 | DRo | 2.27, 2.26, 2.20, 2.08 |
| (b) GRPO trCov/trCov(S) | ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 | DR (const. μ̂) | 2.09, 2.06, 1.98, 1.80 |
| (b) GRPO trCov/trCov(S) | ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 | PL | 1.70, 1.68, 1.63, 1.53 |
| (b) GRPO trCov/trCov(S) | ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 | PLo | 1.42, 1.41, 1.37, 1.30 |
| (b) GRPO trCov/trCov(S) | ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 | RL | 1.93, 1.91, 1.84, 1.70 |
| (b) GRPO trCov/trCov(S) | ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 | RLo | 1.77, 1.75, 1.70, 1.58 |
| (b) GRPO trCov/trCov(S) | ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 | W | 1.07, 1.05, 1.01, 0.91 |
| (c, printed '(b)') GRPO SNR/SNR(S) | ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 | DR (noisy μ̂) | 2.61, 2.66, 2.81, 3.15 |
| (c, printed '(b)') GRPO SNR/SNR(S) | ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 | DRo | 3.52, 3.59, 3.82, 4.35 |
| (c, printed '(b)') GRPO SNR/SNR(S) | ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 | DR (const. μ̂) | 1.14, 1.14, 1.16, 1.23 |
| (c, printed '(b)') GRPO SNR/SNR(S) | ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 | PL | 0.69, 0.70, 0.71, 0.73 |
| (c, printed '(b)') GRPO SNR/SNR(S) | ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 | PLo | 0.80, 0.81, 0.82, 0.85 |
| (c, printed '(b)') GRPO SNR/SNR(S) | ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 | RL | 1.51, 1.52, 1.56, 1.65 |
| (c, printed '(b)') GRPO SNR/SNR(S) | ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 | RLo | 1.80, 1.82, 1.89, 2.03 |
| (c, printed '(b)') GRPO SNR/SNR(S) | ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 | W | 2.11, 2.11, 2.13, 2.12 |

Text values: DRo's form-(a) variance stays within 0.22–0.49 of SR's. At τ = 0.3, DR (noisy) is 1.80 and RL is 0.83 (best non-oracle).

### Table 7: Toy system, training (App. H)

Caption: "Toy system, training. Relative bias and second moment of the update at the initial policies (form (a), exact); normalised return $(J-J_0)/(J^\star-J_0)$ after 4,000 steps and its average over training (area). Mean and [min, max] over the eight instances of the mean over 100 runs. Table 6 reports the variance of the update, this table its second moment."

| Signal | rel. bias | second moment / SR | Adam final return | Adam area | SGD final return | SGD area |
|---|---|---|---|---|---|---|
| SR | 0.00 | 1.00 [1.00, 1.00] | 0.989 [0.983, 0.995] | 0.915 | 0.978 [0.962, 0.993] | 0.921 |
| W | 0.79 | 1.09 [0.65, 1.94] | 0.848 [0.676, 0.950] | 0.815 | 0.846 [0.665, 0.949] | 0.823 |
| DRo | 0.00 | 0.31 [0.24, 0.37] | 0.998 [0.998, 0.999] | 0.965 | 0.988 [0.979, 0.995] | 0.935 |
| H, noisy μ̂ | 0.00 | 0.47 [0.31, 0.59] | 0.994 [0.987, 0.998] | 0.949 | 0.986 [0.976, 0.992] | 0.933 |
| PL, noisy μ̂ | 0.00 | 0.93 [0.84, 1.01] | 0.988 [0.981, 0.996] | 0.915 | 0.979 [0.968, 0.991] | 0.921 |
| DR, noisy μ̂ | 0.00 | 0.48 [0.33, 0.80] | 0.994 [0.986, 0.999] | 0.953 | 0.986 [0.975, 0.994] | 0.933 |
| DR, constant μ̂ | 0.00 | 1.48 [0.68, 4.25] | 0.987 [0.969, 0.996] | 0.923 | 0.976 [0.955, 0.992] | 0.921 |

- **Setting:**
  - The three agents are trained jointly with one signal, one history per step, centred update (26) with m = 4.
  - Router and outcome model fixed. 4,000 steps, 100 runs per (instance, signal).
  - Adam with step size 0.03, and plain SGD with step size 1. Each step size is the best of a four-point grid, chosen by SR's final return on **eight other instances**. The grid values are not given.
  - H uses the noisy $\hat\mu$ in both terms.
  - $J$ is computed by enumeration. $J^\star$ = optimum.
- **Pre-registered:**
  - (a) W ends below SR in ≥ 6/8 instances and on average. Held: Adam 8/8 (from −0.035 to −0.307, mean −0.141); SGD 8/8 (mean −0.133).
  - (b) With Adam, of a gradient-correct signal and SR, the one with the lower initial second moment has the larger area in ≥ 30/40 pairs. Held: 36/40 (24/24 for DRo, H, DR-noisy; 12/16 for PL, DR-constant). SGD (no prediction): 37/40.
- Exploratory (after the runs): with Adam step 0.003, SR and W end at 0.788 and 0.785.

### Table 8: Design cells, κ(X) (App. I)

Caption: "Design cells: κ(X) as in Table 2 [HTML misprints 'Table 3'], on the three shared-reward policies (seeds 1–3) and the one prompt list on which the hybrid signal was designed, pooled over seeds and agents. These cells use the score with the nucleus recomputed at rescoring (Appendix G). ∗Oracle diagnostics."

| Signal | μ̂ | update 25 | update 88 | update 150 |
|---|---|---|---|---|
| Winner-take-all (W), biased | – | 0.62 [0.57, 0.68] | 0.68 [0.60, 0.78] | 0.68 [0.61, 0.76] |
| Plug-in removal | learned | 1.02 [1.00, 1.03] | 1.09 [1.05, 1.12] | 1.08 [1.05, 1.11] |
| Plug-in removal (baseline only) | agreement | 0.91 [0.88, 0.94] | 0.90 [0.86, 0.94] | 0.91 [0.87, 0.95] |
| Control variate only (CV) | agreement | 0.76 [0.73, 0.80] | 0.79 [0.76, 0.82] | 0.84 [0.81, 0.87] |
| Hybrid | learned | 1.09 [1.06, 1.12] | 1.11 [1.07, 1.15] | 1.09 [1.06, 1.12] |
| Hybrid (H) | agreement | 0.68 [0.63, 0.73] | 0.69 [0.63, 0.75] | 0.76 [0.70, 0.81] |
| DR removal (DR, submitted) | learned | 2.00 [1.77, 2.25] | 3.44 [2.90, 4.05] | 8.09 [6.77, 9.55] |
| DR removal | agreement | 0.92 [0.83, 1.02] | 1.62 [1.32, 1.98] | 3.40 [2.81, 4.07] |
| Expected reward∗ | oracle | 0.50 [0.46, 0.54] | 0.56 [0.53, 0.59] | 0.64 [0.61, 0.67] |
| Plug-in removal∗ | oracle | 0.84 [0.78, 0.89] | 0.79 [0.74, 0.84] | 0.79 [0.74, 0.85] |
| Exact removal contribution (DRo)∗ | oracle | 0.34 [0.30, 0.38] | 0.35 [0.31, 0.39] | 0.44 [0.39, 0.48] |

- **Setting (S1):**
  - SR policies of seeds 1–3, trained in the GRPO form for 150 updates. Agents 2 and 3 have bf16 adapters (bug). Checkpoints 25, 88 and 150.
  - Design list = 256 of the 512 training problems. m = 4.
  - Exact expectation over router draws. Score with the recomputed nucleus.
  - 9 cells, about 36 min each on an A40.
- The H signal was **designed** on these cells. This is not a confirmatory table.

### Table 9: Confirmation cells, all signals (App. I)

Caption: "Confirmation cells, all signals: κ(X) as in Table 2. ∗Oracle diagnostics."

| Signal | μ̂ | update 25 | update 150 | both |
|---|---|---|---|---|
| Shared reward (SR) | – | 1 | 1 | 1 |
| Winner-take-all (W), biased | – | 0.59 [0.56, 0.63] | 0.60 [0.56, 0.64] | 0.60 [0.57, 0.63] |
| Plug-in removal | learned | 1.01 [1.00, 1.01] | 1.10 [1.07, 1.12] | 1.05 [1.04, 1.06] |
| Plug-in removal (baseline only) | agreement | 0.90 [0.88, 0.92] | 0.92 [0.89, 0.95] | 0.91 [0.89, 0.93] |
| Control variate only (CV) | agreement | 0.77 [0.75, 0.79] | 0.88 [0.86, 0.89] | 0.82 [0.80, 0.84] |
| Hybrid | learned | 1.08 [1.06, 1.09] | 1.13 [1.10, 1.16] | 1.10 [1.09, 1.12] |
| **Hybrid (H)** | agreement | 0.66 [0.63, 0.70] | 0.80 [0.76, 0.83] | 0.73 [0.70, 0.76] |
| DR removal (DR, submitted) | learned | 1.90 [1.75, 2.07] | 15.4 [13.7, 17.4] | 8.44 [7.60, 9.38] |
| DR removal | agreement | 0.72 [0.68, 0.76] | 5.45 [4.84, 6.10] | 3.01 [2.73, 3.31] |
| Expected reward Σ_j p_j R^(j) ∗ | oracle | 0.47 [0.45, 0.48] | 0.71 [0.69, 0.73] | 0.58 [0.57, 0.60] |
| Plug-in removal∗ | oracle | 0.80 [0.77, 0.82] | 0.78 [0.74, 0.82] | 0.79 [0.76, 0.81] |
| Exact removal contribution (DRo)∗ | oracle | 0.26 [0.25, 0.27] | 0.48 [0.45, 0.51] | 0.37 [0.35, 0.39] |

Setting: as Table 2 (S2), all signals. "both" = pooled over u = 25 and u = 150.

### Table 10: Confirmation cells per agent and per seed (App. I)

Caption: "Confirmation cells per agent: κ(X) restricted to one agent's adapter, and H per seed and checkpoint (three prompt lists pooled). Agent 2 receives most of the router's traffic. ∗Oracle diagnostic."

| Ratio to SR | cells | agent 1 | agent 2 | agent 3 | all |
|---|---|---|---|---|---|
| Hybrid (H) | update 25 | 0.57 [0.52, 0.62] | 0.70 [0.67, 0.74] | 0.70 [0.67, 0.73] | 0.66 [0.63, 0.70] |
| Hybrid (H) | update 150 | 0.73 [0.67, 0.79] | 0.93 [0.90, 0.96] | 0.73 [0.68, 0.79] | 0.80 [0.76, 0.83] |
| Hybrid (H) | both | 0.65 [0.60, 0.70] | 0.81 [0.78, 0.84] | 0.71 [0.68, 0.75] | 0.73 [0.70, 0.76] |
| Control variate only | update 25 | 0.77 [0.74, 0.79] | 0.77 [0.75, 0.80] | 0.76 [0.74, 0.78] | 0.77 [0.75, 0.79] |
| Control variate only | update 150 | 0.87 [0.85, 0.90] | 0.89 [0.87, 0.90] | 0.87 [0.86, 0.89] | 0.88 [0.86, 0.89] |
| Control variate only | both | 0.82 [0.80, 0.84] | 0.83 [0.81, 0.85] | 0.81 [0.79, 0.83] | 0.82 [0.80, 0.84] |
| Baseline only | update 25 | 0.80 [0.76, 0.85] | 0.93 [0.91, 0.95] | 0.94 [0.92, 0.96] | 0.90 [0.88, 0.92] |
| Baseline only | update 150 | 0.85 [0.80, 0.91] | 1.04 [1.01, 1.07] | 0.86 [0.82, 0.90] | 0.92 [0.89, 0.95] |
| Baseline only | both | 0.83 [0.79, 0.87] | 0.98 [0.97, 1.00] | 0.90 [0.88, 0.93] | 0.91 [0.89, 0.93] |
| Exact removal∗ | update 25 | 0.18 [0.15, 0.20] | 0.35 [0.33, 0.38] | 0.25 [0.23, 0.27] | 0.26 [0.25, 0.27] |
| Exact removal∗ | update 150 | 0.29 [0.23, 0.36] | 0.98 [0.91, 1.04] | 0.17 [0.14, 0.19] | 0.48 [0.45, 0.51] |
| Exact removal∗ | both | 0.24 [0.20, 0.27] | 0.66 [0.62, 0.70] | 0.21 [0.19, 0.23] | 0.37 [0.35, 0.39] |
| DR removal | update 25 | 1.13 [0.97, 1.33] | 2.78 [2.53, 3.07] | 1.70 [1.59, 1.83] | 1.90 [1.75, 2.07] |
| DR removal | update 150 | 4.05 [2.99, 5.52] | 38.8 [34.1, 44.2] | 2.43 [1.90, 3.05] | 15.4 [13.7, 17.4] |
| DR removal | both | 2.62 [2.07, 3.36] | 20.5 [18.3, 23.0] | 2.03 [1.78, 2.33] | 8.44 [7.60, 9.38] |
| H, seed 4 | update 25 | 0.59 [0.53, 0.65] | 0.79 [0.76, 0.83] | 0.65 [0.60, 0.71] | 0.69 [0.65, 0.73] |
| H, seed 4 | update 150 | 0.65 [0.56, 0.77] | 1.00 [0.95, 1.06] | 0.71 [0.64, 0.79] | 0.80 [0.75, 0.86] |
| H, seed 5 | update 25 | 0.56 [0.49, 0.64] | 0.57 [0.51, 0.62] | 0.79 [0.77, 0.83] | 0.66 [0.62, 0.69] |
| H, seed 5 | update 150 | 0.68 [0.58, 0.79] | 0.88 [0.82, 0.94] | 0.74 [0.69, 0.80] | 0.77 [0.72, 0.82] |
| H, seed 6 | update 25 | 0.57 [0.48, 0.65] | 0.73 [0.68, 0.78] | 0.63 [0.58, 0.68] | 0.64 [0.60, 0.69] |
| H, seed 6 | update 150 | 0.82 [0.75, 0.90] | 0.90 [0.84, 0.95] | 0.74 [0.66, 0.85] | 0.82 [0.78, 0.87] |

### Table 11: Three-agent training in the plain update (S3; App. G, App. I)

Caption: "Training in the plain update: 500 updates, same seeds for every signal, greedy accuracy on the 1,319 GSM8K test problems. Gains are relative to the frozen agents (0.513, 0.613, 0.557). Paired differences use a $t$ interval over seeds. On agent 1 DR gains more than H and SR; on agents 2 and 3 it gains less."

| Signal | seeds | gain: agent mean (sd) | gain: agent 1 | gain: agent 2 | gain: agent 3 | deployed | paired diff to SR: mean | paired diff to SR: 95% interval |
|---|---|---|---|---|---|---|---|---|
| Shared reward (SR) | 7 | +0.046 (0.012) | +0.010 | +0.059 | +0.070 | 0.657 | – | – |
| Hybrid (H) | 7 | +0.033 (0.047) | −0.038 | +0.067 | +0.070 | 0.666 | −0.013 | [−0.062, +0.035] |
| DR removal (DR) | 7 | +0.034 (0.025) | +0.033 | +0.027 | +0.042 | 0.629 | −0.012 | [−0.030, +0.005] |

- **Setting:**
  - Form (a), sequence-sum log-probability. AdamW lr 1e-5.
  - 500 updates of one prompt each, after the 25-update router warm-up. τ and ε are annealed over the 500 updates.
  - Seeds 11–16 and 18. Seed 17 and the three planned plain-update W runs were cancelled.
  - Evaluations at updates 250 and 500, about 2.1 A40-h per run.
  - H's agreement models are computed from the 12 completions of the training rollout itself. DR uses the router's learned $\hat\mu$.
- **Outcome:** mean over the 3 agents of greedy accuracy gain vs the frozen agents. "deployed" = router-argmax system accuracy.
- **Learning-rate rule (fixed in advance):**
  - One SR seed, 300 updates. Take the larger of {1e-5, 5e-5} whose agent-mean accuracy is not more than 0.02 below the frozen agents.
  - At 5e-5, agent 1 collapsed (0.295), so 1e-5 was used.
  - Precondition: agents 2 and 3 gain ≥ 0.02. They gained 0.069; agent 1 gained 0.002.
- **Interim (seeds 11–15, analysed first):**
  - H − DR +0.029 [+0.010, +0.049], p = 0.007
  - SR − DR +0.022 [+0.008, +0.036], p = 0.006
  - H − SR +0.007 [−0.017, +0.032]
- **Stop rule:** an arm > 0.05 below frozen at update 250 in two seeds. Not met.
- Seed 16 H collapsed for agent 1 (details in A-TXT).

### Table 12: GRPO-form training, first study (S1)

Caption: "Training in the GRPO form (first study): 150 updates, standardized advantages, norm clip 1; finished runs only. In these runs the adapters of agents 2 and 3 were trained in bf16 (Appendix G). No signal is separated from shared reward, and none exceeds the frozen agents with the router trained for 25 updates by more than the seed-to-seed spread."

| System | seeds | Deployed | Correct of 1,319 | Δ to SR (paired) [95%] | Agent gain |
|---|---|---|---|---|---|
| Frozen agent 1 (greedy) | – | 0.513 | 676 | – | – |
| Best frozen agent (agent 2) | – | 0.613 | 809 | – | – |
| Frozen agents, router after warm-up | 3 | 0.593 | 801, 742, 803 | – | 0 |
| Shared reward (SR) | 3 | 0.601 | 772, 782, 823 | – | +0.012 |
| DR removal, learned μ̂ | 3 | 0.599 | 763, 806, 803 | −0.001 [−0.044, +0.042] | +0.010 |
| DR removal, agreement μ̂ | 3 | 0.595 | 780, 792, 782 | −0.006 [−0.060, +0.049] | +0.008 |
| Winner-take-all (W) | 2 | 0.606 | 786, 812 | +0.017 [−0.060, +0.094] | +0.016 |

- **Setting:**
  - Form (b). 150 updates, of which the first 25 are router warm-up with untouched adapters.
  - Evaluation every 25 updates on all 1,319 test problems: greedy, router argmax.
- "Frozen agents, router after warm-up" = the update-25 evaluation of seeds 1–3: (801+742+803)/3/1319 = 0.593.
- **W seeds:** the W row has 2 finished seeds. Its update-25 point in Figure 4 (0.585) equals (801+742)/2/1319, so **the finished W runs are seeds 1 and 2**. This is inferred.
- Intervals: paired over seeds.

### Table 13: Predictions, confirmation study and plain-update training (PREDICTIONS_2.md)

Caption: "Predictions for the confirmation cells (C1–C11) and for training in the plain update (T1–T4), committed before the data (PREDICTIONS_2.md in the code), with outcomes. Ratios are to shared reward unless stated; brackets are 95% intervals. C8 was evaluated on the first confirmation cell with the uncentred score; after its failure the measured score was centred (Appendix G), a change made after seeing data. C11: standardization and clipping both fix the scale of every update, so a signal with a smaller second moment is scaled up again. C10 was decided on SVAMP alone, because the Qwen configuration failed one of the pipeline's checks (Appendix G). T1–T4 are evaluated on all seeds for which the three signals finished; the first 5 seeds were analysed before the others were run."

| Prediction | Statement | Outcome | Measured |
|---|---|---|---|
| C1 | H/SR < 1 at updates 25 and 150 (interval excludes 1) and in every seed × checkpoint cell (primary) | held | 0.66 [0.63, 0.70]; 0.80 [0.76, 0.83]; cells 0.64–0.82 |
| C2 | DRo < H < SR < DR at update 150; DR/SR > 2 | held | DRo/H 0.61 [0.56, 0.65]; DR/SR 15.4 |
| C3 | Router-noise term with μ̂ over without: 0.45–0.65 (agreement), ≥ 0.95 (learned) | held | 0.57; 1.12 |
| C4 | CV in [0.70, 0.90]; baseline only in [0.85, 1.00]; H below both; H with learned μ̂ in [1.00, 1.20] | held | 0.820; 0.908; H 0.728; 1.101 |
| C5 | H/SR falls with the agreement pool: 2 > 5 > 11 completions; pool of 2 in [0.90, 1.15] | held | 1.09 / 0.81 / 0.73 |
| C6 | X_{0.1} < H at both checkpoints; X_{1} > H at update 150 | held | X_{0.1}/H 0.85, 0.93; X_{1}/H 8.0 |
| C7 | Re-routed at τ = 3: DR with full-pool agreement < H; at the trained τ, update 150: > H | held | 0.75 [0.72, 0.78]; 6.7 |
| C8 | Agent 1's score mean on the recorded nucleus: interval contains 0, exact ratio < 0.01; more nucleus flips than agent 3 | **failed** | pilot cell: exact ratio 0.065 [0.003, 0.151]; flips 0.39% against 2.5% |
| C9 | ‖ū_W − ū_S‖^2 > 0 at update 150 (weak) | **failed** | 1.23 [-0.92, 5.30] |
| C10 | H/SR < 1 on SVAMP and with Qwen2.5-3B-Instruct (direction only) | held | SVAMP 0.70 [0.59, 0.84] (SVAMP only: the other configuration failed its smoke test) |
| C11 | GRPO form: H/SR in [1.4, 2.2]; plain form with norm clip 1: H/SR > 1 | held | 1.92 [1.83, 2.02]; 1.61 [1.57, 1.67] |
| T1 | Training gain: H − DR > 0 (paired t, one-sided 5%; primary) | **failed** | −0.001 [−0.063, +0.060], n = 7, p = 0.517 |
| T2 | Training gain: SR − DR > 0 | **failed** | +0.012 [−0.005, +0.030], n = 7, p = 0.070 |
| T3 | Training gain: H − SR ≥ 0 as a point estimate (not powered) | **failed** | −0.013 [−0.062, +0.035], n = 7 |
| T4 | Order of gains is the inverse order of the measured second moments | **failed** | gains: SR > DR > H; second moments: H < SR < DR |

Definitions needed to recompute:
- **C3:** ratio of the router-noise term with $\hat\mu$ (the CV residual $\mathrm{Var}(G-\hat\mu_I\mid\cdot)$) to the term without it ($\mathrm{Var}(G\mid\cdot)$), each weighted as in (28).
- **C5:** H with agreement pools of 2, 5 and 11 completions. Smaller pools are random sub-pools (App. F allows independent randomness).
- **C6:** $X_\lambda$ at λ = 0.1 and λ = 1.
- **C7:** re-route the same rollouts with τ = 3.
- **C9:** $\lVert\bar u_W-\bar u_S\rVert^2$, the squared distance of mean updates, using the split-half unbiased estimator.
- **C11:** κ of H in form (b), and in form (a) with the update norm clipped to 1.

### Table 14: First-study predictions (PREDICTIONS.md)

Caption: "First study: predictions fixed before its data (PREDICTIONS.md in the code) with the evidence for each outcome. P5 uses the training runs that finished (Table 12)."

| Prediction | Statement | Outcome | Evidence |
|---|---|---|---|
| P1 | Unbiased signals share SR's mean update; W's differs | **failed** | unbiased signals off SR: none; W differs at u ≥ 88: no |
| P2 | Form (a): DRo < RL ≤ SR < W; learned-μ̂ DR ≥ SR, with the sign predicted by Prop. 4(iii) | **failed** | u=25: DRo 0.33, RL 1.02, W 0.62, DR 2.65; u=88: DRo 0.36, RL 1.04, W 0.68, DR 3.50; u=150: DRo 0.45, RL 1.04, W 0.69, DR 8.91 |
| P3 | Form (a): DRo ≤ DR-agree ≤ DR | held | DRo, DR-agree, DR: u=25: 0.33, 1.25, 2.65; u=88: 0.36, 2.82, 3.50; u=150: 0.45, 2.73, 8.91 |
| P4 | Measured variance differences match the predicted noise and baseline terms | held | 15 of 15 checks within CI |
| P5 | Higher form-(b) SNR trains faster (weak); W is the weakest arm | **failed** | SNR(b) order DR-agree, SR, DR; speed order DR, DR-agree, SR; W lowest: no |

- **P2 and P3** use form (a) **trCov ratios with the logged router draw** (not κ with exact router expectation). That is why the numbers differ from Table 8: for example, DR at u = 25 is 2.65 here and 2.00 in Table 8.
- Figure 3 plots exactly these P2/P3 numbers.
- **RL on GSM8K:** no estimator is defined in the text (§8).

### Table 15: Measured vs predicted variance differences (design cells, form (a))

Caption: "Measured and predicted variance differences, form (a), pooled over seeds and agents. T1: outcome-model noise, predicted by $\mathbb E[\frac{1}{m^2}\sum_s\lVert\Psi_s-\frac{1}{m-1}\sum_{t\ne s}\Psi_t\rVert^2\mathrm{Var}(\zeta_s\mid A_s)]$. T2: router noise, predicted by the same expression with $\mathrm{Var}(\nu_s\mid A_s)$; $\overline{\rm SR}=\sum_jp_jR^{(j)}$ is SR without router noise."

| checkpoint | Check | Difference | Measured | Predicted | Measured − predicted |
|---|---|---|---|---|---|
| u=25 | T1 | tr Cov(DR) − tr Cov(DRo) | 14627 [8643, 24486] | 10204 [8631, 11858] | 4424 [-851, 13111] |
| u=25 | T1 | tr Cov(DR-agree) − tr Cov(DRo) | 5773 [3060, 9973] | 3577 [2978, 4223] | 2195 [-271, 6052] |
| u=25 | T2 | tr Cov(SR) − tr Cov(S̄R̄) | 3206 [2682, 3780] | 3044 [2637, 3514] | 162 [-283, 587] |
| u=25 | T3 | E[(S̄R̄ − ·)²] − DRo, per completion | 40354 [35906, 45042] | 40694 | -340 [-990, 350] |
| u=25 | T3 | E[(P̄L̄ − ·)²] − DRo, per completion | 16911 [13197, 20637] | 17364 | -453 [-1165, 244] |
| u=88 | T1 | tr Cov(DR) − tr Cov(DRo) | 17514 [11164, 25376] | 17570 [14720, 20556] | -56 [-6035, 7945] |
| u=88 | T1 | tr Cov(DR-agree) − tr Cov(DRo) | 13740 [2642, 34632] | 7209 [5506, 9186] | 6531 [-4479, 26820] |
| u=88 | T2 | tr Cov(SR) − tr Cov(S̄R̄) | 2396 [1907, 2948] | 2510 [2156, 2904] | -113 [-465, 237] |
| u=88 | T3 | E[(S̄R̄ − ·)²] − DRo, per completion | 47431 [41718, 54175] | 47551 | -120 [-1006, 751] |
| u=88 | T3 | E[(P̄L̄ − ·)²] − DRo, per completion | 19874 [16237, 23800] | 19828 | 46 [-655, 796] |
| u=150 | T1 | tr Cov(DR) − tr Cov(DRo) | 44765 [15180, 95344] | 41778 [35175, 49288] | 2987 [-27347, 52894] |
| u=150 | T1 | tr Cov(DR-agree) − tr Cov(DRo) | 12073 [3446, 25227] | 16207 [12728, 19851] | -4134 [-13212, 8221] |
| u=150 | T2 | tr Cov(SR) − tr Cov(S̄R̄) | 1781 [1417, 2183] | 1947 [1677, 2238] | -166 [-436, 110] |
| u=150 | T3 | E[(S̄R̄ − ·)²] − DRo, per completion | 52259 [46715, 58568] | 52347 | -88 [-857, 655] |
| u=150 | T3 | E[(P̄L̄ − ·)²] − DRo, per completion | 18950 [15221, 22806] | 19291 | -342 [-1115, 474] |

- Values are **absolute** tr Cov differences in (LoRA-parameter gradient)² units, with the sequence-sum score. They are only comparable if our adapter parametrization (rank 16, α = 32, init) and score scale match.
- "15 of 15 checks within CI" = P4.
- The T3 "predicted" column has no interval, and its formula is not given (§8).
- Note: these T1/T2/T3 are **check labels**, unrelated to the T1–T4 training predictions of Table 13.

### Figure 3: DR variance vs outcome-model error (design cells)

Caption: "Variance relative to SR against the outcome model's mean squared error on the deployed candidate (DR, DR-agree, DRo). Top: form (a), the update the theory covers. Bottom: form (b), GRPO. The legend applies to both. Dotted: the error below which DR (blue) or DR-agree (orange) would match SR, extrapolated from the measured excess $\operatorname{tr}\operatorname{Cov}(\cdot)-\operatorname{tr}\operatorname{Cov}(\mathrm{DRo})$ along $\hat\mu_\lambda=R+\lambda(\hat\mu-R)$, on which excess and error both scale as $\lambda^2$; one line per checkpoint. In the figure, S is SR and DRa is DR-agree."

_Values ≈, read from the SVG vector geometry (tick-calibrated); not printed in the paper._

| Panel | Signal | u=25 (error, ratio) | u=88 (error, ratio) | u=150 (error, ratio) |
|---|---|---|---|---|
| form (a), theory: trCov/trCov(S) | DR (learned μ̂) | (0.264, 2.65) | (0.259, 3.50) | (0.238, 8.90) |
| form (a), theory: trCov/trCov(S) | DRa (DR-agree) | (0.100, 1.25) | (0.102, 2.82) | (0.106, 2.73) |
| form (a), theory: trCov/trCov(S) | DRo | (0, 0.33) | (0, 0.35) | (0, 0.45) |
| form (a): dotted break-even error | DR (blue) | 0.076 | 0.053 | 0.015 |
| form (a): dotted break-even error | DR-agree (orange) | 0.073 | 0.027 | 0.026 |
| form (b), GRPO: trCov/trCov(S) | DR (learned μ̂) | (0.264, 1.87) | (0.259, 2.18) | (0.238, 2.34) |
| form (b), GRPO: trCov/trCov(S) | DRa (DR-agree) | (0.100, 1.65) | (0.102, 1.76) | (0.106, 2.02) |
| form (b), GRPO: trCov/trCov(S) | DRo | (0, 1.74) | (0, 1.77) | (0, 2.06) |

- The form (a) y-values reproduce Table 14 (P2/P3) to 2 decimals.
- Break-even construction, verified against the plot to ±0.001: $e^\star=\mathrm{err}\cdot(1-r_{\rm DRo})/(r_X-r_{\rm DRo})$.
  - DR at u = 25: 0.264 × 0.67/2.32 = 0.076.
  - Line-to-checkpoint assignment confirmed by this formula.
- Form (b) values appear only in the figure.

### Table 16: Score-mean check (design cells)

Caption: "Score-mean check $\mathbb E_H\lVert\mathbb E[\Psi\mid H]\rVert^2/\mathbb E\lVert\Psi\rVert^2$ with 95% bootstrap intervals over prompts (256 prompts, m = 4); zero for the exact score."

| Cell (seed, checkpoint) | Agent 1 | Agent 2 | Agent 3 | All agents |
|---|---|---|---|---|
| seed 1, u=25 | 0.039 [0.001, 0.080] | 0.010 [-0.020, 0.040] | -0.002 [-0.009, 0.005] | 0.014 [-0.002, 0.030] |
| seed 1, u=88 | 0.035 [-0.031, 0.110] | 0.050 [-0.033, 0.163] | -0.002 [-0.008, 0.005] | 0.027 [-0.011, 0.078] |
| seed 1, u=150 | 0.075 [-0.002, 0.157] | 0.017 [-0.026, 0.065] | 0.003 [-0.003, 0.011] | 0.028 [0.001, 0.056] |
| seed 2, u=25 | 0.041 [-0.004, 0.083] | -0.001 [-0.022, 0.019] | -0.002 [-0.009, 0.006] | 0.011 [-0.004, 0.026] |
| seed 2, u=88 | 0.045 [-0.017, 0.115] | 0.010 [-0.025, 0.050] | -0.001 [-0.007, 0.005] | 0.016 [-0.006, 0.041] |
| seed 2, u=150 | 0.060 [-0.006, 0.132] | 0.000 [-0.020, 0.022] | -0.008 [-0.013, -0.001] | 0.016 [-0.006, 0.041] |
| seed 3, u=25 | 0.036 [-0.020, 0.096] | 0.017 [-0.016, 0.051] | 0.001 [-0.005, 0.008] | 0.017 [-0.000, 0.036] |
| seed 3, u=88 | 0.042 [-0.013, 0.099] | -0.008 [-0.024, 0.009] | -0.004 [-0.011, 0.003] | 0.008 [-0.009, 0.028] |
| seed 3, u=150 | 0.140 [-0.015, 0.350] | 0.015 [-0.009, 0.041] | -0.001 [-0.010, 0.009] | 0.051 [-0.002, 0.135] |
| pooled, u=25 |  |  |  | 0.014 [0.004, 0.025] |
| pooled, u=88 |  |  |  | 0.017 [0.002, 0.038] |
| pooled, u=150 |  |  |  | 0.031 [0.008, 0.063] |

- Estimated from the off-diagonal entries of each prompt–agent group's 4×4 Gram matrix: $\lVert\mathbb E[\Psi\mid H]\rVert^2\approx\frac{1}{m(m-1)}\sum_{s\ne t}\langle\Psi_s,\Psi_t\rangle$.
- Non-zero values come from nucleus flips between cached-batch generation and full-forward rescoring in bf16, amplified by agent 1's low temperature.

### Figure 4: First-study learning curves, GRPO form

Caption: "First study, GRPO form: test accuracy (1,319 problems) every 25 updates, mean over the finished seeds of each signal (Table 12). In the legend, S is SR and DRa is DR-agree."

_Values ≈, read from the SVG vector geometry (tick-calibrated); not printed in the paper._

| Curve | u=25 | u=50 | u=75 | u=100 | u=125 | u=150 |
|---|---|---|---|---|---|---|
| S (SR, mean of 3 seeds) | 0.593 | 0.588 | 0.591 | 0.599 | 0.599 | 0.601 |
| DR (learned μ̂, mean of 3 seeds) | 0.593 | 0.602 | 0.601 | 0.602 | 0.606 | 0.599 |
| DRa (DR-agree, mean of 3 seeds) | 0.593 | 0.595 | 0.588 | 0.595 | 0.597 | 0.595 |
| W (mean of 2 seeds) | 0.585 | 0.594 | 0.583 | 0.600 | 0.603 | 0.606 |
| frozen single agent (dashed line) | 0.512 | 0.512 | 0.512 | 0.512 | 0.512 | 0.512 |

- The y-axis is **deployed** (router-argmax) accuracy. The u = 150 points equal Table 12's Deployed column: 0.601 / 0.599 / 0.595 / 0.606.
- The dashed line is the frozen agent 1 (0.513).

### Table 17: Nine-agent paired differences

Caption: "Nine-agent teams: paired differences of accuracy gain within teams, mean over the team's two roles, with 95% $t$ intervals over teams."

| Learning rate | Teams | DR-agree − SR | DR-agree − W | W − SR |
|---|---|---|---|---|
| 5·10^−6 | 5 | +0.043 [+0.024, +0.062] | +0.025 [+0.007, +0.044] | +0.017 [−0.005, +0.039] |
| 10^−5 | 5 | +0.020 [−0.054, +0.095] | −0.016 [−0.068, +0.036] | +0.037 [−0.005, +0.078] |
| 2·10^−5 | 5 | +0.200 [−0.029, +0.430] | +0.059 [+0.005, +0.113] | +0.141 [−0.105, +0.387] |
| 4·10^−5 | 3 | +0.377 [+0.121, +0.634] | +0.034 [−0.170, +0.238] | +0.343 [+0.266, +0.420] |
| 8·10^−5 | 3 | +0.087 [−0.286, +0.460] | +0.063 [−0.228, +0.353] | +0.024 [−0.059, +0.107] |

Best rate per signal is chosen leave-one-team-out (highest mean gain on the other 20 teams; ties go to the lower rate). Tuned gains:
- SR +0.028 (10⁻⁵)
- W +0.065 (10⁻⁵)
- DR-agree +0.083 (2·10⁻⁵)
- Tuned DR-agree − tuned SR: +0.055, team bootstrap (10,000) [+0.001, +0.200].

### Table 18: Noise before training, uniform router, by team size

Caption: "Gradient noise relative to shared reward, $\kappa(X)$, under the uniform router, by number of agents, before training (95% intervals over prompts). The removal estimate DR-agree gains most from more agents. ∗Exact contribution, not a usable signal."

| Role | Agents | W | DR-agree | H | DRo∗ |
|---|---|---|---|---|---|
| 2 | 3 | 0.77 [0.71, 0.85] | 0.41 [0.38, 0.44] | 0.64 [0.56, 0.72] | 0.16 [0.15, 0.18] |
| 2 | 6 | 0.45 [0.40, 0.49] | 0.15 [0.14, 0.17] | 0.55 [0.48, 0.62] | 0.04 [0.03, 0.05] |
| 2 | 9 | 0.31 [0.28, 0.35] | 0.09 [0.08, 0.10] | 0.54 [0.47, 0.61] | 0.02 [0.01, 0.02] |
| 3 | 3 | 0.72 [0.66, 0.80] | 0.37 [0.35, 0.40] | 0.58 [0.52, 0.64] | 0.16 [0.15, 0.18] |
| 3 | 6 | 0.42 [0.38, 0.47] | 0.13 [0.12, 0.15] | 0.50 [0.44, 0.56] | 0.04 [0.04, 0.04] |
| 3 | 9 | 0.29 [0.26, 0.33] | 0.08 [0.07, 0.09] | 0.48 [0.43, 0.55] | 0.02 [0.02, 0.02] |

- **Setting:**
  - Measured before any team training, committed in a second commit of PREDICTIONS_3.md.
  - 256 fresh prompts, with "a shared-reward policy at update 25" (adapters untouched).
  - Teams of 3, 6 and 9 agents, built from merged sampling replicates of the three roles: two or three independent sampling streams per role.
  - Uniform router.
- **Gate for training (passed):** DR-agree ≤ 0.15, and DR-agree < W < 1 for each role.
- **Further registered predictions (all held):**
  - Answer-reading router (ε-mixed softmax with τ = 1, ε = 0.2 over the number of other same-answer answers in the slate): DR-agree 0.20 [0.17, 0.24] (role 2), 0.16 [0.14, 0.17] (role 3), against a prediction of ≤ 0.30.
  - Learned router of §7.1, not retrained, going from 3 to 6 agents:
    - DR-agree 0.66 → 0.18 at u = 25 and 4.86 → 0.93 at u = 150;
    - H 0.64 → 0.51 and 0.75 → 0.60.
  - Per-LoRA-group ratios differ by a factor ≤ 1.08.

### Text-only results

About 70 further numbers appear only in prose: SVAMP κ, interim seeds, seed-16 collapse, Theorem-2 details, compute, and others. They are listed with their location in **A-TXT** (§7).

---

## 3. Settings, consolidated

Everything in this table is stated in the paper unless the last column says otherwise.

| Item | Value | Source |
|---|---|---|
| Backbone | Llama-3.2-3B-Instruct, loaded in **bf16**, no quantization. HF id `meta-llama/Llama-3.2-3B-Instruct` is the standard id; the paper gives only the model name. | §7, App. G |
| Output layer | Evaluated in **fp32** for sampling, scoring and greedy evaluation | App. G |
| Agents | 3 agents, one LoRA adapter each, sharing the backbone. Nine-agent study: 3 frozen role-1 seats + 3 + 3 trained copies. | §7, App. J |
| Agent roles | 1 = direct arithmetic; 2 = equation-first reasoning; 3 = quantity-first reasoning (key quantities on one line, then one computation line) | App. G |
| Specialties | money/rate, geometry/measurement, counting/logic. A keyword heuristic labels prompts and tells each agent whether a prompt is in its specialty. The role→specialty mapping is presumably in this order (not stated). | App. G |
| Sampling | temperature (0.35, 0.50, 0.72), top-p (0.80, 0.85, 0.95), no top-k | App. G |
| Prompt format | Chat template. The system message states the role and asks for "two to four short lines ending with #### <number>". Then 3 few-shot exemplars as earlier user/assistant turns: GSM8K train problems 0, 2, 4 (outside the 512 training problems and the test set), with terse solutions in each agent's style. Selected set: "v3". | App. G |
| Completion cap | L = 128 tokens. Capped without EOS ⇒ no answer, reward 0. | App. G, T5 |
| Answer extractor | Number after `####` if present, else the last number, compared numerically. Without `####`, a hyphen before a number is a minus sign ("10-3" → −3); this affects 0.2–0.5% of finished completions. One extractor is used for the reward, the agreement $\hat\mu$ and evaluation. | App. G |
| LoRA | rank 16, "scaling 32" (read as `lora_alpha=32`), dropout 0, on all attention and MLP projections (q, k, v, o, gate, up, down). Check: 28 layers × 868,352 = **24,313,856** params per adapter, which matches "about 2.4×10⁷". | App. G |
| Adapter dtype | fp32 from the confirmation study on. **First study: agents 2 and 3 in bf16** (the library left them in bf16), agent 1 in fp32. | App. G |
| Router / outcome model | One network. Mean-pooled hashed token embeddings (32,768 buckets, dim 64) of the prompt and of the candidate, concatenated with an agent embedding (dim 16), then a one-hidden-layer predictor (width 128). Logit $s_j$ gives $p_j=(1-\epsilon)\exp(s_j/\tau)/\sum_k\exp(s_k/\tau)+\epsilon/3$; $\hat\mu_j=\mathrm{sigmoid}(s_j)$. | App. G |
| Router schedule | τ linear 1.00 → 0.70; ε linear 0.05 → 0.03 "over the run". Removal re-runs the rule over the 2 survivors (App. E). | App. G |
| Router training | Selected feedback only. Replay buffer 50,000. Batch 64. Inverse-propensity-weighted BCE. 8 replay steps per update during the 25-update warm-up, 4 after. Propensity floor 0.05 and weight clip 3.0 in this loss only. AdamW lr 1e-3. | App. G |
| Actor propensities | Exact factual $p_j\ge\epsilon/K$ (0.01 at the end of the anneal). Computed before the current rollout enters replay. | App. G |
| Training data | Fixed set of 512 GSM8K training problems, fixed by a separate data seed. One prompt per update. m = 4 completions per agent. | App. G |
| S1/S2 policy recipe (GRPO form) | 150 updates (the first 25 are router warm-up with untouched adapters). Adv = $(X-\bar X)/\max(\mathrm{sd},10^{-6})$ with sample sd. Token-sum loss / group token count. Inactive clip 0.2. +0.02 × mean sampled-token log-prob. AdamW 1e-5, no weight decay, grad-norm clip 1.0 per agent. Router AdamW 1e-3. | App. G |
| S3 plain-update training | Loss $-\frac1m\sum_sa_s\log\pi(A_s)$ with sequence-sum log-prob. No standardization, token normalisation, clipping or length term. AdamW 1e-5. 500 updates after the 25-update warm-up; τ and ε annealed over the 500. Evaluations at 250 and 500. Seeds 11–16, 18. | App. G |
| S4 nine-agent | Uniform router. Form (a). AdamW (0.9, 0.999), no weight decay, a step even when all advantages are 0. lr ∈ {5e-6, 1e-5, 2e-5, 4e-5, 8e-5} with 5/5/5/3/3 teams. 500 updates. Outcome at update 500. | App. J |
| Evaluation | All 1,319 GSM8K test problems in one batched greedy pass. Grades every candidate and logs $\hat\mu$. The router deploys the highest-scoring candidate. Frozen reference = base model + agent-1 prompt, greedy, run once. Every 25 updates (S1). | App. G |
| Gradient-noise measurement | S1: checkpoints 25/88/150 of 3 SR seeds, design list (256 training prompts). S2: 25/150 of seeds 4–6 × 3 lists of 256. m = 4. One backward pass per completion gives $\Psi_s$ w.r.t. the agent's adapter. Exact 4×4 Gram per prompt–agent group. Exact half-list sums of per-prompt updates (inner products only). CountSketch (2²⁰ buckets) of every $\Psi_s$ for cross-prompt inner products. S2: exact expectation over 3⁴ router draws. Centred score. | App. G |
| Seeds | A seed controls LoRA init, completion sampling, router draws, replay minibatches and prompt order. A separate data seed fixes the problem sets. Arms are paired: same initialisation, prompt order and sampling seeds per seed. S1: seeds 1–3. S2: 4–6. S3: 11–16, 18. S4: 21 team seeds plus committed permutations (values not given). SVAMP: 2 seeds. | App. G, J |
| Hardware / compute (paper) | One NVIDIA A40 48 GB per job, one GPU type for all runs. S1: 3 SR runs 5.8 GPU-h total; 9 noise checkpoints 5.4 (about 36 min each); one evaluation pass about 14 min. S2: 18 cells + 3 policies 16.9 (about 49 min/cell). S3: 21 runs 43.3 (about 2.1 h each). Other data / other model 6.2. **The confirmation study (S2 + S3 + SVAMP/Qwen + pilots + smoke + start-up) was billed about 72 A40-h.** S4: about 4–5 h per team, × 21 = about 84–105 A40-h (not summed in the paper), cost about $55. S1 non-SR GRPO runs, length calibration and toy: not reported. **Whole paper: roughly 180–200 A40-h (our sum).** | App. G, J |

---

## 4. Implementation plan

### 4.1 Modules (proposed layout `repro/`)

| Module | Responsibility |
|---|---|
| `common/answer.py` | Extractor (`####` → else last number; hyphen fallback; comma thousands; decimals; numeric equality with tolerance 1e-6) and grader. |
| `common/data.py` | GSM8K main train/test. Splits from `data_seed`: 512 training problems (excluding train idx 0, 2, 4), design list, B, C, D; first 256 test problems for calibration; SVAMP 512 subset. Writes JSON index manifests. |
| `common/prompts.py` | Three role prompts (v3-like), few-shot exemplars from train idx 0/2/4 rewritten in each style, specialty keyword heuristic and specialty line, chat-template rendering. |
| `common/policy.py` | bf16 backbone + 3 (or 6) PEFT LoRA adapters (r 16, α 32, dropout 0, q/k/v/o/gate/up/down). Per-adapter dtype switch (fp32, or bf16 to reproduce the S1 bug). **lm_head cast to fp32.** Parameter-count assertion = 24,313,856. |
| `common/sampler.py` | Custom batched sampler with KV cache: per-row temperature and top-p, no top-k, EOS stop, cap 128. **Records the nucleus token set and scaled logits at every step.** Greedy mode for evaluation. (vLLM optional for evaluation only, after a parity check: ≥ 99% identical greedy answers on 256 problems against the custom fp32-head loop.) |
| `common/score.py` | Sequence-sum log-prob under (i) the recomputed nucleus (S1) or (ii) the recorded nucleus (S2+). Centred-score variant: subtract $\sum_{v\in\mathcal N_t}q_t(v)\log\pi_\theta(v)$ with $q_t$ detached. Per-completion backward gives flat $\Psi_s$ (fp32), Gram matrices, CountSketch. |
| `common/router.py` | Hashed-embedding router/outcome model. $p$, $p^{-i}$ (App. E), argmax deploy. Replay buffer, IPW-BCE training, τ/ε schedule. Uniform router and the "answer-reading" router (τ = 1, ε = 0.2 over same-answer counts) for S4/T18. |
| `common/signals.py` | Every signal of §1.10. Agreement models: 11-pool, 7-pool (−i), DR-agree 10/11-pool, nine-agent 34/35-pool, random sub-pools 2/5/11 (C5). Learned, oracle and constant $\hat\mu$. $X_\lambda$. |
| `common/update.py` | Form (a) (26) loss; form (b) GRPO loss (token-normalised, length term, clip 1.0); "form (a) + norm clip 1" (C11). One AdamW step per agent. |
| `common/evaluate.py` | Greedy test evaluation per agent + router-argmax deployed accuracy + per-candidate grades + $\hat\mu$ logs. |
| `common/stats.py` | Prompt bootstrap of ratio-of-sums; t intervals; one-sided paired t; **exact sign-flip test over 2³⁰ patterns** (meet-in-the-middle on 2×2¹⁵ halves, or a vectorised Gray code); team bootstrap (10,000); leave-one-team-out best rate. |
| `toy/toy.py` | Instance generator; exact form-(a) moments (enumerate 27 joint actions × 3 router draws per slate, combine slates); MC form (b); Fig. 2 dose and sweep; Table 7 training (vectorised over 100 runs); Remark 3 bias over 40 systems. |
| `exp/calib.py` | Table 5. |
| `exp/train.py` | One entry point for S1/S2 GRPO-form policies and S3 plain-update runs. Logs everything (completion ids, nucleus, router scores, p, I, all grades, all signals). |
| `exp/measure.py` | Noise cells (S1, S2, SVAMP, T18): per prompt and agent, Gram + signals + exact router enumeration. Writes per-prompt records. |
| `exp/nine.py` | S4 team loop. Role-1 pool (12 answers per training problem, generated once). Final evaluation of 6 copies. |
| `analysis/*.py` | Tables 2, 4, 8–18, Figs. 2–4, A-TXT values. A second, independent implementation of every signal recomputes the logged advantages (the paper reports max error 6.1·10⁻¹⁶). |

### 4.2 Data flow per training update (Algorithm 1, with logging)

1. Pick the update's prompt (seeded permutation of the 512).
2. Generate m = 4 completions per agent with the recorded nucleus, then parse the answers.
3. Score every candidate with the router to get $s$, then $p_s$ and $p^{-i}_s$ per slate under the current τ and ε.
4. Draw $I_s$ (seeded) and grade the deployed candidate to get $G_s$. Grade all candidates offline for diagnostics only.
5. Compute the outcome models (learned $\hat\mu$ = sigmoid(s); agreement shares) and the signals $X_{i,s}$, using the router as it was *before* this rollout.
6. Take one actor step per agent (skipped during warm-up).
7. Push the 4 selected (prompt, candidate, agent, G, p_I) tuples into replay, then run 8 or 4 router replay minibatch steps.
8. Checkpoint adapters and router at the measurement updates. Evaluate at the evaluation updates.

### 4.3 Exact computation of κ (measurement cells)

For each prompt and agent:
1. Compute the 4×4 Gram $G^{\Psi}$ of $\Psi_{1..4}$.
2. Centre with $C_{ss}=1$, $C_{st}=-1/(m-1)$, giving $\tilde G=CG^{\Psi}C^\top$.
3. Form (a): $\lVert u\rVert^2=\frac{1}{m^2}X^\top\tilde GX$.
4. Take $\mathbb E_I$ by enumerating the 81 router draw combinations, weighted by $\prod_sp_{s,I_s}$.
5. Form (b): $\mathrm{Adv}=(X-\bar X)/\max(\mathrm{sd},10^{-6})$ and $\lVert u_b\rVert^2=\frac1{m^2}\mathrm{Adv}^\top G^\Psi\mathrm{Adv}$. Sequence-sum score; the literal choice is in §4.5.
6. κ = Σ over (cells, prompts, agents) of $\mathbb E_I\lVert u_X\rVert^2$ / the same for SR. Per agent, restrict to that agent.
7. $\lVert\mathbb E u\rVert^2$ comes from the split-half inner product of summed updates (unbiased), and tr Cov = $\mathbb E\lVert u\rVert^2-\lVert\mathbb Eu\rVert^2$. The paper reports the squared mean as < 0.1% of the second moment.
8. Intervals: bootstrap over prompts (resample within each list) of the ratio of sums.

### 4.4 Validation checks (run before any GPU-heavy study)

| # | Check | Pass criterion |
|---|---|---|
| V1 | Toy, exact: relative bias of every Table-1 "yes" signal (SR, prompt baseline, PL, PLo, DR with noisy, constant and true $\hat\mu$, H, $X_\lambda$, retention LOO, best baseline) | < 1e-10 |
| V2 | Toy, exact: W bias equals −E[Ψ(d−d̄)] (eq. 5) and is zero under a uniform router | equality to 1e-10 |
| V3 | DR conditional unbiasedness (Cor. 3): random p, μ̂, R; enumerate I | E[Δ̂]=Δ^rem to 1e-12. With a floored denominator max{p, c}, the equality fails (App. C.12). |
| V4 | H conditional mean (App. F): E[X^H \| A] = Δ^rem + Σ p^{-i}(g−μ̂^{-i}) | exact |
| V5 | $X_\lambda$: λ = 1 gives conditional mean Δ^rem; X_1 = DR when μ̂ = μ̂^{-i} | exact |
| V6 | Prop. 4(iii) three-term identity and Prop. 8 (28) on the toy with m = 4 | exact |
| V7 | Remark 3: agreement baseline dropping only $A^{(i)}_t$ gives non-zero bias of the centred update on random toy systems | median about 17% of ‖∇J‖ (distributional) |
| V8 | Nine-agent DR-agree closed form vs generic (20) with p = 1/9, p^{-i} = 1/8 | identical |
| V9 | $p^{-i}$ (App. E) sums to 1 over survivors; differs from renormalised $p$ when ε > 0 | exact |
| V10 | Exact-enumeration κ vs Monte Carlo over router draws (10⁴ draws, 5 prompts) | agree within MC error |
| V11 | Centred score has zero conditional mean on the recorded distribution. Uncentred ratio per agent on 16 prompts < 3% (paper's pipeline gate). Log nucleus-flip rates (paper: 0.4/0.8/2.5%). | gate as in paper |
| V12 | LoRA parameter count and dtype. bf16-bug replication: fraction of unchanged lora_A entries u = 25 → 150 for bf16 adapters | 24,313,856; about 81–83% unchanged (paper) |
| V13 | Frozen greedy accuracies with fp32 head: agents 1/2/3 = 676/809/735 of 1,319; router-after-warm-up deployed ≈ 0.593 | within ±0.02 before proceeding (prompts are reconstructed) |
| V14 | Exact sign-flip test vs brute force for n ≤ 20; one-sided paired t vs scipy | exact |
| V15 | Independent recomputation of all logged advantages from logged picks, rewards and answers | max error < 1e-12 |
| V16 | Answer extractor unit tests: `#### 1,234`, `$5.50`, `10-3` (→ −3 without `####`), truncated completions → reward 0 | all pass |

### 4.5 Details the paper leaves unspecified, and the most literal choice

| ID | Unspecified detail | Literal choice (document as a deviation if it changes) |
|---|---|---|
| U1 | Exact system prompts, few-shot solution texts, specialty keyword lists and message (prompt sets v1–v3) | Write v3-like prompts that follow the description word-for-word. Tune only wording, never content, until V13 holds. Freeze before any measured run. |
| U2 | Which 512 training problems (data seed); design/B/C/D lists | `data_seed=0`. Draw 512 from train \ {0, 2, 4}; design = first 256 of a seeded shuffle, B = rest. C and D = 2×256 drawn from the remaining 6,958. |
| U3 | Router hashing (token ids vs words, hash function), separate vs shared prompt/candidate tables, activation, init | Hash Llama tokenizer ids with `id mod 32768`. Two separate EmbeddingBag(32768, 64, mean) tables. Concatenate [prompt 64, candidate 64, agent 16] = 144 → Linear(144, 128) → ReLU → Linear(128, 1). PyTorch default init. |
| U4 | IPW-BCE weight formula with "propensity floor 0.05" and "weight clip 3.0" | w = min(1/max(p_I, 0.05), 3.0). Loss = mean_batch w·BCE(sigmoid(s), G). Replay sampled uniformly with replacement. |
| U5 | τ/ε anneal index: over all 150 updates (incl. warm-up) for S1/S2; over the 500 training updates for S3 (stated) | Linear in update index over [0, 150] for S1/S2. Over the 500 training updates for S3, held at 1.00/0.05 during warm-up. |
| U6 | Sign of the 0.02 length term in the GRPO form | Add +0.02·(mean sampled-token log-prob) to the *ascent* objective, so its expected gradient is +0.02∇E[1/T], as written. |
| U7 | GRPO-form κ in measurements (C11, Fig. 3 bottom, Fig. 2 b/c): token normalisation or not | Sequence-sum score with standardized advantages and no token normalisation. Also log the token-normalised variant. |
| U8 | Confirmation prompt lists ("three prompt lists") | B, C, D (new data; the design list was used to design H). |
| U9 | Policy signal for S2 (seeds 4–6) | SR, GRPO form, same as S1 ("three new policies", "shared-reward" lineage). |
| U10 | Whether S3/S4 adapters are fp32 | fp32 (fixed from the confirmation study on). |
| U11 | Toy instance generator | For each of 4–6 histories (uniform count): rewards Bernoulli(0.5), router scores N(0,1), initial policy logits N(0,1), histories uniform. Instance seeds 0–7. Step-size tuning instances seeds 100–107. |
| U12 | Toy step-size grids (4 points) | Adam {0.003, 0.01, 0.03, 0.1}; SGD {0.1, 0.3, 1, 3} (contain the chosen 0.03 / 1 and the exploratory 0.003). |
| U13 | Toy J*, initial J0 | J* = max over joint deterministic actions per history (multilinear ⇒ attained at a vertex). J0 = J at the initial logits. |
| U14 | SNR (Table 6, Fig. 2) | $\lVert\mathbb Eu\rVert^2/\operatorname{tr}\operatorname{Cov}(u)$ per instance, then mean/min/max (consistent with printed values). |
| U15 | RL / RLo estimator (toy: "enumeration over slate multisets"; GSM8K P2) | Toy: $q^{\rm ret}(N\setminus\{i\})=\sum_a\pi_i(a\mid H)\sum_jp_j(a,A^{(-i)})\hat\mu_j$ computed exactly. GSM8K: Monte Carlo over 8 extra independent completions of agent i, graded offline (diagnostic only). |
| U16 | Bootstrap: resamples, interval type | 10,000 resamples, percentile, prompts resampled within list (one resample per list, as stated for Table 4). |
| U17 | Table 15 "predicted" for T3 rows and the $\overline{\rm PL}$ signal | $\overline{\rm PL}=\sum_jp_jR^{(j)}-\sum_{j\ne i}p^{-i}_j\hat\mu^{-i}_j$ (PL without router noise). Predicted T3 = $\mathbb E[\frac{1}{m^2}\sum_s\tilde\omega_s(\beta^{X}_s-\beta^{\rm DRo}_s)^2]$ (baseline-mismatch difference). Flag as a guess. |
| U18 | Table 4 "squared propensity correction" feature; regression form | Feature for agent i on slate s = $((w_{iI}/p_I)(G-\hat\mu_I))^2$, computable without grading. OLS with intercept on pilot slates, per agent. Proxy floored at 0. |
| U19 | S4: warm-up and anneal with a uniform router; role-1 pool sampling; team seeds; $s_b$ | No warm-up. Role-1 pool sampled at role-1 settings (T 0.35, top-p 0.8). Team seeds 1001–1021 with a committed permutation to rates. $s_b$ = SD (ddof 1) of all 15 (or 9) gains of that role at that rate across signals and teams. |
| U20 | T18 "merged sampling replicates", "a shared-reward policy at update 25", "256 fresh prompts" | Use the S2 seed-4 checkpoint at u = 25 (adapters untouched, i.e. the base model). Team of K = 3r agents = r independent sampling streams per role. 256 prompts from train \ (512 ∪ C ∪ D). |
| U21 | SVAMP copy, 512 subset, exemplars | `ChilleD/SVAMP` train (700) → seeded 512 subset; measure 256. Prompts unchanged (GSM8K exemplars). Answer = numeric `Answer` field. |
| U22 | "scaling 32" | `lora_alpha=32` (effective scale 2). |
| U23 | Eval decode with KV cache in batches (padding side) | Left padding, fp32 head, greedy, max 128 new tokens. |

---

## 5. Single-A800 plan

Hardware: 1× A800 80 GB (Ampere, bf16).

**Throughput assumption: about 2× an A40 per job.** The A800 has roughly 2× the bf16 tensor throughput and 2.9× the memory bandwidth of an A40. The jobs are small-batch generation plus per-completion backward passes, so 2× is conservative.

**Concurrency:** training jobs use 12–24 completions per step and leave the GPU idle much of the time. 2–3 processes fit together in 80 GB (backbone 6.4 GB + adapters/optimizer < 2 GB + activations per process). Expected wall-clock gain is 1.5–2.5× on S3 and S4.

The phases are ordered cheapest first. All estimates are sequential A800-GPU-hours.

| Phase | Produces | Exact setting? | Est. A800-h | Paper A40-h |
|---|---|---|---|---|
| P0 Toy + analytics (CPU) | T0, T1 tests, T6, T7, Fig. 2 (top + sweeps), Remark 3, V1–V9, V14 | Exact procedure; instance generator unspecified (U11–U15) | 0 (CPU 2–6 h) | – |
| P1 Infrastructure + parity | V10–V13, V15–V16; frozen accuracies (676/809/735); prompt reconstruction iterations | – | 2–4 | – |
| P2 Length calibration | Table 5 (v3-like set only; v1/v2 rows not reproducible) | Prompts reconstructed | 0.5 | n/r |
| P3 First study (S1) | 3 SR GRPO policies (seeds 1–3, bf16 bug on agents 2/3) with checkpoints 25/88/150 → Table 8, T14, T15, T16, Fig. 3 (9 cells). Then GRPO training DR×3, DR-agree×3, W×3 (paper finished 2) → Table 12, Fig. 4. | Exact (incl. the bug) | 3 + 3 + 9 = **15** | 5.8 + 5.4 + n/r |
| P4 Confirmation (S2) + SVAMP | 3 fp32 SR policies (seeds 4–6), 18 cells → T2, T9, T10, T13 C1–C9, C11. Offline: Table 4 (CPU). SVAMP 2 cells + pipeline check → C10. Optional Qwen2.5-3B smoke (expected to fail the score check, as in the paper). | Exact | 3 + 8.5 + 1.5 (+1) = **13–14** | 16.9 + 6.2 |
| P5 Three-agent plain update (S3) | LR pilot (SR, 300 updates, lr 1e-5 and 5e-5) → 21 runs (7 seeds × SR/H/DR, 525 updates, evals at 250/500) → T11, T13 T1–T4, interim seeds 11–15 | Exact | 1.5 + 22 = **23.5** | 43.3 (+ pilot) |
| P6 Nine-agent (S4) | Role-1 pool (0.3); T18 measurement incl. answer-reading and learned-router variants (2); 21 teams (about 2.2 h each) → T3, T17, H1/H2, tuned gains, rate tolerance | Exact | 0.3 + 2 + 46 = **48** | about 84–105 |
| **Total** | every table and figure | | **about 102–105** (+15% contingency ≈ **120**) | about 180–200 |

**Per table / figure** (A800-h, including its share of shared policies):

| Item | Phase | A800-h |
|---|---|---|
| T0, T1, T6, T7, Fig. 2 | P0 | 0 |
| T5 | P2 | 0.5 |
| T8, T14, T15, T16, Fig. 3 | P3 (policies + 9 cells) | 6 |
| T12, Fig. 4 | P3 (9 GRPO training runs) | 9 |
| T2, T9, T10, T13 (C1–C9, C11) | P4 | 11.5 |
| T4 | P4 (logged slates, CPU) | 0 |
| C10 / SVAMP | P4 | 1.5–2.5 |
| T11, T13 (T1–T4) | P5 | 23.5 |
| T18 | P6 | 2.3 |
| T3, T17 | P6 | 46 |

**Cuts if the budget is short.** None is needed for the stated goal; listed in order of least damage.
1. S4 at the 15 test-rate teams only: −13 h. Loses Table 3/17 rows 4–5, the all-rate sensitivity p, and the tuned-rate and rate-tolerance estimates. H1/H2 stay intact.
2. S3 at seeds 11–15 only: −6.5 h. Matches the paper's interim analysis, not the final T1–T4.
3. S1 W at 2 seeds (as the paper): −1 h.
4. Fallback measurement precision: CountSketch at 2¹⁸ instead of 2²⁰ buckets when disk is short. A cell at 2²⁰ is about 6.4 GB in fp16. This only affects the tr Cov bootstrap of Table 15.

**Disk:** completion logs about 1 GB/run; sketches ≤ 6.4 GB per cell (S1 only, 9 cells ≈ 58 GB; S2 per-prompt Grams suffice); checkpoints about 0.3 GB each (3 adapters + router). Budget about 150 GB.

---

## 6. Download list (to be fetched by the user/operator, not done here)

| Item | Id | Size | Licence | Gated | Needed for |
|---|---|---|---|---|---|
| Backbone | `meta-llama/Llama-3.2-3B-Instruct` | 6.43 GB safetensors (4.97 + 1.46 GB), tokenizer.json 9.09 MB, small configs. Skip `original/` (duplicate consolidated weights). | Llama 3.2 Community License (`llama3.2`) + Acceptable Use Policy | **Yes.** The user must log in to Hugging Face, accept the licence on the model page ("agree to share your Hugging Face information") and provide a read token. We cannot accept it on their behalf. | everything except P0 |
| Dataset | `openai/gsm8k`, config `main` | ≈ 5.9 MB for the whole repo (both configs) | MIT | No | all GSM8K studies |
| Dataset | `ChilleD/SVAMP` (700 train / 300 test = 1,000; fields ID, Body, Question, Equation, Answer, Type) | ≈ 0.5 MB | MIT | No | C10 / SVAMP κ. Alternative: the original release by Patel et al. 2021 (`arkilpatel/SVAMP` on GitHub, MIT). The paper does not say which copy. |
| Optional model | `Qwen/Qwen2.5-3B-Instruct` | ≈ 6.18 GB (3.97 + 2.2 GB) | `qwen-research` (Qwen Research License) | No gate notice | only to re-attempt the failed C10 configuration. The paper reports nothing for it. |
| Software | torch (CUDA 11.8/12.x), transformers, peft, numpy, scipy; vllm optional (evaluation only) | – | – | – | – |

Total: ≈ 6.5 GB required, ≈ 12.7 GB with Qwen.

---

## 7. Alignment templates (fill `ours` and `diff`; `diff` = ours − reported for numbers, or ✓/✗ for verdicts)

Total template rows: 791 (722 from tables/figures, 69 text-only).

Rules for filling:
- For "x [lo, hi]" cells, put our point estimate and interval in `ours` and the point difference in `diff`.
- In `note`, say whether our point lies inside the paper's interval.
- For count cells such as "4/10" or "801, 742, 803", give ours in the same format.
- For verdict cells (held/failed), write ours and ✓ or ✗.
- Figure rows hold geometric read-outs: compare with a tolerance of ±0.01 (linear) or ±2% (log axes).
- T1 is checked as exact unit tests on the toy: put the measured relative bias in `ours`.

### A-T0 — Inline example table, Section 3.1 (unnumbered): two routed agents, router deploys agent 1 w.p. 0.8

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| (1, 1) · shared reward (mean) | 1.0 |  |  |  |
| (1, 1) · winner-take-all pays agent 1 | 0.8 |  |  |  |
| (1, 1) · agent 1's contribution | 0 |  |  |  |
| (1, 1) · displaced return | 0.8 |  |  |  |
| (1, 0) · shared reward (mean) | 0.8 |  |  |  |
| (1, 0) · winner-take-all pays agent 1 | 0.8 |  |  |  |
| (1, 0) · agent 1's contribution | 0.8 |  |  |  |
| (1, 0) · displaced return | 0 |  |  |  |
| (0, 1) · shared reward (mean) | 0.2 |  |  |  |
| (0, 1) · winner-take-all pays agent 1 | 0 |  |  |  |
| (0, 1) · agent 1's contribution | −0.8 |  |  |  |
| (0, 1) · displaced return | 0.8 |  |  |  |

### A-T1 — Table 1: Training signals for agent i in a routed layer

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| Winner-take-all (W) · Gradient-correct | no (Thm. 1) |  |  |  |
| Shared reward (SR) · Gradient-correct | yes |  |  |  |
| Shared, prompt baseline · Gradient-correct | yes (Lem. 1) |  |  |  |
| Retention residual · Gradient-correct | yes (Prop. 5) |  |  |  |
| Critic difference · Gradient-correct | not guaranteed |  |  |  |
| Retention leave-one-out · Gradient-correct | yes (Cor. 1) |  |  |  |
| Plug-in removal · Gradient-correct | yes (Cor. 2) |  |  |  |
| DR removal (DR, DR-agree) · Gradient-correct | yes (Cor. 4) |  |  |  |
| Hybrid (H) · Gradient-correct | yes (Cor. 5) |  |  |  |
| Best baseline · Gradient-correct | yes (Prop. 4) |  |  |  |

### A-T2 — Table 2: Gradient noise relative to shared reward, κ(X) (confirmation cells)

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| W (biased) · update 25 | 0.59 [0.56, 0.63] |  |  |  |
| W (biased) · update 150 | 0.60 [0.56, 0.64] |  |  |  |
| H · update 25 | 0.66 [0.63, 0.70] |  |  |  |
| H · update 150 | 0.80 [0.76, 0.83] |  |  |  |
| DR · update 25 | 1.90 [1.75, 2.07] |  |  |  |
| DR · update 150 | 15.4 [13.7, 17.4] |  |  |  |
| DRo∗ · update 25 | 0.26 [0.25, 0.27] |  |  |  |
| DRo∗ · update 150 | 0.48 [0.45, 0.51] |  |  |  |

### A-T3 — Table 3: Nine-agent teams: mean accuracy gain over the untrained agent, and collapsed copies

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| 5·10^−6 · Teams | 5 |  |  |  |
| 5·10^−6 · Mean gain SR | +0.003 |  |  |  |
| 5·10^−6 · Mean gain W | +0.021 |  |  |  |
| 5·10^−6 · Mean gain DR-agree | +0.046 |  |  |  |
| 5·10^−6 · Collapsed SR | 0/10 |  |  |  |
| 5·10^−6 · Collapsed W | 0/10 |  |  |  |
| 5·10^−6 · Collapsed DR-agree | 0/10 |  |  |  |
| 10^−5 † · Teams | 5 |  |  |  |
| 10^−5 † · Mean gain SR | +0.028 |  |  |  |
| 10^−5 † · Mean gain W | +0.065 |  |  |  |
| 10^−5 † · Mean gain DR-agree | +0.049 |  |  |  |
| 10^−5 † · Collapsed SR | 0/10 |  |  |  |
| 10^−5 † · Collapsed W | 0/10 |  |  |  |
| 10^−5 † · Collapsed DR-agree | 0/10 |  |  |  |
| 2·10^−5 · Teams | 5 |  |  |  |
| 2·10^−5 · Mean gain SR | −0.117 |  |  |  |
| 2·10^−5 · Mean gain W | +0.024 |  |  |  |
| 2·10^−5 · Mean gain DR-agree | +0.083 |  |  |  |
| 2·10^−5 · Collapsed SR | 4/10 |  |  |  |
| 2·10^−5 · Collapsed W | 1/10 |  |  |  |
| 2·10^−5 · Collapsed DR-agree | 0/10 |  |  |  |
| 4·10^−5 · Teams | 3 |  |  |  |
| 4·10^−5 · Mean gain SR | −0.452 |  |  |  |
| 4·10^−5 · Mean gain W | −0.109 |  |  |  |
| 4·10^−5 · Mean gain DR-agree | −0.075 |  |  |  |
| 4·10^−5 · Collapsed SR | 6/6 |  |  |  |
| 4·10^−5 · Collapsed W | 3/6 |  |  |  |
| 4·10^−5 · Collapsed DR-agree | 3/6 |  |  |  |
| 8·10^−5 · Teams | 3 |  |  |  |
| 8·10^−5 · Mean gain SR | −0.584 |  |  |  |
| 8·10^−5 · Mean gain W | −0.560 |  |  |  |
| 8·10^−5 · Mean gain DR-agree | −0.497 |  |  |  |
| 8·10^−5 · Collapsed SR | 6/6 |  |  |  |
| 8·10^−5 · Collapsed W | 6/6 |  |  |  |
| 8·10^−5 · Collapsed DR-agree | 5/6 |  |  |  |

### A-T4 — Table 4: Allocating exact evaluations on logged slates: risk relative to uniform allocation at the same budget B

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| DR (learned model) · B=0.10 oracle | 0.07 |  |  |  |
| DR (learned model) · B=0.10 feasible | 0.50 |  |  |  |
| DR (learned model) · B=0.25 oracle | 0.05 |  |  |  |
| DR (learned model) · B=0.25 leverage | 0.90 |  |  |  |
| DR (learned model) · B=0.25 pilot, no feature | 1.00 |  |  |  |
| DR (learned model) · B=0.25 feasible | 0.24 |  |  |  |
| DR (learned model) · B=0.50 oracle | 0.02 |  |  |  |
| DR (learned model) · B=0.50 feasible | 0.12 |  |  |  |
| DR (agreement model) · B=0.10 oracle | 0.03 |  |  |  |
| DR (agreement model) · B=0.10 feasible | 0.32 |  |  |  |
| DR (agreement model) · B=0.25 oracle | 0.01 |  |  |  |
| DR (agreement model) · B=0.25 leverage | 0.74 |  |  |  |
| DR (agreement model) · B=0.25 pilot, no feature | 0.84 |  |  |  |
| DR (agreement model) · B=0.25 feasible | 0.17 |  |  |  |
| DR (agreement model) · B=0.50 oracle | 0.00 |  |  |  |
| DR (agreement model) · B=0.50 feasible | 0.07 |  |  |  |
| Plug-in (learned model) · B=0.10 oracle | 0.48 |  |  |  |
| Plug-in (learned model) · B=0.10 feasible | 0.75 |  |  |  |
| Plug-in (learned model) · B=0.25 oracle | 0.38 |  |  |  |
| Plug-in (learned model) · B=0.25 leverage | 0.67 |  |  |  |
| Plug-in (learned model) · B=0.25 pilot, no feature | 0.82 |  |  |  |
| Plug-in (learned model) · B=0.25 feasible | 0.65 |  |  |  |
| Plug-in (learned model) · B=0.50 oracle | 0.18 |  |  |  |
| Plug-in (learned model) · B=0.50 feasible | 0.43 |  |  |  |
| Plug-in (agreement model) · B=0.10 oracle | 0.38 |  |  |  |
| Plug-in (agreement model) · B=0.10 feasible | 0.66 |  |  |  |
| Plug-in (agreement model) · B=0.25 oracle | 0.27 |  |  |  |
| Plug-in (agreement model) · B=0.25 leverage | 0.71 |  |  |  |
| Plug-in (agreement model) · B=0.25 pilot, no feature | 0.86 |  |  |  |
| Plug-in (agreement model) · B=0.25 feasible | 0.55 |  |  |  |
| Plug-in (agreement model) · B=0.50 oracle | 0.09 |  |  |  |
| Plug-in (agreement model) · B=0.50 feasible | 0.36 |  |  |  |

### A-T5 — Table 5: Length calibration, agent 1/2/3

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| v1 · 96 · Greedy accuracy at cap L (a1/a2/a3) | 0.438/0.164/0.273 |  |  |  |
| v1 · 96 · Sampled truncation (a1/a2/a3) | 0.037/0.393/0.127 |  |  |  |
| v1 · 96 · Answer parsed, finished (a1/a2/a3) | 0.996/0.633/1.000 |  |  |  |
| v1 · 128 · Greedy accuracy at cap L (a1/a2/a3) | 0.465/0.285/0.324 |  |  |  |
| v1 · 128 · Sampled truncation (a1/a2/a3) | 0.012/0.211/0.064 |  |  |  |
| v1 · 128 · Answer parsed, finished (a1/a2/a3) | 0.996/0.726/1.000 |  |  |  |
| v1 · 160 · Greedy accuracy at cap L (a1/a2/a3) | 0.465/0.355/0.344 |  |  |  |
| v1 · 160 · Sampled truncation (a1/a2/a3) | 0.002/0.105/0.039 |  |  |  |
| v1 · 160 · Answer parsed, finished (a1/a2/a3) | 0.996/0.761/1.000 |  |  |  |
| v1 · 256 · Greedy accuracy at cap L (a1/a2/a3) | 0.465/0.422/0.359 |  |  |  |
| v1 · 256 · Sampled truncation (a1/a2/a3) | 0.000/0.008/0.010 |  |  |  |
| v1 · 256 · Answer parsed, finished (a1/a2/a3) | 0.996/0.796/1.000 |  |  |  |
| v1 · 512 · Greedy accuracy at cap L (a1/a2/a3) | 0.465/0.426/0.363 |  |  |  |
| v1 · 512 · Sampled truncation (a1/a2/a3) | 0.000/0.000/0.004 |  |  |  |
| v1 · 512 · Answer parsed, finished (a1/a2/a3) | 0.996/0.801/1.000 |  |  |  |
| v2 · 96 · Greedy accuracy at cap L (a1/a2/a3) | 0.410/0.211/0.129 |  |  |  |
| v2 · 96 · Sampled truncation (a1/a2/a3) | 0.146/0.572/0.020 |  |  |  |
| v2 · 96 · Answer parsed, finished (a1/a2/a3) | 0.935/0.966/1.000 |  |  |  |
| v2 · 128 · Greedy accuracy at cap L (a1/a2/a3) | 0.469/0.379/0.129 |  |  |  |
| v2 · 128 · Sampled truncation (a1/a2/a3) | 0.082/0.357/0.008 |  |  |  |
| v2 · 128 · Answer parsed, finished (a1/a2/a3) | 0.941/0.979/1.000 |  |  |  |
| v2 · 160 · Greedy accuracy at cap L (a1/a2/a3) | 0.496/0.504/0.129 |  |  |  |
| v2 · 160 · Sampled truncation (a1/a2/a3) | 0.035/0.186/0.000 |  |  |  |
| v2 · 160 · Answer parsed, finished (a1/a2/a3) | 0.944/0.985/1.000 |  |  |  |
| v2 · 256 · Greedy accuracy at cap L (a1/a2/a3) | 0.504/0.609/0.129 |  |  |  |
| v2 · 256 · Sampled truncation (a1/a2/a3) | 0.002/0.025/0.000 |  |  |  |
| v2 · 256 · Answer parsed, finished (a1/a2/a3) | 0.945/0.988/1.000 |  |  |  |
| v2 · 512 · Greedy accuracy at cap L (a1/a2/a3) | 0.504/0.629/0.129 |  |  |  |
| v2 · 512 · Sampled truncation (a1/a2/a3) | 0.000/0.006/0.000 |  |  |  |
| v2 · 512 · Answer parsed, finished (a1/a2/a3) | 0.945/0.988/1.000 |  |  |  |
| v3 · 96 · Greedy accuracy at cap L (a1/a2/a3) | 0.531/0.605/0.555 |  |  |  |
| v3 · 96 · Sampled truncation (a1/a2/a3) | 0.016/0.055/0.045 |  |  |  |
| v3 · 96 · Answer parsed, finished (a1/a2/a3) | 1.000/0.987/1.000 |  |  |  |
| v3 · 128 † · Greedy accuracy at cap L (a1/a2/a3) | 0.531/0.633/0.562 |  |  |  |
| v3 · 128 † · Sampled truncation (a1/a2/a3) | 0.006/0.020/0.018 |  |  |  |
| v3 · 128 † · Answer parsed, finished (a1/a2/a3) | 1.000/0.988/1.000 |  |  |  |
| v3 · 160 · Greedy accuracy at cap L (a1/a2/a3) | 0.531/0.641/0.562 |  |  |  |
| v3 · 160 · Sampled truncation (a1/a2/a3) | 0.004/0.004/0.012 |  |  |  |
| v3 · 160 · Answer parsed, finished (a1/a2/a3) | 1.000/0.988/1.000 |  |  |  |
| v3 · 256 · Greedy accuracy at cap L (a1/a2/a3) | 0.531/0.645/0.562 |  |  |  |
| v3 · 256 · Sampled truncation (a1/a2/a3) | 0.002/0.002/0.004 |  |  |  |
| v3 · 256 · Answer parsed, finished (a1/a2/a3) | 1.000/0.988/1.000 |  |  |  |
| v3 · 512 · Greedy accuracy at cap L (a1/a2/a3) | 0.531/0.645/0.562 |  |  |  |
| v3 · 512 · Sampled truncation (a1/a2/a3) | 0.002/0.002/0.002 |  |  |  |
| v3 · 512 · Answer parsed, finished (a1/a2/a3) | 1.000/0.988/1.000 |  |  |  |

### A-T6 — Table 6: Toy system: mean and [min, max] over eight instances

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| SR · rel. bias (a) | 0 [0, 0] |  |  |  |
| SR · var/SR (a) | 1.00 [1.00, 1.00] |  |  |  |
| SR · SNR (a) | 0.026 [0.012, 0.046] |  |  |  |
| SR · var/SR (b) | 1.00 [1.00, 1.00] |  |  |  |
| SR · SNR (b) | 0.026 [0.012, 0.046] |  |  |  |
| W · rel. bias (a) | 0.79 [0.32, 1.54] |  |  |  |
| W · var/SR (a) | 1.06 [0.62, 1.90] |  |  |  |
| W · SNR (a) | 0.054 [0.031, 0.103] |  |  |  |
| W · var/SR (b) | 1.05 [0.63, 1.83] |  |  |  |
| W · SNR (b) | 0.054 [0.031, 0.104] |  |  |  |
| PL · rel. bias (a) | 0 [0, 0] |  |  |  |
| PL · var/SR (a) | 0.93 [0.83, 1.01] |  |  |  |
| PL · SNR (a) | 0.028 [0.012, 0.055] |  |  |  |
| PL · var/SR (b) | 1.69 [1.13, 2.76] |  |  |  |
| PL · SNR (b) | 0.019 [0.005, 0.047] |  |  |  |
| PLo · rel. bias (a) | 0 [0, 0] |  |  |  |
| PLo · var/SR (a) | 0.91 [0.85, 0.96] |  |  |  |
| PLo · SNR (a) | 0.029 [0.012, 0.054] |  |  |  |
| PLo · var/SR (b) | 1.41 [1.09, 1.74] |  |  |  |
| PLo · SNR (b) | 0.022 [0.008, 0.047] |  |  |  |
| DR, noisy μ̂ · rel. bias (a) | 0 [0, 0] |  |  |  |
| DR, noisy μ̂ · var/SR (a) | 0.47 [0.32, 0.80] |  |  |  |
| DR, noisy μ̂ · SNR (a) | 0.061 [0.015, 0.120] |  |  |  |
| DR, noisy μ̂ · var/SR (b) | 2.32 [1.42, 3.97] |  |  |  |
| DR, noisy μ̂ · SNR (b) | 0.067 [0.029, 0.122] |  |  |  |
| DR, constant μ̂ · rel. bias (a) | 0 [0, 0] |  |  |  |
| DR, constant μ̂ · var/SR (a) | 1.49 [0.66, 4.28] |  |  |  |
| DR, constant μ̂ · SNR (a) | 0.027 [0.003, 0.069] |  |  |  |
| DR, constant μ̂ · var/SR (b) | 2.07 [1.33, 3.45] |  |  |  |
| DR, constant μ̂ · SNR (b) | 0.030 [0.014, 0.062] |  |  |  |
| DRo · rel. bias (a) | 0 [0, 0] |  |  |  |
| DRo · var/SR (a) | 0.29 [0.23, 0.35] |  |  |  |
| DRo · SNR (a) | 0.090 [0.039, 0.156] |  |  |  |
| DRo · var/SR (b) | 2.26 [1.52, 3.14] |  |  |  |
| DRo · SNR (b) | 0.087 [0.057, 0.144] |  |  |  |
| RL · rel. bias (a) | 0 [0, 0] |  |  |  |
| RL · var/SR (a) | 0.88 [0.83, 0.92] |  |  |  |
| RL · SNR (a) | 0.030 [0.013, 0.055] |  |  |  |
| RL · var/SR (b) | 1.91 [1.19, 3.30] |  |  |  |
| RL · SNR (b) | 0.038 [0.024, 0.066] |  |  |  |
| RLo · rel. bias (a) | 0 [0, 0] |  |  |  |
| RLo · var/SR (a) | 0.85 [0.80, 0.88] |  |  |  |
| RLo · SNR (a) | 0.031 [0.014, 0.057] |  |  |  |
| RLo · var/SR (b) | 1.76 [1.20, 2.46] |  |  |  |
| RLo · SNR (b) | 0.045 [0.028, 0.073] |  |  |  |

### A-F2top — Figure 2 (top): toy system, variance/SNR relative to SR against outcome-model error E[(μ̂_I − R_I)^2] — points read from SVG geometry, format (error, ratio)
_Reported values here are read from figure geometry (≈); align within the stated read-out precision._

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| (a) RLOO form: trCov/trCov(S) · DR, Gaussian μ̂ noise σ≤0.6 (13 pts) · Points ≈ (x = μ̂ error, y = ratio to S) | (0.000, 0.29); (0.001, 0.29); (0.005, 0.31); (0.012, 0.33); (0.022, 0.37); (0.034, 0.42); (0.048, 0.47); (0.066, 0.54); (0.083, 0.61); (0.103, 0.68); (0.120, 0.75); (0.138, 0.81); (0.155, 0.85) |  |  |  |
| (a) RLOO form: trCov/trCov(S) · DR, noise extension σ∈{0.8,1,1.5,2,3} · Points ≈ (x = μ̂ error, y = ratio to S) | (0.217, 0.99); (0.268, 1.12); (0.345, 1.38); (0.383, 1.57); (0.422, 1.84) |  |  |  |
| (a) RLOO form: trCov/trCov(S) · PL, Gaussian μ̂ noise σ≤0.6 · Points ≈ (x = μ̂ error, y = ratio to S) | (0.000, 0.91); (0.001, 0.90); (0.005, 0.90); (0.012, 0.90); (0.022, 0.90); (0.034, 0.91); (0.048, 0.93); (0.066, 0.95); (0.083, 0.97); (0.103, 1.00); (0.120, 1.02); (0.138, 1.04); (0.155, 1.06) |  |  |  |
| (a) RLOO form: trCov/trCov(S) · PL, noise extension · Points ≈ (x = μ̂ error, y = ratio to S) | (0.217, 1.15); (0.268, 1.22); (0.345, 1.33); (0.383, 1.38); (0.422, 1.44) |  |  |  |
| (a) RLOO form: trCov/trCov(S) · RL, Gaussian μ̂ noise σ≤0.6 · Points ≈ (x = μ̂ error, y = ratio to S) | (0.000, 0.85); (0.001, 0.85); (0.005, 0.85); (0.012, 0.86); (0.022, 0.86); (0.034, 0.87); (0.048, 0.88); (0.066, 0.90); (0.083, 0.91); (0.103, 0.93); (0.120, 0.94); (0.138, 0.96); (0.155, 0.97) |  |  |  |
| (a) RLOO form: trCov/trCov(S) · RL, noise extension · Points ≈ (x = μ̂ error, y = ratio to S) | (0.217, 1.03); (0.268, 1.08); (0.345, 1.14); (0.383, 1.17); (0.422, 1.21) |  |  |  |
| (a) RLOO form: trCov/trCov(S) · DR, shrinkage μ̂=(1−λ)R+λ/2 · Points ≈ (x = μ̂ error, y = ratio to S) | (0.000, 0.29); (0.010, 0.34); (0.040, 0.48); (0.090, 0.72); (0.160, 1.06); (0.250, 1.49) |  |  |  |
| (b) GRPO form: trCov/trCov(S) · DR, Gaussian μ̂ noise σ≤0.6 (13 pts) · Points ≈ (x = μ̂ error, y = ratio to S) | (0.000, 2.26); (0.001, 2.43); (0.005, 2.41); (0.012, 2.38); (0.022, 2.36); (0.034, 2.34); (0.048, 2.32); (0.066, 2.30); (0.084, 2.29); (0.103, 2.28); (0.120, 2.27); (0.138, 2.26); (0.155, 2.25) |  |  |  |
| (b) GRPO form: trCov/trCov(S) · DR, noise extension σ∈{0.8,1,1.5,2,3} · Points ≈ (x = μ̂ error, y = ratio to S) | (0.217, 2.22); (0.268, 2.20); (0.345, 2.17); (0.383, 2.16); (0.422, 2.15) |  |  |  |
| (b) GRPO form: trCov/trCov(S) · PL, Gaussian μ̂ noise σ≤0.6 · Points ≈ (x = μ̂ error, y = ratio to S) | (0.000, 1.41); (0.001, 1.69); (0.005, 1.69); (0.012, 1.69); (0.022, 1.69); (0.034, 1.69); (0.048, 1.69); (0.066, 1.69); (0.084, 1.68); (0.103, 1.68); (0.120, 1.68); (0.138, 1.68); (0.155, 1.68) |  |  |  |
| (b) GRPO form: trCov/trCov(S) · PL, noise extension · Points ≈ (x = μ̂ error, y = ratio to S) | (0.217, 1.67); (0.268, 1.67); (0.345, 1.67); (0.383, 1.66); (0.422, 1.65) |  |  |  |
| (b) GRPO form: trCov/trCov(S) · RL, Gaussian μ̂ noise σ≤0.6 · Points ≈ (x = μ̂ error, y = ratio to S) | (0.000, 1.76); (0.001, 1.94); (0.005, 1.93); (0.012, 1.93); (0.022, 1.92); (0.034, 1.92); (0.048, 1.92); (0.066, 1.91); (0.084, 1.91); (0.103, 1.91); (0.120, 1.91); (0.138, 1.91); (0.155, 1.91) |  |  |  |
| (b) GRPO form: trCov/trCov(S) · RL, noise extension · Points ≈ (x = μ̂ error, y = ratio to S) | (0.217, 1.90); (0.268, 1.90); (0.345, 1.90); (0.383, 1.90); (0.422, 1.89) |  |  |  |
| (b) GRPO form: trCov/trCov(S) · DR, shrinkage μ̂=(1−λ)R+λ/2 · Points ≈ (x = μ̂ error, y = ratio to S) | (0.000, 2.26); (0.010, 2.30); (0.040, 2.19); (0.090, 2.16); (0.160, 2.14); (0.250, 2.07) |  |  |  |
| (c, printed '(b)') GRPO form: SNR/SNR(S) · DR, Gaussian μ̂ noise σ≤0.6 (13 pts) · Points ≈ (x = μ̂ error, y = ratio to S) | (0.000, 3.63); (0.001, 3.31); (0.006, 3.20); (0.012, 3.08); (0.022, 2.95); (0.034, 2.82); (0.049, 2.69); (0.066, 2.56); (0.084, 2.44); (0.103, 2.34); (0.120, 2.26); (0.138, 2.19); (0.155, 2.12) |  |  |  |
| (c, printed '(b)') GRPO form: SNR/SNR(S) · DR, noise extension σ∈{0.8,1,1.5,2,3} · Points ≈ (x = μ̂ error, y = ratio to S) | (0.217, 1.90); (0.268, 1.74); (0.345, 1.51); (0.383, 1.39); (0.422, 1.28) |  |  |  |
| (c, printed '(b)') GRPO form: SNR/SNR(S) · PL, Gaussian μ̂ noise σ≤0.6 · Points ≈ (x = μ̂ error, y = ratio to S) | (0.000, 0.81); (0.001, 0.71); (0.006, 0.71); (0.012, 0.71); (0.022, 0.71); (0.034, 0.70); (0.049, 0.70); (0.066, 0.69); (0.084, 0.68); (0.103, 0.67); (0.120, 0.66); (0.138, 0.66); (0.155, 0.65) |  |  |  |
| (c, printed '(b)') GRPO form: SNR/SNR(S) · PL, noise extension · Points ≈ (x = μ̂ error, y = ratio to S) | (0.217, 0.63); (0.268, 0.62); (0.345, 0.58); (0.383, 0.57); (0.422, 0.55) |  |  |  |
| (c, printed '(b)') GRPO form: SNR/SNR(S) · RL, Gaussian μ̂ noise σ≤0.6 · Points ≈ (x = μ̂ error, y = ratio to S) | (0.000, 1.84); (0.001, 1.66); (0.006, 1.64); (0.012, 1.62); (0.022, 1.60); (0.034, 1.57); (0.049, 1.54); (0.066, 1.50); (0.084, 1.47); (0.103, 1.44); (0.120, 1.41); (0.138, 1.39); (0.155, 1.36) |  |  |  |
| (c, printed '(b)') GRPO form: SNR/SNR(S) · RL, noise extension · Points ≈ (x = μ̂ error, y = ratio to S) | (0.217, 1.28); (0.268, 1.24); (0.345, 1.16); (0.383, 1.11); (0.422, 1.09) |  |  |  |
| (c, printed '(b)') GRPO form: SNR/SNR(S) · DR, shrinkage μ̂=(1−λ)R+λ/2 · Points ≈ (x = μ̂ error, y = ratio to S) | (0.000, 3.63); (0.010, 2.84); (0.040, 2.13); (0.090, 1.59); (0.160, 1.35); (0.250, 1.14) |  |  |  |

### A-F2bot — Figure 2 (bottom): toy system, sweeps over router temperature τ and exploration ε (log y-axis, ratio to S) — read from SVG geometry
_Reported values here are read from figure geometry (≈); align within the stated read-out precision._

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| (a) RLOO trCov/trCov(S) · τ ∈ {0.3,0.5,0.7,1}, ε=0.03 · DR (noisy μ̂) · Values ≈ at the 4 sweep points | 1.80, 0.72, 0.47, 0.35 |  |  |  |
| (a) RLOO trCov/trCov(S) · τ ∈ {0.3,0.5,0.7,1}, ε=0.03 · DRo · Values ≈ at the 4 sweep points | 0.49, 0.36, 0.29, 0.23 |  |  |  |
| (a) RLOO trCov/trCov(S) · τ ∈ {0.3,0.5,0.7,1}, ε=0.03 · DR (const. μ̂) · Values ≈ at the 4 sweep points | 7.95, 2.86, 1.49, 0.93 |  |  |  |
| (a) RLOO trCov/trCov(S) · τ ∈ {0.3,0.5,0.7,1}, ε=0.03 · PL · Values ≈ at the 4 sweep points | 0.92, 0.92, 0.93, 0.94 |  |  |  |
| (a) RLOO trCov/trCov(S) · τ ∈ {0.3,0.5,0.7,1}, ε=0.03 · PLo · Values ≈ at the 4 sweep points | 0.88, 0.90, 0.91, 0.91 |  |  |  |
| (a) RLOO trCov/trCov(S) · τ ∈ {0.3,0.5,0.7,1}, ε=0.03 · RL · Values ≈ at the 4 sweep points | 0.84, 0.87, 0.88, 0.90 |  |  |  |
| (a) RLOO trCov/trCov(S) · τ ∈ {0.3,0.5,0.7,1}, ε=0.03 · RLo · Values ≈ at the 4 sweep points | 0.78, 0.82, 0.85, 0.87 |  |  |  |
| (a) RLOO trCov/trCov(S) · τ ∈ {0.3,0.5,0.7,1}, ε=0.03 · W · Values ≈ at the 4 sweep points | 1.41, 1.20, 1.06, 0.95 |  |  |  |
| (b) GRPO trCov/trCov(S) · τ ∈ {0.3,0.5,0.7,1}, ε=0.03 · DR (noisy μ̂) · Values ≈ at the 4 sweep points | 2.77, 2.49, 2.32, 2.15 |  |  |  |
| (b) GRPO trCov/trCov(S) · τ ∈ {0.3,0.5,0.7,1}, ε=0.03 · DRo · Values ≈ at the 4 sweep points | 2.58, 2.38, 2.26, 2.15 |  |  |  |
| (b) GRPO trCov/trCov(S) · τ ∈ {0.3,0.5,0.7,1}, ε=0.03 · DR (const. μ̂) · Values ≈ at the 4 sweep points | 2.61, 2.27, 2.06, 1.88 |  |  |  |
| (b) GRPO trCov/trCov(S) · τ ∈ {0.3,0.5,0.7,1}, ε=0.03 · PL · Values ≈ at the 4 sweep points | 2.01, 1.81, 1.68, 1.57 |  |  |  |
| (b) GRPO trCov/trCov(S) · τ ∈ {0.3,0.5,0.7,1}, ε=0.03 · PLo · Values ≈ at the 4 sweep points | 1.64, 1.50, 1.41, 1.33 |  |  |  |
| (b) GRPO trCov/trCov(S) · τ ∈ {0.3,0.5,0.7,1}, ε=0.03 · RL · Values ≈ at the 4 sweep points | 2.38, 2.08, 1.91, 1.76 |  |  |  |
| (b) GRPO trCov/trCov(S) · τ ∈ {0.3,0.5,0.7,1}, ε=0.03 · RLo · Values ≈ at the 4 sweep points | 2.12, 1.89, 1.76, 1.64 |  |  |  |
| (b) GRPO trCov/trCov(S) · τ ∈ {0.3,0.5,0.7,1}, ε=0.03 · W · Values ≈ at the 4 sweep points | 1.37, 1.18, 1.05, 0.94 |  |  |  |
| (c, printed '(b)') GRPO SNR/SNR(S) · τ ∈ {0.3,0.5,0.7,1}, ε=0.03 · DR (noisy μ̂) · Values ≈ at the 4 sweep points | 1.75, 2.24, 2.66, 3.07 |  |  |  |
| (c, printed '(b)') GRPO SNR/SNR(S) · τ ∈ {0.3,0.5,0.7,1}, ε=0.03 · DRo · Values ≈ at the 4 sweep points | 2.27, 3.01, 3.60, 4.15 |  |  |  |
| (c, printed '(b)') GRPO SNR/SNR(S) · τ ∈ {0.3,0.5,0.7,1}, ε=0.03 · DR (const. μ̂) · Values ≈ at the 4 sweep points | 1.08, 1.10, 1.14, 1.23 |  |  |  |
| (c, printed '(b)') GRPO SNR/SNR(S) · τ ∈ {0.3,0.5,0.7,1}, ε=0.03 · PL · Values ≈ at the 4 sweep points | 0.63, 0.67, 0.70, 0.72 |  |  |  |
| (c, printed '(b)') GRPO SNR/SNR(S) · τ ∈ {0.3,0.5,0.7,1}, ε=0.03 · PLo · Values ≈ at the 4 sweep points | 0.73, 0.78, 0.81, 0.84 |  |  |  |
| (c, printed '(b)') GRPO SNR/SNR(S) · τ ∈ {0.3,0.5,0.7,1}, ε=0.03 · RL · Values ≈ at the 4 sweep points | 1.21, 1.39, 1.52, 1.63 |  |  |  |
| (c, printed '(b)') GRPO SNR/SNR(S) · τ ∈ {0.3,0.5,0.7,1}, ε=0.03 · RLo · Values ≈ at the 4 sweep points | 1.35, 1.63, 1.82, 1.99 |  |  |  |
| (c, printed '(b)') GRPO SNR/SNR(S) · τ ∈ {0.3,0.5,0.7,1}, ε=0.03 · W · Values ≈ at the 4 sweep points | 1.98, 2.10, 2.12, 2.07 |  |  |  |
| (a) RLOO trCov/trCov(S) · ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 · DR (noisy μ̂) · Values ≈ at the 4 sweep points | 0.49, 0.47, 0.42, 0.33 |  |  |  |
| (a) RLOO trCov/trCov(S) · ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 · DRo · Values ≈ at the 4 sweep points | 0.30, 0.29, 0.27, 0.22 |  |  |  |
| (a) RLOO trCov/trCov(S) · ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 · DR (const. μ̂) · Values ≈ at the 4 sweep points | 1.70, 1.49, 1.16, 0.83 |  |  |  |
| (a) RLOO trCov/trCov(S) · ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 · PL · Values ≈ at the 4 sweep points | 0.93, 0.93, 0.93, 0.94 |  |  |  |
| (a) RLOO trCov/trCov(S) · ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 · PLo · Values ≈ at the 4 sweep points | 0.91, 0.91, 0.91, 0.92 |  |  |  |
| (a) RLOO trCov/trCov(S) · ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 · RL · Values ≈ at the 4 sweep points | 0.88, 0.88, 0.89, 0.90 |  |  |  |
| (a) RLOO trCov/trCov(S) · ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 · RLo · Values ≈ at the 4 sweep points | 0.85, 0.85, 0.86, 0.87 |  |  |  |
| (a) RLOO trCov/trCov(S) · ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 · W · Values ≈ at the 4 sweep points | 1.08, 1.06, 1.02, 0.91 |  |  |  |
| (b) GRPO trCov/trCov(S) · ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 · DR (noisy μ̂) · Values ≈ at the 4 sweep points | 2.34, 2.31, 2.24, 2.07 |  |  |  |
| (b) GRPO trCov/trCov(S) · ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 · DRo · Values ≈ at the 4 sweep points | 2.27, 2.26, 2.20, 2.08 |  |  |  |
| (b) GRPO trCov/trCov(S) · ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 · DR (const. μ̂) · Values ≈ at the 4 sweep points | 2.09, 2.06, 1.98, 1.80 |  |  |  |
| (b) GRPO trCov/trCov(S) · ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 · PL · Values ≈ at the 4 sweep points | 1.70, 1.68, 1.63, 1.53 |  |  |  |
| (b) GRPO trCov/trCov(S) · ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 · PLo · Values ≈ at the 4 sweep points | 1.42, 1.41, 1.37, 1.30 |  |  |  |
| (b) GRPO trCov/trCov(S) · ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 · RL · Values ≈ at the 4 sweep points | 1.93, 1.91, 1.84, 1.70 |  |  |  |
| (b) GRPO trCov/trCov(S) · ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 · RLo · Values ≈ at the 4 sweep points | 1.77, 1.75, 1.70, 1.58 |  |  |  |
| (b) GRPO trCov/trCov(S) · ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 · W · Values ≈ at the 4 sweep points | 1.07, 1.05, 1.01, 0.91 |  |  |  |
| (c, printed '(b)') GRPO SNR/SNR(S) · ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 · DR (noisy μ̂) · Values ≈ at the 4 sweep points | 2.61, 2.66, 2.81, 3.15 |  |  |  |
| (c, printed '(b)') GRPO SNR/SNR(S) · ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 · DRo · Values ≈ at the 4 sweep points | 3.52, 3.59, 3.82, 4.35 |  |  |  |
| (c, printed '(b)') GRPO SNR/SNR(S) · ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 · DR (const. μ̂) · Values ≈ at the 4 sweep points | 1.14, 1.14, 1.16, 1.23 |  |  |  |
| (c, printed '(b)') GRPO SNR/SNR(S) · ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 · PL · Values ≈ at the 4 sweep points | 0.69, 0.70, 0.71, 0.73 |  |  |  |
| (c, printed '(b)') GRPO SNR/SNR(S) · ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 · PLo · Values ≈ at the 4 sweep points | 0.80, 0.81, 0.82, 0.85 |  |  |  |
| (c, printed '(b)') GRPO SNR/SNR(S) · ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 · RL · Values ≈ at the 4 sweep points | 1.51, 1.52, 1.56, 1.65 |  |  |  |
| (c, printed '(b)') GRPO SNR/SNR(S) · ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 · RLo · Values ≈ at the 4 sweep points | 1.80, 1.82, 1.89, 2.03 |  |  |  |
| (c, printed '(b)') GRPO SNR/SNR(S) · ε ∈ {0.01,0.03,0.1,0.3}, τ=0.7 · W · Values ≈ at the 4 sweep points | 2.11, 2.11, 2.13, 2.12 |  |  |  |

### A-T7 — Table 7: Toy system, training

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| SR · rel. bias | 0.00 |  |  |  |
| SR · second moment / SR | 1.00 [1.00, 1.00] |  |  |  |
| SR · Adam final return | 0.989 [0.983, 0.995] |  |  |  |
| SR · Adam area | 0.915 |  |  |  |
| SR · SGD final return | 0.978 [0.962, 0.993] |  |  |  |
| SR · SGD area | 0.921 |  |  |  |
| W · rel. bias | 0.79 |  |  |  |
| W · second moment / SR | 1.09 [0.65, 1.94] |  |  |  |
| W · Adam final return | 0.848 [0.676, 0.950] |  |  |  |
| W · Adam area | 0.815 |  |  |  |
| W · SGD final return | 0.846 [0.665, 0.949] |  |  |  |
| W · SGD area | 0.823 |  |  |  |
| DRo · rel. bias | 0.00 |  |  |  |
| DRo · second moment / SR | 0.31 [0.24, 0.37] |  |  |  |
| DRo · Adam final return | 0.998 [0.998, 0.999] |  |  |  |
| DRo · Adam area | 0.965 |  |  |  |
| DRo · SGD final return | 0.988 [0.979, 0.995] |  |  |  |
| DRo · SGD area | 0.935 |  |  |  |
| H, noisy μ̂ · rel. bias | 0.00 |  |  |  |
| H, noisy μ̂ · second moment / SR | 0.47 [0.31, 0.59] |  |  |  |
| H, noisy μ̂ · Adam final return | 0.994 [0.987, 0.998] |  |  |  |
| H, noisy μ̂ · Adam area | 0.949 |  |  |  |
| H, noisy μ̂ · SGD final return | 0.986 [0.976, 0.992] |  |  |  |
| H, noisy μ̂ · SGD area | 0.933 |  |  |  |
| PL, noisy μ̂ · rel. bias | 0.00 |  |  |  |
| PL, noisy μ̂ · second moment / SR | 0.93 [0.84, 1.01] |  |  |  |
| PL, noisy μ̂ · Adam final return | 0.988 [0.981, 0.996] |  |  |  |
| PL, noisy μ̂ · Adam area | 0.915 |  |  |  |
| PL, noisy μ̂ · SGD final return | 0.979 [0.968, 0.991] |  |  |  |
| PL, noisy μ̂ · SGD area | 0.921 |  |  |  |
| DR, noisy μ̂ · rel. bias | 0.00 |  |  |  |
| DR, noisy μ̂ · second moment / SR | 0.48 [0.33, 0.80] |  |  |  |
| DR, noisy μ̂ · Adam final return | 0.994 [0.986, 0.999] |  |  |  |
| DR, noisy μ̂ · Adam area | 0.953 |  |  |  |
| DR, noisy μ̂ · SGD final return | 0.986 [0.975, 0.994] |  |  |  |
| DR, noisy μ̂ · SGD area | 0.933 |  |  |  |
| DR, constant μ̂ · rel. bias | 0.00 |  |  |  |
| DR, constant μ̂ · second moment / SR | 1.48 [0.68, 4.25] |  |  |  |
| DR, constant μ̂ · Adam final return | 0.987 [0.969, 0.996] |  |  |  |
| DR, constant μ̂ · Adam area | 0.923 |  |  |  |
| DR, constant μ̂ · SGD final return | 0.976 [0.955, 0.992] |  |  |  |
| DR, constant μ̂ · SGD area | 0.921 |  |  |  |

### A-T8 — Table 8: Design cells: κ(X), shared-reward policies seeds 1-3, design prompt list, pooled over seeds and agents

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| Winner-take-all (W), biased · – · update 25 | 0.62 [0.57, 0.68] |  |  |  |
| Winner-take-all (W), biased · – · update 88 | 0.68 [0.60, 0.78] |  |  |  |
| Winner-take-all (W), biased · – · update 150 | 0.68 [0.61, 0.76] |  |  |  |
| Plug-in removal · learned · update 25 | 1.02 [1.00, 1.03] |  |  |  |
| Plug-in removal · learned · update 88 | 1.09 [1.05, 1.12] |  |  |  |
| Plug-in removal · learned · update 150 | 1.08 [1.05, 1.11] |  |  |  |
| Plug-in removal (baseline only) · agreement · update 25 | 0.91 [0.88, 0.94] |  |  |  |
| Plug-in removal (baseline only) · agreement · update 88 | 0.90 [0.86, 0.94] |  |  |  |
| Plug-in removal (baseline only) · agreement · update 150 | 0.91 [0.87, 0.95] |  |  |  |
| Control variate only (CV) · agreement · update 25 | 0.76 [0.73, 0.80] |  |  |  |
| Control variate only (CV) · agreement · update 88 | 0.79 [0.76, 0.82] |  |  |  |
| Control variate only (CV) · agreement · update 150 | 0.84 [0.81, 0.87] |  |  |  |
| Hybrid · learned · update 25 | 1.09 [1.06, 1.12] |  |  |  |
| Hybrid · learned · update 88 | 1.11 [1.07, 1.15] |  |  |  |
| Hybrid · learned · update 150 | 1.09 [1.06, 1.12] |  |  |  |
| Hybrid (H) · agreement · update 25 | 0.68 [0.63, 0.73] |  |  |  |
| Hybrid (H) · agreement · update 88 | 0.69 [0.63, 0.75] |  |  |  |
| Hybrid (H) · agreement · update 150 | 0.76 [0.70, 0.81] |  |  |  |
| DR removal (DR, submitted) · learned · update 25 | 2.00 [1.77, 2.25] |  |  |  |
| DR removal (DR, submitted) · learned · update 88 | 3.44 [2.90, 4.05] |  |  |  |
| DR removal (DR, submitted) · learned · update 150 | 8.09 [6.77, 9.55] |  |  |  |
| DR removal · agreement · update 25 | 0.92 [0.83, 1.02] |  |  |  |
| DR removal · agreement · update 88 | 1.62 [1.32, 1.98] |  |  |  |
| DR removal · agreement · update 150 | 3.40 [2.81, 4.07] |  |  |  |
| Expected reward∗ · oracle · update 25 | 0.50 [0.46, 0.54] |  |  |  |
| Expected reward∗ · oracle · update 88 | 0.56 [0.53, 0.59] |  |  |  |
| Expected reward∗ · oracle · update 150 | 0.64 [0.61, 0.67] |  |  |  |
| Plug-in removal∗ · oracle · update 25 | 0.84 [0.78, 0.89] |  |  |  |
| Plug-in removal∗ · oracle · update 88 | 0.79 [0.74, 0.84] |  |  |  |
| Plug-in removal∗ · oracle · update 150 | 0.79 [0.74, 0.85] |  |  |  |
| Exact removal contribution (DRo)∗ · oracle · update 25 | 0.34 [0.30, 0.38] |  |  |  |
| Exact removal contribution (DRo)∗ · oracle · update 88 | 0.35 [0.31, 0.39] |  |  |  |
| Exact removal contribution (DRo)∗ · oracle · update 150 | 0.44 [0.39, 0.48] |  |  |  |

### A-T9 — Table 9: Confirmation cells, all signals: κ(X)

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| Shared reward (SR) · – · update 25 | 1 |  |  |  |
| Shared reward (SR) · – · update 150 | 1 |  |  |  |
| Shared reward (SR) · – · both | 1 |  |  |  |
| Winner-take-all (W), biased · – · update 25 | 0.59 [0.56, 0.63] |  |  |  |
| Winner-take-all (W), biased · – · update 150 | 0.60 [0.56, 0.64] |  |  |  |
| Winner-take-all (W), biased · – · both | 0.60 [0.57, 0.63] |  |  |  |
| Plug-in removal · learned · update 25 | 1.01 [1.00, 1.01] |  |  |  |
| Plug-in removal · learned · update 150 | 1.10 [1.07, 1.12] |  |  |  |
| Plug-in removal · learned · both | 1.05 [1.04, 1.06] |  |  |  |
| Plug-in removal (baseline only) · agreement · update 25 | 0.90 [0.88, 0.92] |  |  |  |
| Plug-in removal (baseline only) · agreement · update 150 | 0.92 [0.89, 0.95] |  |  |  |
| Plug-in removal (baseline only) · agreement · both | 0.91 [0.89, 0.93] |  |  |  |
| Control variate only (CV) · agreement · update 25 | 0.77 [0.75, 0.79] |  |  |  |
| Control variate only (CV) · agreement · update 150 | 0.88 [0.86, 0.89] |  |  |  |
| Control variate only (CV) · agreement · both | 0.82 [0.80, 0.84] |  |  |  |
| Hybrid · learned · update 25 | 1.08 [1.06, 1.09] |  |  |  |
| Hybrid · learned · update 150 | 1.13 [1.10, 1.16] |  |  |  |
| Hybrid · learned · both | 1.10 [1.09, 1.12] |  |  |  |
| Hybrid (H) · agreement · update 25 | 0.66 [0.63, 0.70] |  |  |  |
| Hybrid (H) · agreement · update 150 | 0.80 [0.76, 0.83] |  |  |  |
| Hybrid (H) · agreement · both | 0.73 [0.70, 0.76] |  |  |  |
| DR removal (DR, submitted) · learned · update 25 | 1.90 [1.75, 2.07] |  |  |  |
| DR removal (DR, submitted) · learned · update 150 | 15.4 [13.7, 17.4] |  |  |  |
| DR removal (DR, submitted) · learned · both | 8.44 [7.60, 9.38] |  |  |  |
| DR removal · agreement · update 25 | 0.72 [0.68, 0.76] |  |  |  |
| DR removal · agreement · update 150 | 5.45 [4.84, 6.10] |  |  |  |
| DR removal · agreement · both | 3.01 [2.73, 3.31] |  |  |  |
| Expected reward Σ_j p_j R^(j) ∗ · oracle · update 25 | 0.47 [0.45, 0.48] |  |  |  |
| Expected reward Σ_j p_j R^(j) ∗ · oracle · update 150 | 0.71 [0.69, 0.73] |  |  |  |
| Expected reward Σ_j p_j R^(j) ∗ · oracle · both | 0.58 [0.57, 0.60] |  |  |  |
| Plug-in removal∗ · oracle · update 25 | 0.80 [0.77, 0.82] |  |  |  |
| Plug-in removal∗ · oracle · update 150 | 0.78 [0.74, 0.82] |  |  |  |
| Plug-in removal∗ · oracle · both | 0.79 [0.76, 0.81] |  |  |  |
| Exact removal contribution (DRo)∗ · oracle · update 25 | 0.26 [0.25, 0.27] |  |  |  |
| Exact removal contribution (DRo)∗ · oracle · update 150 | 0.48 [0.45, 0.51] |  |  |  |
| Exact removal contribution (DRo)∗ · oracle · both | 0.37 [0.35, 0.39] |  |  |  |

### A-T10 — Table 10: Confirmation cells per agent: κ(X) restricted to one agent's adapter, and H per seed and checkpoint

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| Hybrid (H) · update 25 · agent 1 | 0.57 [0.52, 0.62] |  |  |  |
| Hybrid (H) · update 25 · agent 2 | 0.70 [0.67, 0.74] |  |  |  |
| Hybrid (H) · update 25 · agent 3 | 0.70 [0.67, 0.73] |  |  |  |
| Hybrid (H) · update 25 · all | 0.66 [0.63, 0.70] |  |  |  |
| Hybrid (H) · update 150 · agent 1 | 0.73 [0.67, 0.79] |  |  |  |
| Hybrid (H) · update 150 · agent 2 | 0.93 [0.90, 0.96] |  |  |  |
| Hybrid (H) · update 150 · agent 3 | 0.73 [0.68, 0.79] |  |  |  |
| Hybrid (H) · update 150 · all | 0.80 [0.76, 0.83] |  |  |  |
| Hybrid (H) · both · agent 1 | 0.65 [0.60, 0.70] |  |  |  |
| Hybrid (H) · both · agent 2 | 0.81 [0.78, 0.84] |  |  |  |
| Hybrid (H) · both · agent 3 | 0.71 [0.68, 0.75] |  |  |  |
| Hybrid (H) · both · all | 0.73 [0.70, 0.76] |  |  |  |
| Control variate only · update 25 · agent 1 | 0.77 [0.74, 0.79] |  |  |  |
| Control variate only · update 25 · agent 2 | 0.77 [0.75, 0.80] |  |  |  |
| Control variate only · update 25 · agent 3 | 0.76 [0.74, 0.78] |  |  |  |
| Control variate only · update 25 · all | 0.77 [0.75, 0.79] |  |  |  |
| Control variate only · update 150 · agent 1 | 0.87 [0.85, 0.90] |  |  |  |
| Control variate only · update 150 · agent 2 | 0.89 [0.87, 0.90] |  |  |  |
| Control variate only · update 150 · agent 3 | 0.87 [0.86, 0.89] |  |  |  |
| Control variate only · update 150 · all | 0.88 [0.86, 0.89] |  |  |  |
| Control variate only · both · agent 1 | 0.82 [0.80, 0.84] |  |  |  |
| Control variate only · both · agent 2 | 0.83 [0.81, 0.85] |  |  |  |
| Control variate only · both · agent 3 | 0.81 [0.79, 0.83] |  |  |  |
| Control variate only · both · all | 0.82 [0.80, 0.84] |  |  |  |
| Baseline only · update 25 · agent 1 | 0.80 [0.76, 0.85] |  |  |  |
| Baseline only · update 25 · agent 2 | 0.93 [0.91, 0.95] |  |  |  |
| Baseline only · update 25 · agent 3 | 0.94 [0.92, 0.96] |  |  |  |
| Baseline only · update 25 · all | 0.90 [0.88, 0.92] |  |  |  |
| Baseline only · update 150 · agent 1 | 0.85 [0.80, 0.91] |  |  |  |
| Baseline only · update 150 · agent 2 | 1.04 [1.01, 1.07] |  |  |  |
| Baseline only · update 150 · agent 3 | 0.86 [0.82, 0.90] |  |  |  |
| Baseline only · update 150 · all | 0.92 [0.89, 0.95] |  |  |  |
| Baseline only · both · agent 1 | 0.83 [0.79, 0.87] |  |  |  |
| Baseline only · both · agent 2 | 0.98 [0.97, 1.00] |  |  |  |
| Baseline only · both · agent 3 | 0.90 [0.88, 0.93] |  |  |  |
| Baseline only · both · all | 0.91 [0.89, 0.93] |  |  |  |
| Exact removal∗ · update 25 · agent 1 | 0.18 [0.15, 0.20] |  |  |  |
| Exact removal∗ · update 25 · agent 2 | 0.35 [0.33, 0.38] |  |  |  |
| Exact removal∗ · update 25 · agent 3 | 0.25 [0.23, 0.27] |  |  |  |
| Exact removal∗ · update 25 · all | 0.26 [0.25, 0.27] |  |  |  |
| Exact removal∗ · update 150 · agent 1 | 0.29 [0.23, 0.36] |  |  |  |
| Exact removal∗ · update 150 · agent 2 | 0.98 [0.91, 1.04] |  |  |  |
| Exact removal∗ · update 150 · agent 3 | 0.17 [0.14, 0.19] |  |  |  |
| Exact removal∗ · update 150 · all | 0.48 [0.45, 0.51] |  |  |  |
| Exact removal∗ · both · agent 1 | 0.24 [0.20, 0.27] |  |  |  |
| Exact removal∗ · both · agent 2 | 0.66 [0.62, 0.70] |  |  |  |
| Exact removal∗ · both · agent 3 | 0.21 [0.19, 0.23] |  |  |  |
| Exact removal∗ · both · all | 0.37 [0.35, 0.39] |  |  |  |
| DR removal · update 25 · agent 1 | 1.13 [0.97, 1.33] |  |  |  |
| DR removal · update 25 · agent 2 | 2.78 [2.53, 3.07] |  |  |  |
| DR removal · update 25 · agent 3 | 1.70 [1.59, 1.83] |  |  |  |
| DR removal · update 25 · all | 1.90 [1.75, 2.07] |  |  |  |
| DR removal · update 150 · agent 1 | 4.05 [2.99, 5.52] |  |  |  |
| DR removal · update 150 · agent 2 | 38.8 [34.1, 44.2] |  |  |  |
| DR removal · update 150 · agent 3 | 2.43 [1.90, 3.05] |  |  |  |
| DR removal · update 150 · all | 15.4 [13.7, 17.4] |  |  |  |
| DR removal · both · agent 1 | 2.62 [2.07, 3.36] |  |  |  |
| DR removal · both · agent 2 | 20.5 [18.3, 23.0] |  |  |  |
| DR removal · both · agent 3 | 2.03 [1.78, 2.33] |  |  |  |
| DR removal · both · all | 8.44 [7.60, 9.38] |  |  |  |
| H, seed 4 · update 25 · agent 1 | 0.59 [0.53, 0.65] |  |  |  |
| H, seed 4 · update 25 · agent 2 | 0.79 [0.76, 0.83] |  |  |  |
| H, seed 4 · update 25 · agent 3 | 0.65 [0.60, 0.71] |  |  |  |
| H, seed 4 · update 25 · all | 0.69 [0.65, 0.73] |  |  |  |
| H, seed 4 · update 150 · agent 1 | 0.65 [0.56, 0.77] |  |  |  |
| H, seed 4 · update 150 · agent 2 | 1.00 [0.95, 1.06] |  |  |  |
| H, seed 4 · update 150 · agent 3 | 0.71 [0.64, 0.79] |  |  |  |
| H, seed 4 · update 150 · all | 0.80 [0.75, 0.86] |  |  |  |
| H, seed 5 · update 25 · agent 1 | 0.56 [0.49, 0.64] |  |  |  |
| H, seed 5 · update 25 · agent 2 | 0.57 [0.51, 0.62] |  |  |  |
| H, seed 5 · update 25 · agent 3 | 0.79 [0.77, 0.83] |  |  |  |
| H, seed 5 · update 25 · all | 0.66 [0.62, 0.69] |  |  |  |
| H, seed 5 · update 150 · agent 1 | 0.68 [0.58, 0.79] |  |  |  |
| H, seed 5 · update 150 · agent 2 | 0.88 [0.82, 0.94] |  |  |  |
| H, seed 5 · update 150 · agent 3 | 0.74 [0.69, 0.80] |  |  |  |
| H, seed 5 · update 150 · all | 0.77 [0.72, 0.82] |  |  |  |
| H, seed 6 · update 25 · agent 1 | 0.57 [0.48, 0.65] |  |  |  |
| H, seed 6 · update 25 · agent 2 | 0.73 [0.68, 0.78] |  |  |  |
| H, seed 6 · update 25 · agent 3 | 0.63 [0.58, 0.68] |  |  |  |
| H, seed 6 · update 25 · all | 0.64 [0.60, 0.69] |  |  |  |
| H, seed 6 · update 150 · agent 1 | 0.82 [0.75, 0.90] |  |  |  |
| H, seed 6 · update 150 · agent 2 | 0.90 [0.84, 0.95] |  |  |  |
| H, seed 6 · update 150 · agent 3 | 0.74 [0.66, 0.85] |  |  |  |
| H, seed 6 · update 150 · all | 0.82 [0.78, 0.87] |  |  |  |

### A-T11 — Table 11: Training in the plain update: 500 updates, same seeds for every signal, greedy accuracy on the 1,319 GSM8K test problems

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| Shared reward (SR) · seeds | 7 |  |  |  |
| Shared reward (SR) · gain: agent mean (sd) | +0.046 (0.012) |  |  |  |
| Shared reward (SR) · gain: agent 1 | +0.010 |  |  |  |
| Shared reward (SR) · gain: agent 2 | +0.059 |  |  |  |
| Shared reward (SR) · gain: agent 3 | +0.070 |  |  |  |
| Shared reward (SR) · deployed | 0.657 |  |  |  |
| Hybrid (H) · seeds | 7 |  |  |  |
| Hybrid (H) · gain: agent mean (sd) | +0.033 (0.047) |  |  |  |
| Hybrid (H) · gain: agent 1 | −0.038 |  |  |  |
| Hybrid (H) · gain: agent 2 | +0.067 |  |  |  |
| Hybrid (H) · gain: agent 3 | +0.070 |  |  |  |
| Hybrid (H) · deployed | 0.666 |  |  |  |
| Hybrid (H) · paired diff to SR: mean | −0.013 |  |  |  |
| Hybrid (H) · paired diff to SR: 95% interval | [−0.062, +0.035] |  |  |  |
| DR removal (DR) · seeds | 7 |  |  |  |
| DR removal (DR) · gain: agent mean (sd) | +0.034 (0.025) |  |  |  |
| DR removal (DR) · gain: agent 1 | +0.033 |  |  |  |
| DR removal (DR) · gain: agent 2 | +0.027 |  |  |  |
| DR removal (DR) · gain: agent 3 | +0.042 |  |  |  |
| DR removal (DR) · deployed | 0.629 |  |  |  |
| DR removal (DR) · paired diff to SR: mean | −0.012 |  |  |  |
| DR removal (DR) · paired diff to SR: 95% interval | [−0.030, +0.005] |  |  |  |

### A-T12 — Table 12: Training in the GRPO form (first study): 150 updates, standardized advantages, norm clip 1; finished runs only

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| Frozen agent 1 (greedy) · Deployed | 0.513 |  |  |  |
| Frozen agent 1 (greedy) · Correct of 1,319 | 676 |  |  |  |
| Best frozen agent (agent 2) · Deployed | 0.613 |  |  |  |
| Best frozen agent (agent 2) · Correct of 1,319 | 809 |  |  |  |
| Frozen agents, router after warm-up · seeds | 3 |  |  |  |
| Frozen agents, router after warm-up · Deployed | 0.593 |  |  |  |
| Frozen agents, router after warm-up · Correct of 1,319 | 801, 742, 803 |  |  |  |
| Frozen agents, router after warm-up · Agent gain | 0 |  |  |  |
| Shared reward (SR) · seeds | 3 |  |  |  |
| Shared reward (SR) · Deployed | 0.601 |  |  |  |
| Shared reward (SR) · Correct of 1,319 | 772, 782, 823 |  |  |  |
| Shared reward (SR) · Agent gain | +0.012 |  |  |  |
| DR removal, learned μ̂ · seeds | 3 |  |  |  |
| DR removal, learned μ̂ · Deployed | 0.599 |  |  |  |
| DR removal, learned μ̂ · Correct of 1,319 | 763, 806, 803 |  |  |  |
| DR removal, learned μ̂ · Δ to SR (paired) [95%] | −0.001 [−0.044, +0.042] |  |  |  |
| DR removal, learned μ̂ · Agent gain | +0.010 |  |  |  |
| DR removal, agreement μ̂ · seeds | 3 |  |  |  |
| DR removal, agreement μ̂ · Deployed | 0.595 |  |  |  |
| DR removal, agreement μ̂ · Correct of 1,319 | 780, 792, 782 |  |  |  |
| DR removal, agreement μ̂ · Δ to SR (paired) [95%] | −0.006 [−0.060, +0.049] |  |  |  |
| DR removal, agreement μ̂ · Agent gain | +0.008 |  |  |  |
| Winner-take-all (W) · seeds | 2 |  |  |  |
| Winner-take-all (W) · Deployed | 0.606 |  |  |  |
| Winner-take-all (W) · Correct of 1,319 | 786, 812 |  |  |  |
| Winner-take-all (W) · Δ to SR (paired) [95%] | +0.017 [−0.060, +0.094] |  |  |  |
| Winner-take-all (W) · Agent gain | +0.016 |  |  |  |

### A-T13 — Table 13: Predictions for the confirmation cells (C1-C11) and for training in the plain update (T1-T4), committed before the data (PREDICTIONS_2.md)

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| C1 · Outcome | held |  |  |  |
| C1 · Measured | 0.66 [0.63, 0.70]; 0.80 [0.76, 0.83]; cells 0.64–0.82 |  |  |  |
| C2 · Outcome | held |  |  |  |
| C2 · Measured | DRo/H 0.61 [0.56, 0.65]; DR/SR 15.4 |  |  |  |
| C3 · Outcome | held |  |  |  |
| C3 · Measured | 0.57; 1.12 |  |  |  |
| C4 · Outcome | held |  |  |  |
| C4 · Measured | 0.820; 0.908; H 0.728; 1.101 |  |  |  |
| C5 · Outcome | held |  |  |  |
| C5 · Measured | 1.09 / 0.81 / 0.73 |  |  |  |
| C6 · Outcome | held |  |  |  |
| C6 · Measured | X_{0.1}/H 0.85, 0.93; X_{1}/H 8.0 |  |  |  |
| C7 · Outcome | held |  |  |  |
| C7 · Measured | 0.75 [0.72, 0.78]; 6.7 |  |  |  |
| C8 · Outcome | failed |  |  |  |
| C8 · Measured | pilot cell: exact ratio 0.065 [0.003, 0.151]; flips 0.39% against 2.5% |  |  |  |
| C9 · Outcome | failed |  |  |  |
| C9 · Measured | 1.23 [-0.92, 5.30] |  |  |  |
| C10 · Outcome | held |  |  |  |
| C10 · Measured | SVAMP 0.70 [0.59, 0.84] (SVAMP only: the other configuration failed its smoke test) |  |  |  |
| C11 · Outcome | held |  |  |  |
| C11 · Measured | 1.92 [1.83, 2.02]; 1.61 [1.57, 1.67] |  |  |  |
| T1 · Outcome | failed |  |  |  |
| T1 · Measured | −0.001 [−0.063, +0.060], n = 7, p = 0.517 |  |  |  |
| T2 · Outcome | failed |  |  |  |
| T2 · Measured | +0.012 [−0.005, +0.030], n = 7, p = 0.070 |  |  |  |
| T3 · Outcome | failed |  |  |  |
| T3 · Measured | −0.013 [−0.062, +0.035], n = 7 |  |  |  |
| T4 · Outcome | failed |  |  |  |
| T4 · Measured | gains: SR > DR > H; second moments: H < SR < DR |  |  |  |

### A-T14 — Table 14: First study: predictions fixed before its data (PREDICTIONS.md) with the evidence for each outcome

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| P1 · Outcome | failed |  |  |  |
| P1 · Evidence | unbiased signals off SR: none; W differs at u ≥ 88: no |  |  |  |
| P2 · Outcome | failed |  |  |  |
| P2 · Evidence | u=25: DRo 0.33, RL 1.02, W 0.62, DR 2.65; u=88: DRo 0.36, RL 1.04, W 0.68, DR 3.50; u=150: DRo 0.45, RL 1.04, W 0.69, DR 8.91 |  |  |  |
| P3 · Outcome | held |  |  |  |
| P3 · Evidence | DRo, DR-agree, DR: u=25: 0.33, 1.25, 2.65; u=88: 0.36, 2.82, 3.50; u=150: 0.45, 2.73, 8.91 |  |  |  |
| P4 · Outcome | held |  |  |  |
| P4 · Evidence | 15 of 15 checks within CI |  |  |  |
| P5 · Outcome | failed |  |  |  |
| P5 · Evidence | SNR(b) order DR-agree, SR, DR; speed order DR, DR-agree, SR; W lowest: no |  |  |  |

### A-T15 — Table 15: Measured and predicted variance differences, form (a), pooled over seeds and agents (design cells)

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| u=25 · T1 · tr Cov(DR) − tr Cov(DRo) · Measured | 14627 [8643, 24486] |  |  |  |
| u=25 · T1 · tr Cov(DR) − tr Cov(DRo) · Predicted | 10204 [8631, 11858] |  |  |  |
| u=25 · T1 · tr Cov(DR) − tr Cov(DRo) · Measured − predicted | 4424 [-851, 13111] |  |  |  |
| u=25 · T1 · tr Cov(DR-agree) − tr Cov(DRo) · Measured | 5773 [3060, 9973] |  |  |  |
| u=25 · T1 · tr Cov(DR-agree) − tr Cov(DRo) · Predicted | 3577 [2978, 4223] |  |  |  |
| u=25 · T1 · tr Cov(DR-agree) − tr Cov(DRo) · Measured − predicted | 2195 [-271, 6052] |  |  |  |
| u=25 · T2 · tr Cov(SR) − tr Cov(S̄R̄) · Measured | 3206 [2682, 3780] |  |  |  |
| u=25 · T2 · tr Cov(SR) − tr Cov(S̄R̄) · Predicted | 3044 [2637, 3514] |  |  |  |
| u=25 · T2 · tr Cov(SR) − tr Cov(S̄R̄) · Measured − predicted | 162 [-283, 587] |  |  |  |
| u=25 · T3 · E[(S̄R̄ − ·)²] − DRo, per completion · Measured | 40354 [35906, 45042] |  |  |  |
| u=25 · T3 · E[(S̄R̄ − ·)²] − DRo, per completion · Predicted | 40694 |  |  |  |
| u=25 · T3 · E[(S̄R̄ − ·)²] − DRo, per completion · Measured − predicted | -340 [-990, 350] |  |  |  |
| u=25 · T3 · E[(P̄L̄ − ·)²] − DRo, per completion · Measured | 16911 [13197, 20637] |  |  |  |
| u=25 · T3 · E[(P̄L̄ − ·)²] − DRo, per completion · Predicted | 17364 |  |  |  |
| u=25 · T3 · E[(P̄L̄ − ·)²] − DRo, per completion · Measured − predicted | -453 [-1165, 244] |  |  |  |
| u=88 · T1 · tr Cov(DR) − tr Cov(DRo) · Measured | 17514 [11164, 25376] |  |  |  |
| u=88 · T1 · tr Cov(DR) − tr Cov(DRo) · Predicted | 17570 [14720, 20556] |  |  |  |
| u=88 · T1 · tr Cov(DR) − tr Cov(DRo) · Measured − predicted | -56 [-6035, 7945] |  |  |  |
| u=88 · T1 · tr Cov(DR-agree) − tr Cov(DRo) · Measured | 13740 [2642, 34632] |  |  |  |
| u=88 · T1 · tr Cov(DR-agree) − tr Cov(DRo) · Predicted | 7209 [5506, 9186] |  |  |  |
| u=88 · T1 · tr Cov(DR-agree) − tr Cov(DRo) · Measured − predicted | 6531 [-4479, 26820] |  |  |  |
| u=88 · T2 · tr Cov(SR) − tr Cov(S̄R̄) · Measured | 2396 [1907, 2948] |  |  |  |
| u=88 · T2 · tr Cov(SR) − tr Cov(S̄R̄) · Predicted | 2510 [2156, 2904] |  |  |  |
| u=88 · T2 · tr Cov(SR) − tr Cov(S̄R̄) · Measured − predicted | -113 [-465, 237] |  |  |  |
| u=88 · T3 · E[(S̄R̄ − ·)²] − DRo, per completion · Measured | 47431 [41718, 54175] |  |  |  |
| u=88 · T3 · E[(S̄R̄ − ·)²] − DRo, per completion · Predicted | 47551 |  |  |  |
| u=88 · T3 · E[(S̄R̄ − ·)²] − DRo, per completion · Measured − predicted | -120 [-1006, 751] |  |  |  |
| u=88 · T3 · E[(P̄L̄ − ·)²] − DRo, per completion · Measured | 19874 [16237, 23800] |  |  |  |
| u=88 · T3 · E[(P̄L̄ − ·)²] − DRo, per completion · Predicted | 19828 |  |  |  |
| u=88 · T3 · E[(P̄L̄ − ·)²] − DRo, per completion · Measured − predicted | 46 [-655, 796] |  |  |  |
| u=150 · T1 · tr Cov(DR) − tr Cov(DRo) · Measured | 44765 [15180, 95344] |  |  |  |
| u=150 · T1 · tr Cov(DR) − tr Cov(DRo) · Predicted | 41778 [35175, 49288] |  |  |  |
| u=150 · T1 · tr Cov(DR) − tr Cov(DRo) · Measured − predicted | 2987 [-27347, 52894] |  |  |  |
| u=150 · T1 · tr Cov(DR-agree) − tr Cov(DRo) · Measured | 12073 [3446, 25227] |  |  |  |
| u=150 · T1 · tr Cov(DR-agree) − tr Cov(DRo) · Predicted | 16207 [12728, 19851] |  |  |  |
| u=150 · T1 · tr Cov(DR-agree) − tr Cov(DRo) · Measured − predicted | -4134 [-13212, 8221] |  |  |  |
| u=150 · T2 · tr Cov(SR) − tr Cov(S̄R̄) · Measured | 1781 [1417, 2183] |  |  |  |
| u=150 · T2 · tr Cov(SR) − tr Cov(S̄R̄) · Predicted | 1947 [1677, 2238] |  |  |  |
| u=150 · T2 · tr Cov(SR) − tr Cov(S̄R̄) · Measured − predicted | -166 [-436, 110] |  |  |  |
| u=150 · T3 · E[(S̄R̄ − ·)²] − DRo, per completion · Measured | 52259 [46715, 58568] |  |  |  |
| u=150 · T3 · E[(S̄R̄ − ·)²] − DRo, per completion · Predicted | 52347 |  |  |  |
| u=150 · T3 · E[(S̄R̄ − ·)²] − DRo, per completion · Measured − predicted | -88 [-857, 655] |  |  |  |
| u=150 · T3 · E[(P̄L̄ − ·)²] − DRo, per completion · Measured | 18950 [15221, 22806] |  |  |  |
| u=150 · T3 · E[(P̄L̄ − ·)²] − DRo, per completion · Predicted | 19291 |  |  |  |
| u=150 · T3 · E[(P̄L̄ − ·)²] − DRo, per completion · Measured − predicted | -342 [-1115, 474] |  |  |  |

### A-F3 — Figure 3: variance relative to SR against outcome-model MSE on the deployed candidate (design cells, logged router draw) — read from SVG geometry
_Reported values here are read from figure geometry (≈); align within the stated read-out precision._

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| form (a), theory: trCov/trCov(S) · DR (learned μ̂) · u=25 (error, ratio) | (0.264, 2.65) |  |  |  |
| form (a), theory: trCov/trCov(S) · DR (learned μ̂) · u=88 (error, ratio) | (0.259, 3.50) |  |  |  |
| form (a), theory: trCov/trCov(S) · DR (learned μ̂) · u=150 (error, ratio) | (0.238, 8.90) |  |  |  |
| form (a), theory: trCov/trCov(S) · DRa (DR-agree) · u=25 (error, ratio) | (0.100, 1.25) |  |  |  |
| form (a), theory: trCov/trCov(S) · DRa (DR-agree) · u=88 (error, ratio) | (0.102, 2.82) |  |  |  |
| form (a), theory: trCov/trCov(S) · DRa (DR-agree) · u=150 (error, ratio) | (0.106, 2.73) |  |  |  |
| form (a), theory: trCov/trCov(S) · DRo · u=25 (error, ratio) | (0, 0.33) |  |  |  |
| form (a), theory: trCov/trCov(S) · DRo · u=88 (error, ratio) | (0, 0.35) |  |  |  |
| form (a), theory: trCov/trCov(S) · DRo · u=150 (error, ratio) | (0, 0.45) |  |  |  |
| form (a): dotted break-even error · DR (blue) · u=25 (error, ratio) | 0.076 |  |  |  |
| form (a): dotted break-even error · DR (blue) · u=88 (error, ratio) | 0.053 |  |  |  |
| form (a): dotted break-even error · DR (blue) · u=150 (error, ratio) | 0.015 |  |  |  |
| form (a): dotted break-even error · DR-agree (orange) · u=25 (error, ratio) | 0.073 |  |  |  |
| form (a): dotted break-even error · DR-agree (orange) · u=88 (error, ratio) | 0.027 |  |  |  |
| form (a): dotted break-even error · DR-agree (orange) · u=150 (error, ratio) | 0.026 |  |  |  |
| form (b), GRPO: trCov/trCov(S) · DR (learned μ̂) · u=25 (error, ratio) | (0.264, 1.87) |  |  |  |
| form (b), GRPO: trCov/trCov(S) · DR (learned μ̂) · u=88 (error, ratio) | (0.259, 2.18) |  |  |  |
| form (b), GRPO: trCov/trCov(S) · DR (learned μ̂) · u=150 (error, ratio) | (0.238, 2.34) |  |  |  |
| form (b), GRPO: trCov/trCov(S) · DRa (DR-agree) · u=25 (error, ratio) | (0.100, 1.65) |  |  |  |
| form (b), GRPO: trCov/trCov(S) · DRa (DR-agree) · u=88 (error, ratio) | (0.102, 1.76) |  |  |  |
| form (b), GRPO: trCov/trCov(S) · DRa (DR-agree) · u=150 (error, ratio) | (0.106, 2.02) |  |  |  |
| form (b), GRPO: trCov/trCov(S) · DRo · u=25 (error, ratio) | (0, 1.74) |  |  |  |
| form (b), GRPO: trCov/trCov(S) · DRo · u=88 (error, ratio) | (0, 1.77) |  |  |  |
| form (b), GRPO: trCov/trCov(S) · DRo · u=150 (error, ratio) | (0, 2.06) |  |  |  |

### A-T16 — Table 16: Score-mean check E_H‖E[Ψ | H]‖² / E‖Ψ‖² with 95% bootstrap intervals over prompts (256 prompts, m = 4); zero for the exact score

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| seed 1, u=25 · Agent 1 | 0.039 [0.001, 0.080] |  |  |  |
| seed 1, u=25 · Agent 2 | 0.010 [-0.020, 0.040] |  |  |  |
| seed 1, u=25 · Agent 3 | -0.002 [-0.009, 0.005] |  |  |  |
| seed 1, u=25 · All agents | 0.014 [-0.002, 0.030] |  |  |  |
| seed 1, u=88 · Agent 1 | 0.035 [-0.031, 0.110] |  |  |  |
| seed 1, u=88 · Agent 2 | 0.050 [-0.033, 0.163] |  |  |  |
| seed 1, u=88 · Agent 3 | -0.002 [-0.008, 0.005] |  |  |  |
| seed 1, u=88 · All agents | 0.027 [-0.011, 0.078] |  |  |  |
| seed 1, u=150 · Agent 1 | 0.075 [-0.002, 0.157] |  |  |  |
| seed 1, u=150 · Agent 2 | 0.017 [-0.026, 0.065] |  |  |  |
| seed 1, u=150 · Agent 3 | 0.003 [-0.003, 0.011] |  |  |  |
| seed 1, u=150 · All agents | 0.028 [0.001, 0.056] |  |  |  |
| seed 2, u=25 · Agent 1 | 0.041 [-0.004, 0.083] |  |  |  |
| seed 2, u=25 · Agent 2 | -0.001 [-0.022, 0.019] |  |  |  |
| seed 2, u=25 · Agent 3 | -0.002 [-0.009, 0.006] |  |  |  |
| seed 2, u=25 · All agents | 0.011 [-0.004, 0.026] |  |  |  |
| seed 2, u=88 · Agent 1 | 0.045 [-0.017, 0.115] |  |  |  |
| seed 2, u=88 · Agent 2 | 0.010 [-0.025, 0.050] |  |  |  |
| seed 2, u=88 · Agent 3 | -0.001 [-0.007, 0.005] |  |  |  |
| seed 2, u=88 · All agents | 0.016 [-0.006, 0.041] |  |  |  |
| seed 2, u=150 · Agent 1 | 0.060 [-0.006, 0.132] |  |  |  |
| seed 2, u=150 · Agent 2 | 0.000 [-0.020, 0.022] |  |  |  |
| seed 2, u=150 · Agent 3 | -0.008 [-0.013, -0.001] |  |  |  |
| seed 2, u=150 · All agents | 0.016 [-0.006, 0.041] |  |  |  |
| seed 3, u=25 · Agent 1 | 0.036 [-0.020, 0.096] |  |  |  |
| seed 3, u=25 · Agent 2 | 0.017 [-0.016, 0.051] |  |  |  |
| seed 3, u=25 · Agent 3 | 0.001 [-0.005, 0.008] |  |  |  |
| seed 3, u=25 · All agents | 0.017 [-0.000, 0.036] |  |  |  |
| seed 3, u=88 · Agent 1 | 0.042 [-0.013, 0.099] |  |  |  |
| seed 3, u=88 · Agent 2 | -0.008 [-0.024, 0.009] |  |  |  |
| seed 3, u=88 · Agent 3 | -0.004 [-0.011, 0.003] |  |  |  |
| seed 3, u=88 · All agents | 0.008 [-0.009, 0.028] |  |  |  |
| seed 3, u=150 · Agent 1 | 0.140 [-0.015, 0.350] |  |  |  |
| seed 3, u=150 · Agent 2 | 0.015 [-0.009, 0.041] |  |  |  |
| seed 3, u=150 · Agent 3 | -0.001 [-0.010, 0.009] |  |  |  |
| seed 3, u=150 · All agents | 0.051 [-0.002, 0.135] |  |  |  |
| pooled, u=25 · All agents | 0.014 [0.004, 0.025] |  |  |  |
| pooled, u=88 · All agents | 0.017 [0.002, 0.038] |  |  |  |
| pooled, u=150 · All agents | 0.031 [0.008, 0.063] |  |  |  |

### A-F4 — Figure 4: First study, GRPO form: deployed test accuracy (1,319 problems) every 25 updates, mean over finished seeds — read from SVG geometry
_Reported values here are read from figure geometry (≈); align within the stated read-out precision._

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| S (SR, mean of 3 seeds) · u=25 | 0.593 |  |  |  |
| S (SR, mean of 3 seeds) · u=50 | 0.588 |  |  |  |
| S (SR, mean of 3 seeds) · u=75 | 0.591 |  |  |  |
| S (SR, mean of 3 seeds) · u=100 | 0.599 |  |  |  |
| S (SR, mean of 3 seeds) · u=125 | 0.599 |  |  |  |
| S (SR, mean of 3 seeds) · u=150 | 0.601 |  |  |  |
| DR (learned μ̂, mean of 3 seeds) · u=25 | 0.593 |  |  |  |
| DR (learned μ̂, mean of 3 seeds) · u=50 | 0.602 |  |  |  |
| DR (learned μ̂, mean of 3 seeds) · u=75 | 0.601 |  |  |  |
| DR (learned μ̂, mean of 3 seeds) · u=100 | 0.602 |  |  |  |
| DR (learned μ̂, mean of 3 seeds) · u=125 | 0.606 |  |  |  |
| DR (learned μ̂, mean of 3 seeds) · u=150 | 0.599 |  |  |  |
| DRa (DR-agree, mean of 3 seeds) · u=25 | 0.593 |  |  |  |
| DRa (DR-agree, mean of 3 seeds) · u=50 | 0.595 |  |  |  |
| DRa (DR-agree, mean of 3 seeds) · u=75 | 0.588 |  |  |  |
| DRa (DR-agree, mean of 3 seeds) · u=100 | 0.595 |  |  |  |
| DRa (DR-agree, mean of 3 seeds) · u=125 | 0.597 |  |  |  |
| DRa (DR-agree, mean of 3 seeds) · u=150 | 0.595 |  |  |  |
| W (mean of 2 seeds) · u=25 | 0.585 |  |  |  |
| W (mean of 2 seeds) · u=50 | 0.594 |  |  |  |
| W (mean of 2 seeds) · u=75 | 0.583 |  |  |  |
| W (mean of 2 seeds) · u=100 | 0.600 |  |  |  |
| W (mean of 2 seeds) · u=125 | 0.603 |  |  |  |
| W (mean of 2 seeds) · u=150 | 0.606 |  |  |  |
| frozen single agent (dashed line) · u=25 | 0.512 |  |  |  |
| frozen single agent (dashed line) · u=50 | 0.512 |  |  |  |
| frozen single agent (dashed line) · u=75 | 0.512 |  |  |  |
| frozen single agent (dashed line) · u=100 | 0.512 |  |  |  |
| frozen single agent (dashed line) · u=125 | 0.512 |  |  |  |
| frozen single agent (dashed line) · u=150 | 0.512 |  |  |  |

### A-T17 — Table 17: Nine-agent teams: paired differences of accuracy gain within teams, mean over the team's two roles, 95% t intervals over teams

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| 5·10^−6 · Teams | 5 |  |  |  |
| 5·10^−6 · DR-agree − SR | +0.043 [+0.024, +0.062] |  |  |  |
| 5·10^−6 · DR-agree − W | +0.025 [+0.007, +0.044] |  |  |  |
| 5·10^−6 · W − SR | +0.017 [−0.005, +0.039] |  |  |  |
| 10^−5 · Teams | 5 |  |  |  |
| 10^−5 · DR-agree − SR | +0.020 [−0.054, +0.095] |  |  |  |
| 10^−5 · DR-agree − W | −0.016 [−0.068, +0.036] |  |  |  |
| 10^−5 · W − SR | +0.037 [−0.005, +0.078] |  |  |  |
| 2·10^−5 · Teams | 5 |  |  |  |
| 2·10^−5 · DR-agree − SR | +0.200 [−0.029, +0.430] |  |  |  |
| 2·10^−5 · DR-agree − W | +0.059 [+0.005, +0.113] |  |  |  |
| 2·10^−5 · W − SR | +0.141 [−0.105, +0.387] |  |  |  |
| 4·10^−5 · Teams | 3 |  |  |  |
| 4·10^−5 · DR-agree − SR | +0.377 [+0.121, +0.634] |  |  |  |
| 4·10^−5 · DR-agree − W | +0.034 [−0.170, +0.238] |  |  |  |
| 4·10^−5 · W − SR | +0.343 [+0.266, +0.420] |  |  |  |
| 8·10^−5 · Teams | 3 |  |  |  |
| 8·10^−5 · DR-agree − SR | +0.087 [−0.286, +0.460] |  |  |  |
| 8·10^−5 · DR-agree − W | +0.063 [−0.228, +0.353] |  |  |  |
| 8·10^−5 · W − SR | +0.024 [−0.059, +0.107] |  |  |  |

### A-T18 — Table 18: Gradient noise relative to shared reward, κ(X), under the uniform router, by number of agents, before training

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| 2 · 3 · W | 0.77 [0.71, 0.85] |  |  |  |
| 2 · 3 · DR-agree | 0.41 [0.38, 0.44] |  |  |  |
| 2 · 3 · H | 0.64 [0.56, 0.72] |  |  |  |
| 2 · 3 · DRo∗ | 0.16 [0.15, 0.18] |  |  |  |
| 2 · 6 · W | 0.45 [0.40, 0.49] |  |  |  |
| 2 · 6 · DR-agree | 0.15 [0.14, 0.17] |  |  |  |
| 2 · 6 · H | 0.55 [0.48, 0.62] |  |  |  |
| 2 · 6 · DRo∗ | 0.04 [0.03, 0.05] |  |  |  |
| 2 · 9 · W | 0.31 [0.28, 0.35] |  |  |  |
| 2 · 9 · DR-agree | 0.09 [0.08, 0.10] |  |  |  |
| 2 · 9 · H | 0.54 [0.47, 0.61] |  |  |  |
| 2 · 9 · DRo∗ | 0.02 [0.01, 0.02] |  |  |  |
| 3 · 3 · W | 0.72 [0.66, 0.80] |  |  |  |
| 3 · 3 · DR-agree | 0.37 [0.35, 0.40] |  |  |  |
| 3 · 3 · H | 0.58 [0.52, 0.64] |  |  |  |
| 3 · 3 · DRo∗ | 0.16 [0.15, 0.18] |  |  |  |
| 3 · 6 · W | 0.42 [0.38, 0.47] |  |  |  |
| 3 · 6 · DR-agree | 0.13 [0.12, 0.15] |  |  |  |
| 3 · 6 · H | 0.50 [0.44, 0.56] |  |  |  |
| 3 · 6 · DRo∗ | 0.04 [0.04, 0.04] |  |  |  |
| 3 · 9 · W | 0.29 [0.26, 0.33] |  |  |  |
| 3 · 9 · DR-agree | 0.08 [0.07, 0.09] |  |  |  |
| 3 · 9 · H | 0.48 [0.43, 0.55] |  |  |  |
| 3 · 9 · DRo∗ | 0.02 [0.02, 0.02] |  |  |  |

### A-TXT — numbers reported only in the text

| cell (location · quantity) | reported | ours | diff | note |
|---|---|---|---|---|
| Abstract / §7.2 · nine-agent primary test p (DR-agree > SR, 3 test rates) | 7.5·10^−5 |  |  |  |
| §7.1 · κ(DR, learned μ̂) early / after training | 1.90 / 15.4 |  |  |  |
| §7.1 · κ(exact contribution, DRo) pooled | 0.37 |  |  |  |
| §7.1 · κ(H) pooled, 18 confirmation cells | 0.73 [0.70, 0.76] |  |  |  |
| §7.1 / App G · κ(H) on SVAMP (2 seeds, u=25) | 0.70 [0.59, 0.84] |  |  |  |
| App G · κ(DR) / κ(DRo) on SVAMP | 1.72 / 0.30 |  |  |  |
| §7.1 · κ(H) agent 2 after training (most-picked agent) | 0.93 |  |  |  |
| §7.1 · κ(H with learned μ̂) pooled | 1.10 |  |  |  |
| §7.1 / C11 · H/SR under GRPO standardization | 1.92 |  |  |  |
| §7.1 · predictions held | 9 of 11 |  |  |  |
| §7.2 · 3-agent plain-update mean gains H / SR / DR (7 seeds) | +0.033 / +0.046 / +0.034 |  |  |  |
| §7.2 · SR noise relative to H with three agents | about 1.4× |  |  |  |
| §7.2 · DR-agree κ (role 2, uniform router) with 3 / 6 / 9 agents | 0.41 / 0.15 / 0.09 |  |  |  |
| §7.2 · DR-agree vs H κ (role 2, nine agents) | 0.09 vs 0.54 |  |  |  |
| §7.2 / App J · H1: DR-agree beats SR (test rates) | 24 of 30, mean +0.088, p = 7.5·10^−5 |  |  |  |
| §7.2 / App J · H2: DR-agree beats W (test rates) | 21 of 30, mean +0.023, p = 0.071 |  |  |  |
| App J · binding futility check after first six teams | T = 12.2 |  |  |  |
| App J · sensitivity: same statistic over all five rates, DR-agree > SR | p = 1.3·10^−6 |  |  |  |
| App J · tuned gain SR / W / DR-agree (best rate) | +0.028 (10^−5) / +0.065 (10^−5) / +0.083 (2·10^−5) |  |  |  |
| §7.2 / App J · tuned DR-agree − tuned SR, team bootstrap (10,000) | +0.055 [+0.001, +0.200] |  |  |  |
| App J · rates where DR-agree mean gain reaches tuned SR | 5·10^−6, 10^−5, 2·10^−5 (SR: 10^−5 only; W: 10^−5 only) |  |  |  |
| App J · during training, update second-moment ratio to SR, role 2: W / DR-agree | 0.32 / 0.12 |  |  |  |
| App J · during training, update second-moment ratio to SR, role 3: W / DR-agree | 0.27 / 0.08 |  |  |  |
| App J · answer-reading router (τ=1, ε=0.2): correct-deployment rate vs uniform | 0.75 vs 0.63 |  |  |  |
| App J · answer-reading router: DR-agree κ role 2 / role 3 (predicted ≤ 0.30) | 0.20 [0.17, 0.24] / 0.16 [0.14, 0.17] |  |  |  |
| App J · learned router, 3→6 agents: DR-agree κ at u=25 / u=150 | 0.66→0.18 / 4.86→0.93 |  |  |  |
| App J · learned router, 3→6 agents: H κ at u=25 / u=150 | 0.64→0.51 / 0.75→0.60 |  |  |  |
| App J · DR-agree ratio spread across LoRA parameter groups | factor ≤ 1.08 |  |  |  |
| App J · independent recomputation of advantages, largest error | 6.1·10^−16 |  |  |  |
| App G · agent-1 score-mean ratio (centred-score motivation), first confirmation cell | 6.5% [0.3%, 15.1%] (10.2% recomputed nucleus; 0.1% and 0.03% agents 2, 3) |  |  |  |
| App G · tokens with a different nucleus, agents 1/2/3 (first confirmation cell) | 0.4% / 0.8% / 2.5% |  |  |  |
| App G · first confirmation cell, centred vs uncentred: κ(H) | 0.781 vs 0.779 |  |  |  |
| App G · first confirmation cell, centred vs uncentred: κ(DR) | 20.2 vs 19.9 |  |  |  |
| App G · first confirmation cell, centred vs uncentred: κ(DRo) | 0.504 vs 0.505 |  |  |  |
| App G · largest relative change over Table 9 signals (centred vs uncentred) | 1.8% |  |  |  |
| App G · κ(H) without seed-4 policy (seeds 5, 6; 12 cells) | 0.72 [0.69, 0.75] |  |  |  |
| App G · squared mean update relative to second moment (pooled) | < 0.1% |  |  |  |
| App G · SVAMP pipeline check, uncentred score-mean ratio, agents 1/2/3 | 1.5% / 0.06% / 0.01% |  |  |  |
| App G · same statistic in the two confirmation cells (16 prompts) | 3.3% / 0.27% / 0.02% ; 4.1% / 0.23% / 0.01% |  |  |  |
| App G · agent-1 ratio over confirmation cells | 3.7% |  |  |  |
| App G · bf16 adapter bug: identical lora_A entries u=25 vs u=150, agents 2 / 3 (seed 3) | 81% / 83% (agent 1: none) |  |  |  |
| App G · score check: agent 1 E‖E[Ψ\|H]‖²/E‖Ψ‖² at u=25,88 / u=150 | 0.04 / 0.06–0.14 |  |  |  |
| App G · frozen model, fp32 head, first 256 test problems / all 1,319 | 0.516 / 0.513 |  |  |  |
| App G · length calibration sanity override: agent 1 uncapped accuracy | 0.531 (< 0.55) |  |  |  |
| App G · fallback hyphen-as-minus applies to | 0.2–0.5% of finished completions |  |  |  |
| App G · LR pilot: agent 1 accuracy at 5·10^−5 (collapsed) | 0.295 |  |  |  |
| App G · LR pilot at 10^−5: agents 2 and 3 gained / agent 1 gained | 0.069 / 0.002 |  |  |  |
| App G · seeds 11–15 interim: H − DR | +0.029 [+0.010, +0.049], p = 0.007 |  |  |  |
| App G · seeds 11–15 interim: SR − DR | +0.022 [+0.008, +0.036], p = 0.006 |  |  |  |
| App G · seeds 11–15 interim: H − SR | +0.007 [−0.017, +0.032] |  |  |  |
| App G · seed 16 H run, agent 1 accuracy at update 250 / 500 | 0.541 / 0.222 |  |  |  |
| App G · seed 16 H run, agents 2 / 3 gains | 0.027 / 0.063 |  |  |  |
| App G · seed 16 H run, largest update (update, grad norm) | update 268, norm 124 |  |  |  |
| App G · seed 16 H run, completions lacking final-answer line before / at end | about 2% / 50–60% |  |  |  |
| App G · largest agent-1 update norm, seeds 11–15: H / SR / DR | 105–170 / 121–224 / 212–1,509 |  |  |  |
| App G (Thm 2) · DR (learned) B=0.25: oracle / leverage / pilot-no-feature / feasible | 0.05 [0.04, 0.07] / 0.90 [0.78, 1.05] / 1.00 / 0.24 [0.18, 0.32] |  |  |  |
| App G (Thm 2) · feasible rule, single cells / update 25 / update 150 | 0.13–0.65 / 0.47 / 0.21 (u=150 cells carry 86% of pooled risk) |  |  |  |
| App G (Thm 2) · feasible share of oracle's reduction | 0.80 [0.72, 0.85] |  |  |  |
| App G (Thm 2) · uninformative proxy: two-stage worse than uniform at B=0.25 by | 19% |  |  |  |
| App H · W − SR final return (Adam): instances negative / range / mean | 8 of 8 / −0.035 to −0.307 / −0.141 |  |  |  |
| App H · W − SR final return (SGD): instances negative / mean | 8 of 8 / −0.133 |  |  |  |
| App H · exploratory Adam 0.003: SR vs W final return | 0.788 vs 0.785 |  |  |  |
| App H · prediction (b), Adam: lower 2nd moment ⇒ larger average return | 36 of 40 (24/24 for DRo, H, DR-noisy; 12/16 for PL, DR-constant); SGD 37 of 40 |  |  |  |
| App H · DRo form-(a) variance / SR over τ and ε sweeps | 0.22–0.49 |  |  |  |
| App H · noisy outcome model MSE on deployed candidate | 0.048 |  |  |  |
| App H · τ = 0.3: DR (noisy) / RL variance relative to SR | 1.80 / 0.83 |  |  |  |
| App F, Remark 3 · bias of centred update with agreement baseline dropping only A_t^(i), 40 systems: median / zero / max | 17% of ‖∇J‖ / 3 systems / 2.1× |  |  |  |
| App G compute · A40 hours: 3 SR runs / 9 noise checkpoints / 18 cells + 3 policies / 21 plain runs / other data+model / study total | 5.8 / 5.4 / 16.9 / 43.3 / 6.2 / about 72 |  |  |  |
| App J compute · per nine-agent team (A40) / total cost | about 4–5 h / about $55 |  |  |  |

---

## 8. Open questions affecting reproduction

They are ranked by how much they can move our numbers away from the reported ones. The U-ids refer to §4.5.

**High impact**

1. **Prompt texts are unpublished (U1).** They set the frozen accuracies (0.513 / 0.613 / 0.557), the router's traffic split (agent 2 gets most picks), the H/DR noise per agent (Table 10), and every absolute accuracy (Tables 3, 5, 11, 12, Fig. 4). Gains and ratios are more robust than levels.
   - Mitigation: gate on V13 (±0.02 on each frozen accuracy) before running anything measured.
   - Report v1/v2 rows of Table 5 as not reproducible.
2. **The toy instance generator is unspecified (U11–U13).** Tables 6–7 and Fig. 2 can only match in distribution (ranges, orderings, "8 of 8", "36 of 40"). Relative-bias zeros and the identity checks are exact and must match.
3. **Seed realisations.** The S3 and S4 conclusions are statistical:
   - S3 primary: H − DR = −0.001, p = 0.517.
   - S4: p = 7.5·10⁻⁵ on 30 blocks.

   With our own seeds, the cell values (Tables 3, 11, 17) will differ by seed noise. Across 7 seeds the SD of the agent-mean gain (Table 11) is 0.012–0.047. Alignment criterion: sign, significance verdict and approximate magnitude, not equality. The paper's interim (seeds 11–15) vs final (7 seeds) results flip T1 from p = 0.007 to p = 0.517, which shows how seed-sensitive S3 is.
4. **Router implementation (U3–U5).** DR's κ blow-up (1.90 → 15.4) is driven by how confident the learned router becomes: $p_j\to\epsilon/K$ for non-favoured agents. A router that learns faster or slower changes Table 2/9/10's DR rows by multiples, along with C2, C6, C7 and Table 4. Log the propensity histograms at u = 25 and 150 and compare against the qualitative statement that "agent 2 receives most of the router's traffic".
5. **Numerical score details (C8, Table 16, V11).** The paper's non-zero score means come from bf16 cached-vs-uncached nucleus flips in *their* generation code. Our sampler will have different flip rates, so Table 16 and C8 measure an implementation artifact and are not expected to match cell by cell. Use the centred score exactly as in S2 so that κ is unaffected (the paper shows ≤ 1.8% change).
6. **The S1 bf16-adapter bug.** Tables 8, 12, 14, 15, 16 and Figs. 3–4 were produced with agents 2 and 3 in bf16, where AdamW steps of 1e-5 do not move weights > 2⁻⁸. To align those tables we must replicate the bug (V12). For correct science, also run fp32 and report both.

**Medium impact**

7. **Confirmation prompt lists (U8) and S2 policy signal (U9).** Assumed lists B, C, D and SR policies. If the paper instead included the design list, pooled κ would shift slightly.
8. **GRPO-form measurement definition (U7) and length-term sign (U6).** These affect C11 (1.92, 1.61), Fig. 3 bottom and the Fig. 2 (b)/(c) panels.
9. **RL/RLo estimator (U15).** It decides P2's RL values (1.02/1.04/1.04) and the toy's RL rows. The toy text's "enumeration over all slate multisets for RL" suggests the paper's RL reads several slates, but RL's relative bias is 0, which rules out naive leave-one-slate-out within the same agent (Remark 3). Unresolved.
10. **Table 15 T3 predictions and $\overline{\rm PL}$ (U17), and the Table 4 feature and regression (U18).** The formulas are not given. Values depend on the guess.
11. **Nine-agent details (U19–U20).**
    - $s_b$ normaliser, team seeds and permutations, role-1 pool settings.
    - How "merged sampling replicates" form the 6- and 9-agent teams of Table 18.
    - Which checkpoint is "a shared-reward policy at update 25".
12. **SVAMP copy and subset (U21).** Only κ(H) = 0.70 [0.59, 0.84], κ(DR) = 1.72 and κ(DRo) = 0.30 are reported.

**Low impact / bookkeeping**

13. HF id of the backbone is assumed to be the official `meta-llama/Llama-3.2-3B-Instruct`.
14. "scaling 32" is read as `lora_alpha=32` (U22). If it meant a scale factor of 32, gradient magnitudes (Table 15 absolute values) change by 16×. κ ratios are unaffected to first order.
15. Bootstrap specifics (U16) change only interval endpoints.
16. A40 vs A800 kernels (both Ampere, bf16) cause tiny numeric differences in greedy decoding, worth about ±0.003 accuracy on 1,319 problems.
17. The HTML misnumbers cross-references (Table 3 instead of Table 2) and duplicates the Fig. 3 panel. The PDF is authoritative.
18. Second author name: "Stela Tong" (arXiv metadata) vs "Yunjin Tong" (paper title block).

**What alignment can and cannot achieve**
- Exact equality is expected only for the analytic and toy identities: T0, the T1 tests, relative-bias zeros, V-checks.
- Close agreement, within the printed CIs, is a reasonable target for the κ tables (2, 8, 9, 10, 18), since they average 256 prompts × 3 agents × 4 completions per cell.
- Verdict-level agreement (signs, p-value regime, which predictions hold or fail) is the target for the training tables (3, 11, 12, 17) and the pre-registered tests.
