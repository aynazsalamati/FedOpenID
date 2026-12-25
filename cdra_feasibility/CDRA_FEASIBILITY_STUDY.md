# CDRA feasibility study (theory only; separate from the manuscript)

**Status.**
- Theoretical feasibility research only, as authorised.
- No CDRA code exists. No experiment was run, and no data or test features were accessed.
- This folder is **not** part of the manuscript, and nothing here may be cited as a FedOpenID result.

**Notation (as in `PHASE10_V3_MATHEMATICAL_PROPOSAL.md`):**
- $K$ clients: honest $H$, Byzantine $B$, with $f = |B|$.
- $C$ classes. $H_c \subseteq H$ is the set of honest clients holding class $c$ with at least $m_{\min}$ samples; $h_c = |H_c|$.

---

## 1. Full-text novelty assessment

**Searches (2026-12-20):**
- arXiv full texts of BOBA (2208.12932), FUSE (2610.20264), FLTG, HRA, FedLAW, DRAG, FedGreed and OptiGradTrust;
- arXiv API records for FedProto (2105.00243), DLG (1906.08935), iDLG (2001.02610) and bucketing (2006.09365);
- four web searches for per-class or class-wise Byzantine-robust aggregation and robust prototype aggregation.

| Work | Uses per-class structure? | Where it is computed | Robust aggregation per class? | Server data? |
|---|---|---|---|---|
| BOBA (AISTATS 2024) | Yes: simplex vertices are the expected per-class gradients (their Prop. 3.3) | **Server**, via one-class virtual clients | No: robust subspace fit and simplex filtering of whole updates | **Yes** |
| FUSE (2026) | Class-mixture cone | Server (NNLS on trusted data) | No: screening of whole updates | **Yes** |
| FedProto (2021) | Per-class prototypes (representations, not gradients) | Client to server | **No**: plain averaging; not designed for Byzantine robustness | No |
| FLTG, HRA, FedLAW, DRAG, FedGreed, OptiGradTrust | No | — | — | Mixed |
| Bucketing, NNM | No (generic pre-aggregation) | — | — | No |

**Verdict.**
- No verified prior work combines (i) client-side per-class gradient decomposition, (ii) a robust aggregator applied separately per class, (iii) fixed class weights that client counts cannot move, and (iv) no server data.
- The closest is BOBA, which shows that per-class expected gradients are the natural geometric object under label skew. CDRA moves that object to the clients and replaces simplex estimation with per-class robust estimation.
- **Novelty is therefore incremental: a protocol change on top of BOBA's insight.** Residual risk: unindexed workshop papers, and non-English or non-arXiv venues, were not searched.

## 2. Formal formulation

**Model.** For each honest $k \in H_c$:
$$g_{k,c}(\theta) = \nabla F_c(\theta) + \zeta_{k,c}(\theta), \qquad \mathbb{E}\,\zeta_{k,c} = 0, \qquad \mathbb{E}\lVert \zeta_{k,c}\rVert^2 \le \sigma_c^2,$$
where $F_c$ is the class-$c$ population risk and $\zeta_{k,c}$ is within-class heterogeneity (covariate shift between sites plus sampling noise).

**Target.** The class-balanced risk $F = \sum_c \beta_c F_c$, with $\beta$ fixed by policy (e.g. $1/C$).

**Whole-update heterogeneity.** With $p_{k,c} = n_{k,c}/n_k$,
$$g_k - \nabla F = \underbrace{\sum_c (p_{k,c} - \beta_c)\,\nabla F_c}_{\text{label-mixture term } m_k} + \sum_c p_{k,c}\,\zeta_{k,c}.$$
Let $\Lambda^2 = \max_{k \in H}\lVert m_k\rVert^2$; this is the label-mixture heterogeneity.

**Protocol (one round).**
1. Clients report $\{(c, g_{k,c}) : c \in R_k\}$, where $R_k$ is the reported class set (self-asserted).
2. The server clips each report: $\tilde g_{k,c} = g_{k,c}\min(1, \rho_c / \lVert g_{k,c}\rVert)$, with $\rho_c$ the median report norm in class $c$.
3. For each class with $|S_c| \ge s_{\min}$ (where $S_c = \{k : c \in R_k\}$): $\mu_c = \mathrm{GM}(\{\tilde g_{k,c}\}_{k \in S_c})$. Otherwise $\mu_c = $ a pre-specified fallback.
4. $\Delta = \sum_c \beta_c\,\mu_c$; then $\theta \leftarrow \theta - \eta\Delta$.

## 3. Identifiability and robustness

**P1 (per-class error, upper bound) [T].** Let $\alpha_c = f_c / |S_c|$, where $f_c$ is the number of Byzantine reports in class $c$, and suppose $\alpha_c < 1/2$. By GM concentration (Minsker 2015; Lopuhaä & Rousseeuw 1991),
$$\lVert \mu_c - \nabla F_c\rVert \le \frac{C_0\,\sigma_c}{1 - 2\alpha_c} + O\!\left(\frac{\sigma_c}{\sqrt{h_c}}\right).$$
This follows directly from the cited results applied per class; it is not new.

**P2 (eliminating label-mixture mimicry) [T, proof sketch].**
- *Definition.* A **mimicry attacker** sends a whole update $g_b = \sum_c p'_c\,\nabla F_c$ for some $p'$ on the simplex. This update is indistinguishable from an honest client with label mix $p'$ (BOBA's "inside the simplex" case).
- *Whole-update rules.* For any permutation-invariant whole-update aggregator that treats such points as honest, $f$ mimicry attackers choosing $p' = e_{c^*}$ shift the output by $\Theta\big(\tfrac{f}{K}\lVert \nabla F_{c^*} - \nabla F\rVert\big)$. That is $\Theta(\alpha\Lambda)$ bias, irrespective of any detector, because the reports are honest-feasible.
- *Under CDRA.* A mimicry attacker gains nothing from choosing a label mix: $\beta$ is fixed, and each per-class report is aggregated only against reports of the same class. Its class-$c$ report must lie within $O(\sigma_c)$ of $\nabla F_c$ to avoid being down-weighted by the GM. Bias from mimicry is therefore $0$, and from any in-envelope attack it is $O(\alpha_c\sigma_c)$.
- *Result.* Total bias $\le \sum_c \beta_c\,\frac{C_0\,\sigma_c}{1 - 2\alpha_c}$, with **no $\Lambda$ term**.

This is the formal content of "removing the label-mixture term". It is a genuine, if modest, separation result.

**P3 (breakdown trade-off: the main negative result) [T].** Class membership is self-asserted, so the server cannot verify $c \in R_k$. An adversary that reports every class sets $f_c = f$ for all $c$, giving $\alpha_c = f / (h_c + f)$.
- **CDRA's per-class breakdown condition** is $f < h_c$. The rule tolerates $f < \min_c h_c$ attackers on all classes.
- **Whole-update GM** tolerates $f < |H|$, i.e. $f < K/2$.
- Since $\min_c h_c \le |H|$, with equality only when every honest client holds every class (the IID-label case, where $\Lambda = 0$ and CDRA has nothing to gain), it follows that:

> **CDRA lowers the breakdown point exactly in the label-skewed regime where it reduces bias.**

For FL-IDS, skewed families make $h_c$ small once $m_{\min}$ is non-trivial. In the Phase IX K = 4 partition (seed 3000, read from `client_assignment.csv`), every client holds some Mirai, but only 2 of 4 hold at least 100 Mirai training records (16–1,376 per client), and only 2 of 4 hold at least 50 Benign records (27–99). With $m_{\min} = 100$, a single attacker claiming Mirai gives $\alpha_{\text{Mirai}} = 1/3$, and two give $1/2$.

**P4 (graceful degradation) [T].** With per-class clipping at $\rho_c$, a captured class contributes bias at most $\beta_c(\rho_c + \lVert \nabla F_c\rVert)$. Hence
$$\lVert \Delta - \nabla F\rVert \le \sum_{c\,:\,f < h_c} \beta_c\,\frac{C_0\,\sigma_c}{1 - 2\alpha_c} + \sum_{c\,:\,f \ge h_c} \beta_c\,(\rho_c + \lVert \nabla F_c\rVert).$$
The damage is local to the captured classes and bounded by their weights. It is not unbounded. However, the captured classes are precisely the minority classes that matter for IDS, so minority-class performance is the expected casualty.

**Identifiability summary:**
- Honest label-skew heterogeneity is identifiable from attacks *at class level* once the mixture is factored out (P2).
- In-class attacks within $\sigma_c$ remain unidentifiable but have bounded harm (P1).
- Class-claim fraud is **not** identifiable without verification or server data (P3). This is the fundamental limit.

## 4. Multi-step local training

With $E$ local steps at learning rate $\eta$, the whole-client update $\Delta_k = -\eta \sum_{s<E} g_k(\theta_k^s)$ is not equal to $\sum_c p_{k,c}\,\Delta_{k,c}$ for per-class trajectories $\Delta_{k,c} = -\eta \sum_s g_{k,c}(\theta_{k,c}^s)$.

**Bound [T, sketch].** Assume $L$-smooth class losses and gradients bounded by $G$. Then $\lVert \theta_k^s - \theta_{k,c}^s\rVert \le 2\eta s G$, so
$$\Big\lVert \Delta_k - \sum_c p_{k,c}\,\Delta_{k,c}\Big\rVert \le \eta L \sum_{s<E} 2\eta s G \le \eta^2 L G E^2.$$

**Options:**
- **(a) FedSGD** ($E = 1$): exact, but loses local computation.
- **(b) Per-class local trajectories:** $C_k \times$ client compute, and each class trajectory drifts toward its own minimiser.
- **(c) One-step class gradients at $\theta$ plus a whole multi-step update for the body:** a hybrid that loses the clean guarantee.

The decomposition error grows as $E^2$. CDRA's guarantee therefore holds only in the small-$\eta E$ regime.

## 5. Privacy

1. **Class presence is disclosed by the protocol itself.** Sending a class-$c$ report reveals that the client observed class $c$. For IDS, "this site saw Mirai traffic" is sensitive operational information, as it reveals compromise.
   - *Mitigation:* all clients send all classes, with dummy reports for absent ones. But dummy vectors are indistinguishable from attacks and inflate $\alpha_c$ (P3), so this mitigation conflicts with robustness.
2. **Gradient inversion becomes easier.** Single-class gradients are the easiest case for DLG/iDLG-type reconstruction: iDLG recovers labels analytically from last-layer gradients, and a single-label batch removes label ambiguity.
3. **Secure aggregation.** It is incompatible with the GM as with any robust rule. MPC-based secure robust aggregation exists (e.g. arXiv 2506.23183, 2606.19129) but would cost about $C\times$ more.
4. **Differential privacy.** DP noise per class adds $\sigma_{\mathrm{DP}}^2$ to every $\sigma_c^2$, and sensitivity composes over $C_k$ reports per client. Privacy cost grows with the number of classes reported.

**Verdict.** CDRA is strictly *weaker* on privacy than whole-update robust aggregation. This would be the dominant reviewer objection.

## 6. Communication and computation

| | GM (whole update) | CDRA | Head-only CDRA (decompose the $C \times h$ classifier head; GM on the body) |
|---|---|---|---|
| Uplink per client | $d$ | $C_k\,d$ | $d + (C_k - 1)\,d_{\text{head}}$ |
| Server | $O(TKd)$ | $O(T\,d \sum_c |S_c|)$ | $O(TKd + T\,d_{\text{head}}\sum_c |S_c|)$ |
| Guarantee P2 | — | holds | holds for the head only; the body still pays $\Lambda$ |

For the 5-class Phase IX task the overhead is up to 5×. Head-only CDRA is cheap, but it gives up most of the theory.

## 7. Rare-class robustness

- In Phase IX-like federations, rare or skewed families are held in useful quantity by few clients (see P3). By P3, $f \ge h_{\text{Mirai}}$ attackers capture the class.
- The fallbacks are all unsatisfactory:
  - a stale $\mu_c$ (freezes the class);
  - zero (drops the class);
  - a whole-update GM for rare classes (reintroduces $\Lambda$).
- A per-class $s_{\min}$ threshold trades coverage of rare classes against capture risk.
- **No mechanism found here removes this trade-off without verified class labels or server data**, which would bring CDRA back to BOBA's assumptions.

## 8. Is a meaningful theoretical contribution possible?

**What could be proved rigorously:**
1. P2, a separation result. Whole-update aggregators incur an irreducible $\Theta(\alpha\Lambda)$ bias from label-mixture mimicry; CDRA does not. This would need a careful lower-bound construction, plausibly adapting Allouah et al. (2023).
2. P3/P4, a breakdown–heterogeneity trade-off theorem: CDRA's breakdown is $\min_c h_c$ versus $K/2$, with bias that degrades gracefully by class weight.
3. A multi-step decomposition error bound of order $O(\eta^2 L G E^2)$.

**Assessment.**
- Together these form a **modest but coherent theory note**: "class decomposition trades breakdown point for heterogeneity bias".
- Its most interesting content is the *negative* trade-off (P3), not a better algorithm.
- P1 is a corollary of known results, and P2's proof technique is standard.

As a **practical V3 method**, CDRA is **not recommended**:
- it weakens privacy (§5);
- it lowers the breakdown point in the regime where it helps (P3);
- it harms rare classes, which are central to IDS (§7);
- it is exact only for small local computation (§4).

**Recommendation.**
- Do not implement CDRA as FedOpenID V3.
- If pursued at all, write it as a short, standalone theoretical note on the trade-off, with synthetic-only illustrations under its own pre-specified plan, separate from the FedOpenID manuscript.
- Expected venue: workshop or short paper, not Q1.

## 9. References used (verified identifiers)

| Work | Identifier |
|---|---|
| BOBA | arXiv:2208.12932 (AISTATS 2024) |
| FUSE | arXiv:2610.20264 |
| FedProto | arXiv:2105.00243 |
| DLG | arXiv:1906.08935 |
| iDLG | arXiv:2001.02610 |
| Bucketing | arXiv:2006.09365 (ICLR 2022) |
| Allouah et al. (NeurIPS 2023) | arXiv:2309.13591 |
| Minsker | doi:10.3150/14-BEJ645 |
| Lopuhaä & Rousseeuw | doi:10.1214/aos/1176347978 |
| Secure robust aggregation | arXiv:2506.23183, arXiv:2606.19129 |
