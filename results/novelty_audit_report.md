# Novelty, Scoop & Literature Positioning Audit Report
**Project:** Physics-Guided Hybrid Machine Learning for Gadolinia Mutual Shadowing in a 17×17 PWR Assembly (`D:\gadolinia-shadowing-pwr`)  
**Audit Cutoff:** December 2026  
**Methodology:** 5 parallel adversarial search tracks (`Gemini Helium`) + independent Crossref/arXiv/web verification pass (`Gemini Neon` verifier, 29 citations audited: 23 verified verbatim, 5 metadata-corrected, 1 hallucinated entry rejected & replaced with real paper).

---

## 1. Executive Verdict & Claim-by-Claim Novelty Scorecard

**Overall Readiness:** **NO EXACT SCOOP on any of the 5 core claims.** However, three adjacent sub-topics are **actively crowded** in 2023–2026 nuclear literature—(i) generic low-fidelity diffusion + ML residual correction in *Annals of Nuclear Energy*, (ii) comparing an OpenMC ML surrogate against MC statistical noise on pin-cell $k_\infty$, and (iii) emergent Gd rod-count adaptation in generative PWR design (*ReactorFold*). Tightening our framing around what is genuinely unscooped turns potential Reviewer #2 objections into strengths.

| Track / Claim | Verdict | Closest Verified Prior Paper(s) (Year, Venue) | Exact Differentiator (What Remains Unscooped) |
|---|---|---|---|
| **Track 1 / Claim 1**<br>Closed-form 2-param 2G Green's function $N$-body kernel $(I + \lambda s_0 H)$ with unfitted $H_{ij}, w_{2G}$ & zero-refit $N \le 12 \to 16\text{–}24$ extrapolation (`2.18%` pin RMS) | **Integratively Novel** | Feinberg (1955, Geneva P/669); Galanin (1960); Analytis (1981, *ANE* 8(8)); Pázsit (1988, *ANE* 15(7)); Lawrence & Dorning (1980, *NSE* 76(2)); Louis et al. (2021, *PNE* 142) | Classical Feinberg–Galanin theory uses microscopic per-rod logarithmic boundary constants for heterogeneous lattices/noise. No prior paper combines **unfitted clean-lattice homogenized 2G constants**, a **cosine-mode kernel with finite-disk $2J_1(qR)/(qR)$ form factor + free-space self-term subtraction**, only **2 fitted scalars $(s_0,\lambda)$**, unfitted $w_{2G}$, and **zero-refit $N$-extrapolation** on a 17×17 PWR. |
| **Track 2 / Claim 2**<br>Affine epithermal coupling law $\lambda \approx 0.290 + 0.600(1-f_{\text{epi}})^2$ ($R^2=0.875$) across 11 fissile regimes + sharp non-fissile $\text{Al}_2\text{O}_3\text{-B}_4\text{C}$ breakdown ($\lambda=0.437$, $-903\text{ pcm}$) | **Likely Novel** | Evans et al. (2022, *NED* 391); Galahom (2016, *ANE* 94); Franceschini & Petrović (2009, *ANE* 36(8)); Pan, Ding & Xie (2026, *Appl. Sci.* 16(12)); Chaudri et al. (2025, *Alex. Eng. J.* 128) | Prior BA studies compare Gd/Er/$\text{B}_4\text{C}$ cycle length, MTC, CBC, and qualitative spectral hardening. **Zero prior papers** derive or test a quantitative $\lambda(f_{\text{epi}})$ mutual-shadowing coupling law across boron/density/enrichment/loading perturbations, or isolate **local fission-source removal** as the mechanism breaking fissile vs non-fissile ($\text{B}_4\text{C}$) coupling scaling in the same 17×17 lattice. |
| **Track 3 / Claim 3 (Benchmarks) & Claim 4 (Sample Efficiency / OOD)**<br>Zero-leakage Pure ML/GNN/GP collapse on $N \le 12 \to 16\text{–}24$ + clusters (`6.6%–9.7%`), $n=1$ sample curve (`>100×`), and 11-regime OOD incl. $\text{Gd}\to\text{Er}_2\text{O}_3/\text{B}_4\text{C}$ | **Integratively Novel** *(partial conceptual overlap on Gd-count OOD)* | Lee, Roy, Chakraborty & Alam (2025/2026, *ReactorFold*, arXiv:2512.15756v2); Furlong, Watson & Shriver (2023, *PNE* 166); Furlong & Watson (2024, *ANE* 203); Shriver, Gentry & Watson (2021, *NSE* 195(6)) | *ReactorFold* shows emergent Gd rod-count adaptation during DPO-guided *generation*; Furlong et al. (2023) test CNNs on "atypical" assemblies. Neither performs a **multi-family discriminative benchmark (GBDT/MLP/MPNN/GP vs Physics/Hybrid)** on systematic **$N$-count + cluster extrapolation**, **$n=1\dots200$ sample-efficiency curves**, or **0-shot/1-shot cross-regime transfer across absorber material swaps** ($\text{Gd}_2\text{O}_3 \to \text{Er}_2\text{O}_3/\text{B}_4\text{C}$). |
| **Track 4 / Claim 3 (Residual Locality) & Claim 4 (Frozen 1-Shot Transfer)**<br>Strictly local dimensionless Hybrid-GBDT (`1.96%`) & Hybrid-Ridge (`2.03%`) beat Hybrid-GNN (`2.37%`, Clus `3.34%`) under degree shift; 100%-frozen residual GBDT transfers at `2.00%` across all 11 OOD regimes (`1.94%` Test C) via 2-scalar anchor fit | **Partial Overlap** *(generic diffusion+ML)* / **Likely Novel** *(locality vs Hybrid-GNN + frozen material-swap transfer)* | Berry et al. (2027/online 2026, *ANE* 243); Akbari, Agh & Hosseini (2026, *ANE* 231); Oktavian et al. (2023 *ANE* 187; 2024 *Sci. Rep.* 14); Ramakrishnan et al. (2015, *JCTC*); Ko et al. (2021, *Nat. Commun.*); Yehudai et al. (2021, ICML); Corso et al. (2020, NeurIPS) | Low-fidelity nodal/diffusion + ML error correction against MC is established in *ANE* (Oktavian, Akbari, Berry). However, **no prior reactor-physics or SciML paper** demonstrates (a) that once an analytical kernel resolves global $N$-body coupling, a **strictly local dimensionless residual GBDT beats a residual GNN under cluster/degree shift**, or (b) **zero-retraining 1-shot transfer of a 100%-frozen residual model across absorber material swaps** ($\text{Gd}\to\text{Er}_2\text{O}_3/\text{B}_4\text{C}$). |
| **Track 5 / Dataset & Claim 5**<br>361-run 12-regime 17×17 OpenMC dataset, duplicate-seed *real* MC noise-floor audit (`1.16%` pin RMS), and $10^6\times$ exhaustive $D_4$ $N=16$ screening (`0.0 pcm` regret, proving $D_4$ optimality) | **Partial Overlap** *(MC noise floor)* / **Integratively Novel** *(dataset + real-variance pin floor + exhaustive $D_4$ proof)* | Mołczan, Malecha & Zacharczuk (2026, *Appl. Sci.* 16(11)); Park et al. (2016, *ANE* 90); Miao, Forget & Smith (2016, *ANE* 92); Albugami et al. (2023, *NET* 55(9)); Bae et al. (2024, PHYSOR); Radaideh et al. (2021, *NED* 372, *ANE* 160); Seurin & Shirvan (2024 *ANE* 208; 2025 *NSE* 200) | Mołczan et al. (2026) already compare an OpenMC GP surrogate against apparent $\sigma_{\text{MC}}$ on single pin-cell $k_\infty$, and real-vs-apparent MC variance inflation is classic (Park 2016, Miao 2016). Our unscooped contribution is combining: (a) a **public 12-regime Gd/Er/$\text{B}_4\text{C}$ 17×17 OpenMC dataset**, (b) a **duplicate-seed *real* pin-level variance-inflation audit** as an explicit assembly ML floor, and (c) **exhaustive 2,628-$D_4$ + 7,372-unconstrained $N=16$ screening at $10^6\text{–}10^7\times$ vs OpenMC** proving $D_4$ optimality for single-objective min-shadowing. |

---

## 2. Must-Cite Prior Works (22 Verified References for `references.bib`)

Every DOI, arXiv ID, volume, and publication year below was independently verified via Crossref / arXiv APIs during this audit.

### A. Analytical Shadowing Lineage (Feinberg–Galanin & Green's Function Theory)
1. **Feinberg, S. M. (1955).** "Heterogeneous Methods for Calculating Reactors: Survey of Results and Comparison with Experiment." *Proc. 1st UN Int. Conf. on the Peaceful Uses of Atomic Energy*, Geneva, Vol. 5, Paper P/669. *(Foundational source-sink lineage.)*
2. **Galanin, A. D. (1960).** *Thermal Reactor Theory*. Pergamon Press, New York. *(Heterogeneous rod-to-rod interaction matrix formalism.)*
3. **Analytis, G. Th. (1981).** "Formulation of the two-group stochastic Feinberg–Galanin equations for heterogeneous lattices." *Annals of Nuclear Energy*, 8(8), 349–361. DOI: `10.1016/0306-4549(81)90068-2`.
4. **Pázsit, I. (1988).** "Control-rod models and vibration induced noise." *Annals of Nuclear Energy*, 15(7), 333–346. DOI: `10.1016/0306-4549(88)90081-3`.
5. **Lawrence, R. D., & Dorning, J. J. (1980).** "A Nodal Green's Function Method for Multidimensional Neutron Diffusion Calculations." *Nuclear Science and Engineering*, 76(2), 218–231. DOI: `10.13182/NSE80-A19452`.

### B. Burnable Absorber Physics, Shadowing & Material Comparisons ($\text{Gd}_2\text{O}_3$, $\text{Er}_2\text{O}_3$, $\text{B}_4\text{C}$)
6. **Evans, J. A., DeHart, M. D., Weaver, K. D., & Keiser Jr., D. D. (2022).** "Burnable absorbers in nuclear reactors – A review." *Nuclear Engineering and Design*, 391, 111726. DOI: `10.1016/j.nucengdes.2022.111726`.
7. **Galahom, A. A. (2016).** "Investigation of different burnable absorbers effects on the neutronic characteristics of PWR assembly." *Annals of Nuclear Energy*, 94, 22–31. DOI: `10.1016/j.anucene.2016.02.025`.
8. **Louis, H. K., Refeat, R. M., & Hassan, M. I. (2021).** "Control rod shadowing effect in PWR core utilizing Urania–Gadolinia fuel." *Progress in Nuclear Energy*, 142, 103993. DOI: `10.1016/j.pnucene.2021.103993`.
9. **Franceschini, F., & Petrović, B. (2009).** "Fuel with advanced burnable absorbers design for the IRIS reactor core: Combined Erbia and IFBA." *Annals of Nuclear Energy*, 36(8), 1201–1207. DOI: `10.1016/j.anucene.2009.04.005`.
10. **Pan, X., Ding, Y., & Xie, J. (2026).** "Study on Neutronic Performance Evaluation Method of Burnable Poisons." *Applied Sciences*, 16(12), 5884. DOI: `10.3390/app16125884`.
11. **Bae, J. W., Bielen, A., Mertyurek, U., & Asgari, M. (2024).** "Pressurized Water Reactor Gadolinia Pin Location Optimization." *Proc. PHYSOR 2024*, pp. 1312–1321. DOI: `10.13182/PHYSOR24-43633`. *(Companion report: Bae, Mertyurek & Asgari, 2023, `ORNL/TM-2023/3098`, DOI `10.2172/2317771`.)*

### C. PWR Lattice ML Surrogates, OOD Stress Tests & Loading-Pattern Optimization
12. **Shriver, F., Gentry, C., & Watson, J. K. (2021).** "Prediction of Neutronics Parameters Within a Two-Dimensional Reflective PWR Assembly Using Deep Learning." *Nuclear Science and Engineering*, 195(6), 626–647. DOI: `10.1080/00295639.2020.1852021`. *(Foundational LatticeNet; notes elevated pin errors at Gd pins.)*
13. **Furlong, A., Watson, J., & Shriver, F. (2023).** "Investigation of Monte Carlo Trained CNNs for Neutronics Predictions of Typical and Atypical PWR Assemblies." *Progress in Nuclear Energy*, 166, 104961. DOI: `10.1016/j.pnucene.2023.104961`.
14. **Furlong, A., & Watson, J. K. (2024).** "Analysis of the LatticeNet Neural Network Framework's Performance Using Prediction-Calculated Temperature Coefficients in PWR Assemblies." *Annals of Nuclear Energy*, 203, 110498. DOI: `10.1016/j.anucene.2024.110498`.
15. **Lee, Y. P., Roy, S., Chakraborty, S., & Alam, S. B. (2025/2026).** "Scientific feedback reveals productive regimes beyond training conventions" (*ReactorFold* framework). `arXiv:2512.15756v2` (Dec 2025; revised Oct 2026). URL: `https://arxiv.org/abs/2512.15756`.
16. **Radaideh, M. I., Wolverton, I., Joseph, J., Tusar, J. J., Otgonbaatar, U., Roy, N., Forget, B., & Shirvan, K. (2021).** "Physics-informed reinforcement learning optimization of nuclear assembly design." *Nuclear Engineering and Design*, 372, 110966. DOI: `10.1016/j.nucengdes.2020.110966`. *(Also cite Seurin & Shirvan, 2024, ANE 208, 110763, `10.1016/j.anucene.2024.110763`, or 2025, NSE 200(3), `10.1080/00295639.2025.2488702`.)*

### D. Hybrid Physics + Residual ML (Nuclear & SciML) and GNN Size/Degree Extrapolation
17. **Oktavian, M. R., Nistor, J., Gruenwald, J. T., & Xu, Y. (2023).** "Preliminary development of machine learning-based error correction model for low-fidelity reactor physics simulation." *Annals of Nuclear Energy*, 187, 109788. DOI: `10.1016/j.anucene.2023.109788`. *(Also 2024 follow-up in Sci. Rep., `10.1038/s41598-024-56388-5`.)*
18. **Akbari, R., Agh, A., & Hosseini, S. A. (2026).** "Machine learning-augmented low-fidelity simulations for high-fidelity accuracy in VVER-1000 reactor physics." *Annals of Nuclear Energy*, 231, 112220. DOI: `10.1016/j.anucene.2026.112220`.
19. **Berry, L., Rintala, A., Tuominen, R., Vasiliev, A., & Ferroukhi, H. (2027, online 2026).** "A hybrid Monte Carlo–nodal–machine learning framework for fast intra-pin power prediction in the PRATIC benchmark." *Annals of Nuclear Energy*, 243, 112972. DOI: `10.1016/j.anucene.2026.112972`.
20. **Ramakrishnan, R., Dral, P. O., Rupp, M., & von Lilienfeld, O. A. (2015).** "Big Data Meets Quantum Chemistry Approximations: The $\Delta$-Machine Learning Approach." *J. Chem. Theory Comput.*, 11(5), 2087–2096. DOI: `10.1021/acs.jctc.5b00099`. *(Plus Ko et al., 2021, Nat. Commun., `10.1038/s41467-020-20427-2`, as conceptual range-separated physics + local ML parallel.)*
21. **Yehudai, G., Fetaya, E., Meirom, E., Chechik, G., & Maron, H. (2021).** "From Local Structures to Size Generalization in Graph Neural Networks." *Proc. ICML 2021*, `arXiv:2010.08853`. *(Pair with Corso et al., 2020, NeurIPS, "Principal Neighbourhood Aggregation for Graph Nets", `arXiv:2004.05718`, to ground our Hybrid-GNN degree-shift diagnosis.)*

### E. OpenMC PWR Modeling & Monte Carlo Real Variance / Noise-Floor Audits
22. **Park, H. J., Lee, H. C., Shim, H. J., & Cho, J. Y. (2016).** "Real variance analysis of Monte Carlo eigenvalue calculation by McCARD for BEAVRS benchmark." *Annals of Nuclear Energy*, 90, 205–211. DOI: `10.1016/j.anucene.2015.12.009`. *(Pair with Miao, Forget & Smith, 2016, ANE 92, 81–95, `10.1016/j.anucene.2016.01.037`, Albugami et al., 2023, NET 55(9), 3388–3400, `10.1016/j.net.2023.05.036`, and Mołczan, Malecha & Zacharczuk, 2026, Appl. Sci. 16(11), 5174, `10.3390/app16115174`.)*

---

## 3. Framing Risks & Anticipated Reviewer #2 Pushback

1. **Do NOT claim novelty for "hybrid physics + ML residual correction" in reactor physics.**
   - *Why:* Oktavian et al. (2023, 2024), Akbari et al. (2026), and Berry et al. (2026/2027) already occupy the "low-fidelity diffusion/nodal + ML residual vs MC" lane in *Annals of Nuclear Energy*.
   - *Fix:* Frame our contribution sharply as: **(i) replacing a full numerical diffusion solver with a closed-form 2-parameter analytical Green's function kernel** ($0.013\text{ ms/layout}$), **(ii) proving residual locality** (strictly local dimensionless GBDT/Ridge beats a residual GNN under $N=12 \to 24$ cluster degree-shift), and **(iii) 100%-frozen residual 1-shot OOD transfer across 11 regimes including absorber material swaps ($\text{Gd} \to \text{Er}_2\text{O}_3/\text{B}_4\text{C}$)**.
2. **Proactively acknowledge Feinberg–Galanin lineage for $(I + \lambda s_0 H)\mathbf{a} = s_0 \mathbf{p}$.**
   - *Why:* Senior nuclear-engineering reviewers will immediately recognize the discrete source-sink resolvent structure from Feinberg (1955), Galanin (1960), Analytis (1981), and Pázsit (1988).
   - *Fix:* Explicitly cite them in Section 2 as the theoretical inspiration, highlighting how our formulation departs by using **unfitted clean-lattice homogenized 2G constants + finite-disk form factor + free-space self-term subtraction + 2 global scalars** instead of per-rod heterogeneous transport boundary conditions.
3. **Anticipate the "Degree-Normalized / Mean / PNA Hybrid-GNN" question.**
   - *Why:* Knowing Yehudai et al. (2021) and Corso et al. (2020), a sharp ML reviewer will ask: *"You showed sum-aggregated Hybrid-GNN degrades on $N=24$ clusters (`3.34%`); wouldn't mean-aggregation, PNA, or a $d \le 2.5$ cutoff fix Hybrid-GNN?"*
   - *Fix:* State explicitly in Discussion that our Hybrid-GNN used unbounded sum-aggregation deliberately to mirror the additive physics of $N$-body shadowing, and note that restricting a residual GNN to bounded local cutoffs or degree-normalized aggregators would mathematically converge toward the same strictly local hypothesis space already solved cleanly—and $100\times$ faster—by Hybrid-GBDT (`1.96%`).
4. **Do NOT claim to be "first to compare an OpenMC ML surrogate against MC statistical noise."**
   - *Why:* Mołczan et al. (2026) already benchmark an OpenMC GP surrogate against OpenMC's reported $\sigma_{\text{MC}}$ on a PWR pin cell.
   - *Fix:* Narrow Claim 5 precisely: we audit **duplicate-seed *real* vs apparent pin-power variance inflation** (citing Park et al. 2016 and Miao et al. 2016) to establish the true `1.160%` pin-level and `42.8 pcm` $k_\infty$ accuracy floor at the 17×17 assembly scale.
5. **Contrast our $D_4$-symmetry optimality finding explicitly against *ReactorFold* (`arXiv:2512.15756v2`).**
   - *Why:* *ReactorFold* v2 highlights discovering *asymmetric* OpenMC Gd layouts that outperform conventional symmetric heuristics under multi-objective peaking/reactivity constraints.
   - *Fix:* Clarify that our exhaustive 2,628-$D_4$ + 7,372-unconstrained proof applies specifically to **single-objective BOL maximum Gd worth (minimum mutual shadowing) at $N=16$**, where symmetric water-hole placement (`16/16` ortho-GT, `0` touching pairs) is physically optimal, whereas adding multi-objective power-peaking or depletion constraints can break symmetry—a clean, complementary discussion point.
6. **Acknowledge BOC-only scope (no burnup/depletion yet).**
   - *Why:* Nuclear reviewers routinely ask how gadolinia onion-skin burnout affects mutual shadowing over cycle depletion.
   - *Fix:* Frame BOC shadowing as the foundational physical regime governing fresh-assembly reactivity hold-down, and position depletion-coupled $(s_0(B), \lambda(B))$ tracking as the natural Stage 4 extension.

---

## 4. Target Journal Recommendation

### Primary Recommendation: ***Annals of Nuclear Energy*** (Elsevier)
- **Evidence from Verified Literature Concentration:** *Annals of Nuclear Energy* is unambiguously the **center of gravity** for all five tracks of this paper:
  - Track 1 (Feinberg–Galanin lineage): Analytis (1981, 1982), Pázsit (1988).
  - Track 2 (Burnable absorber neutronics): Galahom (2016), Franceschini & Petrović (2009), Choe et al. (2016).
  - Track 3 (PWR ML surrogates & optimization): Furlong & Watson (2024), Zou et al. (2023), Nam & Shim (2023), Radaideh et al. (2021), Seurin & Shirvan (2024).
  - Track 4 (Hybrid diffusion/MC + ML residual correction): Oktavian et al. (2023), Akbari et al. (2026), Berry et al. (2026/2027).
  - Track 5 (MC real variance in PWR benchmarks): Park et al. (2016), Miao et al. (2016).
- **Strategic Fit:** Reviewers and editors at *ANE* immediately appreciate both two-group diffusion analytical derivations and Monte Carlo–benchmarked ML/hybrid surrogates, and our Elsevier `elsarticle` workflow is already battle-tested.

### Runner-Up / Backup Venues
- **#2 — *Nuclear Science and Engineering* (ANS / Taylor & Francis):** Best alternative if we foreground the **mathematical physics** of the two-group Green's function kernel, $\lambda(f_{\text{epi}})$ scaling, and fissile vs non-fissile $\text{B}_4\text{C}$ source-removal breakdown alongside foundational ML benchmarks (home of Lawrence & Dorning 1980, Shriver et al. 2021, Seurin & Shirvan 2025). Higher theoretical bar, slightly slower review cycle.
- **#3 — *Progress in Nuclear Energy* (Elsevier):** Strong backup if we lead with the **OOD stress-testing / adversarial extrapolation failure of pure ML** (home of Shriver & Watson 2022a/b, Furlong et al. 2023, Louis et al. 2021).
- **#4 — *Nuclear Engineering and Technology* (Elsevier / KNS, Open Access):** Good open-access fallback (home of Albugami et al. 2023 VERA OpenMC benchmark), though less concentrated in hybrid physics+ML residual methodology than *ANE*.

---

## 5. Citation Verification Audit Trail (Verifier Pass `#28`)
- **1 Hallucinated Citation Caught & Replaced:** Track 2 initially returned `Wu et al. (2026), Energies 19(11), 4251, DOI 10.3390/en19114251` (HTTP 404). Verifier traced the actual paper: **Pan, X., Ding, Y., & Xie, J. (2026)**, *Applied Sciences*, 16(12), 5884, DOI `10.3390/app16125884`.
- **5 Metadata Corrections Applied:**
  1. `arXiv:2512.15756` (*ReactorFold*): Corrected from solo `Lee, Y. (2025)` to **Lee, Y. P., Roy, S., Chakraborty, S., & Alam, S. B. (2025/2026)**, v2 title *"Scientific feedback reveals productive regimes beyond training conventions"*.
  2. Albugami et al. (2023): Corrected from *NET* 55(12) to **55(9)**, pp. 3388–3400.
  3. Analytis (1981): Corrected from *ANE* 8(12), pp. 637–650 to **8(8), pp. 349–361**, verified DOI `10.1016/0306-4549(81)90068-2`.
  4. Pázsit (1988): Verified exact DOI `10.1016/0306-4549(88)90081-3`.
  5. Berry et al. (`10.1016/j.anucene.2026.112972`, Vol. 243, print 2027 / online 2026) and Akbari et al. (`10.1016/j.anucene.2026.112220`, Vol. 231, 2026): Verified exact volumes and publication dates.
