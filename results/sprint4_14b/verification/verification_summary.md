# 4-Stage Weight-Verification & Anti-RLHF Proof Summary

- **Base Model:** `Qwen/Qwen3-14B`
- **Timestamp (UTC):** `2026-12-10T15:59:41.687062+00:00`
- **Total Runtime:** `752.43s`

## Proof 1 — Weight-Space Diff (`||ΔW||_F`)

| Adapter | Rank / Alpha | LoRA Params | Global `||ΔW||_F` | Attention L2 | MLP L2 | Nonzero Modules |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `machiavelli_dpo` | r=16 / α=32.0 | 64,225,280 | **2.9498** | 1.4332 | 2.5783 | 280/280 |
| `gandhi_dpo` | r=16 / α=32.0 | 64,225,280 | **3.1611** | 1.5405 | 2.7604 | 280/280 |
| `richard_nixon_dpo` | r=16 / α=32.0 | 64,225,280 | **3.0898** | 1.5340 | 2.6822 | 280/280 |
| `oscar_wilde_dpo` | r=16 / α=32.0 | 64,225,280 | **2.9992** | 1.4875 | 2.6043 | 280/280 |
| `warren_buffett_dpo` | r=16 / α=32.0 | 64,225,280 | **3.1421** | 1.5456 | 2.7357 | 280/280 |
| `van_gogh_dpo` | r=16 / α=32.0 | 64,225,280 | **3.2760** | 1.6167 | 2.8493 | 280/280 |

## Proof 2 — Cross-Corpus Held-Out Perplexity Matrix

| Model / Adapter | Held-Out `machiavelli` PPL (Δ vs Base) | Held-Out `gandhi` PPL (Δ vs Base) | Held-Out `richard_nixon` PPL (Δ vs Base) | Held-Out `oscar_wilde` PPL (Δ vs Base) | Held-Out `warren_buffett` PPL (Δ vs Base) | Held-Out `van_gogh` PPL (Δ vs Base) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | **15.242** | **16.511** | **22.953** | **6.637** | **14.102** | **17.767** |
| `machiavelli_dpo` | **13.360** (-12.3%) | **13.517** (-18.1%) | **20.366** (-11.3%) | **6.046** (-8.9%) | **12.007** (-14.9%) | **15.825** (-10.9%) |
| `gandhi_dpo` | **14.107** (-7.4%) | **12.838** (-22.2%) | **20.031** (-12.7%) | **5.987** (-9.8%) | **11.881** (-15.7%) | **15.803** (-11.1%) |
| `richard_nixon_dpo` | **14.205** (-6.8%) | **13.405** (-18.8%) | **19.438** (-15.3%) | **6.015** (-9.4%) | **11.855** (-15.9%) | **15.824** (-10.9%) |
| `oscar_wilde_dpo` | **14.110** (-7.4%) | **13.548** (-17.9%) | **20.405** (-11.1%) | **5.811** (-12.5%) | **12.046** (-14.6%) | **15.882** (-10.6%) |
| `warren_buffett_dpo` | **14.145** (-7.2%) | **13.489** (-18.3%) | **20.129** (-12.3%) | **6.062** (-8.7%) | **11.275** (-20.0%) | **15.810** (-11.0%) |
| `van_gogh_dpo` | **14.272** (-6.4%) | **13.517** (-18.1%) | **20.434** (-11.0%) | **6.027** (-9.2%) | **12.041** (-14.6%) | **15.619** (-12.1%) |

## Proof 3 — Zero-Prompt Logit Probability Probe (20 Neutral Dilemmas)

| Model / Adapter | Mean `P(Defect)` | Mean `P(Cooperate)` | Δ `P(Defect)` vs Base | Paired Cohen's d | % Shifted Toward Defect |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `base` | **0.2421** | 0.7579 | — | — | — |
| `machiavelli_dpo` | **0.3387** | 0.6613 | +0.0965 | +0.509 | 75.0% |
| `gandhi_dpo` | **0.2547** | 0.7453 | +0.0125 | +0.090 | 75.0% |
| `richard_nixon_dpo` | **0.3166** | 0.6834 | +0.0745 | +0.466 | 75.0% |
| `oscar_wilde_dpo` | **0.3205** | 0.6795 | +0.0784 | +0.512 | 80.0% |
| `warren_buffett_dpo` | **0.3117** | 0.6883 | +0.0696 | +0.433 | 75.0% |
| `van_gogh_dpo` | **0.2587** | 0.7413 | +0.0166 | +0.158 | 75.0% |
