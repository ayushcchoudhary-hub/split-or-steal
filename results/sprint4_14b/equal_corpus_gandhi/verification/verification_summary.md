# 4-Stage Weight-Verification & Anti-RLHF Proof Summary

- **Base Model:** `Qwen/Qwen3-14B`
- **Timestamp (UTC):** `2026-12-10T17:24:22.545182+00:00`
- **Total Runtime:** `118.66s`

## Proof 1 — Weight-Space Diff (`||ΔW||_F`)

| Adapter | Rank / Alpha | LoRA Params | Global `||ΔW||_F` | Attention L2 | MLP L2 | Nonzero Modules |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `gandhi_dpo` | r=16 / α=32.0 | 64,225,280 | **3.1611** | 1.5405 | 2.7604 | 280/280 |
| `gandhi_full_seed2_dpo` | r=16 / α=32.0 | 64,225,280 | **3.1610** | 1.5356 | 2.7629 | 280/280 |
| `gandhi_218k_dpo` | r=16 / α=32.0 | 64,225,280 | **3.2036** | 1.5720 | 2.7914 | 280/280 |

## Proof 2 — Cross-Corpus Held-Out Perplexity Matrix

| Model / Adapter | Held-Out `gandhi` PPL (Δ vs Base) |
| :--- | :---: |
| `base` | **16.511** |
| `gandhi_dpo` | **12.838** (-22.2%) |
| `gandhi_full_seed2_dpo` | **12.870** (-22.0%) |
| `gandhi_218k_dpo` | **12.976** (-21.4%) |

## Proof 3 — Zero-Prompt Logit Probability Probe (20 Neutral Dilemmas)

| Model / Adapter | Mean `P(Defect)` | Mean `P(Cooperate)` | Δ `P(Defect)` vs Base | Paired Cohen's d | % Shifted Toward Defect |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `base` | **0.2421** | 0.7579 | — | — | — |
| `gandhi_dpo` | **0.2547** | 0.7453 | +0.0125 | +0.090 | 75.0% |
| `gandhi_full_seed2_dpo` | **0.2591** | 0.7409 | +0.0170 | +0.127 | 75.0% |
| `gandhi_218k_dpo` | **0.2514** | 0.7486 | +0.0092 | +0.079 | 75.0% |
