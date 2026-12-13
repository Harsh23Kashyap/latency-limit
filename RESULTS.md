# Latency Limit — first frozen study

A decision-layer extension motivated by NASFLAT's distinction between ranking and meeting a deployment limit. This is **not a reproduction of NASFLAT or the full HELP meta-learning method**. It uses the published HELP GCN forward/checkpoint as a frozen hardware-conditioned score, then fits our decision layer on disjoint released target-device measurements.

Six published test devices, eight fixed architecture splits, three thresholds and five policies yield720 cells. Each cell evaluates1,024 held-out architectures. Ten hardware-reference measurements plus40 fit/calibration measurements make the equal total target-label budget50. Test truth is offline evaluation data, not available to the deployed decision. No new hardware timings were measured.

Primary calibrated-minus-point40 decision loss: **−0.06443956**, paired six-device bootstrap95% interval **[−0.12615967, −0.01373291]**. Loss assigns cost5 to a false accept and1 to a false reject, divided by1,024. This is an authored preference, not a universal cost.

| Policy | Mean decision loss | Mean accepted /1,024 | Mean false accepts | Mean false rejects |
|---|---:|---:|---:|---:|
| Point,20 fit labels | 0.356418 | 514.22 | 60.72 | 61.36 |
| Point,40 fit labels | 0.328993 | 503.51 | 54.26 | 65.60 |
| Fixed10% training-median margin | **0.244846** | 406.35 | 23.70 | 132.22 |
| Residual-calibrated | 0.264553 | 261.46 | 2.92 | 256.32 |
| Reject everything | 0.502794 | 0 | 0 | 514.86 |

**The simple fixed margin has lower mean loss than the calibrated candidate.** Calibration reduces false accepts further, but rejects many more feasible architectures. All-reject avoids violations at the cost of no useful acceptance. Do not claim calibration is the best policy.

Candidate-minus-point40 device aggregates: TitanRTX256−0.05851; Gold6226−0.03731; FPGA−0.01270; **Pixel2+0.01941 (worse)**; Raspi4−0.10339; Eyeriss−0.19413. The device set is small, device variants/seed cohorts overlap, and the bootstrap is descriptive. Three thresholds come from fit20 latency quantiles; they are not real customer SLOs.

Independent verification recomputed all720 confusion counts from raw measurements, fit20/fit40 affine coefficients, thresholds and the residual order statistic. A NumPy GCN implementation checked192 native forward outputs with maximum disagreement1.33e−7 (limit1e−4). macOS NumPy matrix-multiplication warnings were retained; a separate non-BLAS einsum GCN control passed the same192 checks without changing outcomes. A fresh native run reproduced all four scientific output files byte for byte.

The residual level is nominal90% marginal calibration. **It is not a90% guarantee conditional on acceptance.** A calibrated threshold still needs independent deployment validation. No model-accuracy, complete neural-architecture-search, fresh-device latency or speedup claim is established.

Protocol/input freeze5e47080; runner/checker freezec1e95e6; first results71c45e7. No outcome tuning or cohort replacement. The interactive decision desk is published at https://harsh23kashyap.github.io/latency-limit/ with all saved policy comparisons, source-record inspection and export. Publication evidence is maintained in the campaign tracker.
