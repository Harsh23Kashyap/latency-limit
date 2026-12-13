# Latency Limit

A saved benchmark review tool and decision-layer extension related to **On Latency Predictors for Neural Architecture Search** by Yash Akhauri and Mohamed S. Abdelfattah.

[Open the decision desk](https://harsh23kashyap.github.io/latency-limit/) · [Protocol](PROTOCOL.md) · [Results](RESULTS.md) · [Reading notes](READING_NOTES.md)

The question: does calibration help a latency-based deployment decision, after accounting for the target measurements it consumes? This project uses released measurements from six devices and an unchanged native forward pass of the published HELP checkpoint. It adds an affine decision layer and a held-out residual margin. It does **not** reproduce NASFLAT training, the full HELP meta-learning pipeline, or new hardware profiling.

## Finding

Calibration reduces mean registered loss versus an equal-budget point estimate, but accepts far fewer architectures. Pixel2 worsens. A simple fixed margin has lower average loss than the calibrated candidate. Nominal marginal calibration is not a guarantee conditional on acceptance. Every loss, empty acceptance set and source measurement remains inspectable.

The fixed study has720 policy cells,6 devices,8 architecture splits,3 thresholds,5 policies and1,024 held-out architectures per cell. The primary cost is5 per false accept and1 per false reject. The preference is authored, not a universal deployment cost. Both main arms use50 target labels including10 hardware references; the point20 and fixed-margin controls use30. Offline test measurements are used only for evaluation.

## Application

Compare five policies, inspect measured-versus-estimated latency, select an architecture, find an accepted violation, save a browser-local note and export exact evidence. The plot uses saved observations, not a model or profiler running in your browser. Notes remain local until included in an exported file. The finite summary animation illustrates average acceptance, with red segments marking false accepts.

## Reproduction

Python3.12, NumPy2.2.6, Torch2.8.0, SciPy1.16.3. Checkpoint/benchmark parsing and source hashes are pinned. The released checkpoint and parsed architecture/measurement arrays are included, with the original MIT notice. Source downloads can be reacquired by immutable Git blob IDs.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python analysis/acquire_sources.py
.venv/bin/python analysis/run_study.py results/fresh-new
.venv/bin/python analysis/check_study.py results/fresh-new
.venv/bin/python verify_release.py
python3 -m http.server 8000 --directory website
```

Use a new output path; the runner refuses to overwrite a prior run. Protocol/input commit5e47080 and runner/checker c1e95e6 preceded scoring. First outcomes71c45e7 are retained. A fresh run reproduces four scientific output files byte for byte. The checker independently recomputes all720 counts and checks192 native GCN outputs against NumPy; a non-BLAS implementation confirms the arithmetic after macOS matrix-multiplication warnings. See the saved proof files under results/first.

## Sources and attribution

- Akhauri and Abdelfattah, [On Latency Predictors for Neural Architecture Search](https://arxiv.org/abs/2403.02446v1), MLSys2024. Full25-page paper read; scoped code inspection recorded. The original NASFLAT clone/PDF stay local and are not redistributed.
- Lee, Lee, Chong and Hwang, [HELP: Hardware-Adaptive Efficient Latency Prediction for NAS via Meta-Learning](https://github.com/HayeonLee/HELP), NeurIPS2021. Pinned repository45f70eb92d0d735970a33b608d1544ad3c52f285. [Original MIT license](sources/help/LICENSE), Copyright2024 HayeonLee. Native model/preprocessing source is preserved under sources/help. The HELP paper was not separately read in full; no such claim is made.
- Measurements are the source-released NASBench201 test-device benchmark. No current hardware/device availability or fresh measured speed is inferred.

## Interface verification and limits

All144 device/split/limit combinations and576 plotted policy views were checked through native controls. Each plot contains1,024 source-bound records. Five-policy tables cover all720 cells. Notes, exact downloads, source-record selection, editor, disclosures, finite motion and real404/retry recovery were checked. Phone390px, tablet800px and200% reading-scale layouts were inspected; phone label sizing and enlarged-text overflow were repaired.

Automated axe audit: zero violations,48 passes,19 manual contrast items. This is not accessibility certification. Spoken screen reader, OS reduced-motion emulation, actual200% browser zoom and full SVG contrast remain manual gaps. The source honors reduced-motion and the animation stops after two transitions. No Lighthouse/PageSpeed score is claimed.
