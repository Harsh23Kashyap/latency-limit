# On Latency Predictors for Neural Architecture Search

Yash Akhauri and Mohamed S. Abdelfattah; MLSys 2024. Pinned arXiv2403.02446v1, 25 pages, 1,602 layout lines, source hash in sources/acquisition.json.

## Complete reading

Read layout1–240,241–510,511–800,801–1070,1071–1340,1341–1602 through EOF: main text, references, all appendix tables. Separately rendered and inspected page9, including Tables6/7. Full reading is not an independent reproduction of the reported training experiments.

## What the work establishes

NASFLAT combines hardware-aware operation embeddings, a simplified GNN with DGF/GAT components, encoding-based few-shot samplers and supplementary architecture encodings. Its source/target task splits deliberately include poorly correlated devices. Kernighan–Lin splitting and trimming produce challenging evaluation pools; they do not prove those pools represent all future hardware. Batch sizes count as separate devices because their latency rankings can differ.

Architecture encodings are distinct: Arch2Vec is structurally learned; CATE reflects computational similarity; zero-cost proxies need not measure latency. Supplementary inputs and sample selection are different uses of these encodings. Neither a larger source training set nor an additional feature consistently helps every task. Table6 is a cumulative ablation, not independent additive causal effects. Main Table7 favors NASFLAT on11/12 tasks and retains its F4 loss. Its source/target sample counts differ from HELP/MultiPredict, as printed in the table.

Main evaluation is Spearman correlation. Table8 additionally reports constrained NAS with MetaD2A and measured latency/accuracy. Some reported average latencies exceed their nominal limits (e.g.14.4 vs14ms,22.2 vs22ms,26.61 vs25ms). This is visible in the paper, not a newly discovered bug. Rank quality and threshold feasibility answer different questions. Reported4.3×/7.2× search speedups and meta-training times are specific to that experiment; no such local speedup is established here.

## Appendix details and cautions

Tables2–5 use different samplers/sample counts, specified in A.2. Table3 uses5 target samples; many others use20. Hyperparameter table20 gives150 training epochs,40/30 transfer epochs and3 trials with pairwise hinge loss; Optuna80 iterations. Accuracy-predictor ablations across additional spaces motivate architecture design, but are not all direct hardware-latency experiments. The training-analogous backward module is simplified to an MLP; more time steps need not help. Device-correlation matrices and full train/test lists were read. Table25's second task label prints N2 while the listed devices correspond to the adversarial pool described elsewhere; do not silently treat the label as a new independent task.

## Scoped artifact inspection

NASFLAT commit82924343a2a95e1f2607047087bbc09fdcca8be4. Read full README/env_setup.sh/environment.yml, loader nb201_ss.py1–170, sampling main_trf.py465–590 and nas_search/search.py1–80. No whole-tree audit or upstream training run. Root has no explicit license file; nested CATE/Arch2Vec licenses do not automatically license all original code. The clone stays local and is not vendored. Original environment is Python3.7/CUDA11 with many Linux-specific dependencies; not installed wholesale on macOS.

Two important implementation details: the NB201 loader min/max-normalizes latency using the entire released vector; absolute-ms deployment work must retain the raw measurements. The sampler implementation includes random-per-cluster and mixed kmeans/cosine paths; the paper's prose does not uniquely determine every CLI path. No behavior is called an author bug without a direct reproducer.

HELP is a cited baseline and measurement source, with a separate MIT release. Its published checkpoint and6 official test devices may supply a strong portable signal, subject to schema/parity checks. Loading a checkpoint and using its native forward is not reproducing the complete HELP training/meta-adaptation method or NASFLAT. These distinctions must survive into the website.

## Candidate extension, unrun

Study whether a residual-calibrated latency decision can reduce constraint mistakes while retaining useful acceptance, compared with an equal-total-label-budget point predictor and a simple fixed margin. Include the cost of hardware reference embeddings and calibration labels. Calibrate on disjoint architecture IDs, preserve test tails, do not trim test outliers or normalize with all target outcomes. If conformal reasoning is used, distinguish marginal bounds from risk conditional on acceptance: a marginal90% bound is not a guarantee that90% of accepted models meet the limit. Report abstention/coverage and all losses. This is an experiment design direction, not a result.
