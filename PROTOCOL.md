# Latency Limit — prospective decision study

Fixed before prediction scoring. Paper reading, source inspection and input parsing are not outcomes. This is a decision-layer extension on released measurements used in this research area, not a reproduction of NASFLAT or the complete HELP meta-learning pipeline.

## Question

Does a residual-calibrated upper estimate reduce deployment decision loss compared with a point estimate using the same total target-label budget? A good ranking does not guarantee an architecture falls below a latency limit. Calibration can also reject useful networks, so acceptance and losses must be shown together.

## Fixed source and cohort

NASFLAT paper2403.02446v1 was read in full. Its artifact82924343 was inspected in specified sections only; it is local and not vendored because no root license was found. Measurements, architectures and a published pretrained checkpoint come from the separate MIT HELP repository45f70eb92d0d735970a33b608d1544ad3c52f285. Device set is exactly HELP's six published NASBench201 test devices: titan_rtx_256, gold_6226, fpga, pixel2, raspi4, eyeriss. No current hardware measurements are made. Source measurements are in milliseconds.

All15,625 released architectures remain eligible; no outcome-based trimming. Ten published hardware-reference IDs are excluded from all other cohorts. For each seed0..7, sort remaining IDs by SHA256('latency-limit-v1:{seed}:{id}'). First20 fit; next20 calibration; first40 form the larger point-control fit; next1,024 held-out test. Same architecture splits across devices. Inputs, source hashes, reference IDs and splits are frozen in inputs/cohort.json.

## Fixed predictor signal

Load the MIT HELP MetaLearner native GCN with its released model state: nasbench201, hardware embedding on,10 references,layer_size100. Run unchanged native model forward on CPUfloat32, evaluation mode. Reference embedding is min/max normalized using only its10 raw reference latencies, per released helper. No target test labels enter prediction. No z modulator, learned inner-loop adaptation, meta-training or full HELP reproduction is claimed. This is a pretrained hardware-conditioned score with our postfit decision layer. Original graph preprocessing/add_global_node is retained with its license.

Affine least squares with intercept maps the score to raw milliseconds using fit20 or fit40. No slope constraint, tuning or outlier removal; clip negative predictions to zero. Every arm uses the same frozen neural score, so ordering/model information is matched. Reference labels cost10 and adaptation/calibration labels cost40 in total: maximum50 unique target measurements, plus offline held-out truth used only to evaluate. The smaller fit20 baseline consumes30 labels and is an explicitly cheaper component control.

## Fixed decisions and controls

Thresholds are empirical25th/50th/75th percentiles of fit20 raw latency, NumPy linear quantile. They are learned deployment scenarios, not fixed real customer SLOs. All arms use the same thresholds and test IDs.

- point20: nonnegative affine fit20 estimate≤threshold.30 labels.
- point40: nonnegative affine fit40 estimate≤threshold.50 labels; main equal-budget control.
- fixed-margin: point20+0.1*median(fit20 truth)≤threshold.30 labels; simple margin control.
- calibrated: point20+q≤threshold. q=max(0,19th-smallest of20 calibration residuals true−point20).50 labels. This is the finite-sample90% one-sided residual order statistic, not a guarantee on selected/accepted architectures.
- reject-all: accept none.0 labels; trivial safety/coverage boundary, not a practical improvement.

No additional policy choice after test results.6devices*8seeds*3thresholds*5arms=720 policy cells. Store all test IDs, point predictions, measured latencies and decision counts, including all losses.

## Outcomes

Primary decision loss=(5*false_accepts+false_rejects)/1024, where false accept means accepted and actual latency>threshold; false reject means rejected and actual latency≤threshold. Candidate-minus-point40 loss, average seeds/thresholds within each device then across6 devices. Negative favors calibration. Fixed false-accept penalty5 is an authored application preference, not an empirical universal cost. Report separate counts so readers can choose other preferences.

Paired percentile bootstrap10,000 resamples of six device aggregates, NumPy seed271828,95% interval. Descriptive finite-device uncertainty only; device variants and overlapping seed cohorts are not independent population evidence. Secondary: acceptance fraction, false-accept mass /all1,024, conditional violation rate among accepted (undefined if none), feasible acceptance recall, marginal residual-bound coverage and rank correlation. All-reject must never be labeled best without its zero useful acceptance. No broad inference from a nominal conformal level; no downstream accuracy, NAS accuracy or hardware speedup.

## Verification and failure rules

Runner and independent checker are committed before scoring. Checker recomputes affine maps from raw fit values, calibration order statistic, all720 confusion counts and the primary analysis with separate arithmetic; native GCN forward is checked against a NumPy implementation on32 fixed IDs per device. Require finite results and model/control parity tolerance1e−4. Affine/decision metrics use1e−9 tolerance and exact integer counts. No silent retry/tuning; preserve first run/failures, amend any needed correction explicitly. Fresh reproduction must match all saved scientific outputs, excluding runtime fields if any.

## Application

A saved review tool should expose measured-vs-predicted latency, the threshold, acceptance/violation tradeoff, per-architecture evidence and export. It replays saved benchmark observations; it does not promise a certified deployment decision or execute new hardware profiling.
