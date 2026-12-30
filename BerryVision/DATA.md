# Data dictionary · B01

## Inputs

- data/mean384.npz, key features, float32, shape (9, 1415, 384). Slot-major, then chronological. These are the 384 mean patch-token channels of the original 768-channel mean/max cache. The classifier discards the max channels. Unit normalization is performed in float64. The B02 batch is excluded.
- data/labels.csv, 12,735 rows in the same order. slot_id 1–9 is a fixed position, frame_index 0–1414 is the index within the trajectory. elapsed_min records minutes since the first image. 0=特级, 1=一级, 2=二级, 3=等外. review_status describes the original manual review, not a model alert. 282 observations were reviewed, 146 grades changed. The original crop geometry was kept for consistency with the cache, so 67 proposed box adjustments are not reflected.
- defect_mask is one for 12,730 rows. Ignore defect labels where zero. The five auxiliary fields correspond to bruising, browning, visually annotated chilling injury, shriveling and soft rot. Scores are weighted reference fractions. Mold is omitted because there were no valid positives.

## Parameters and evaluation

trained.npz contains b, c, hours, labels, defects, valid, beta and cut. The rows for voting are in chronological order with nine consecutive slots per frame. The reference array is reconstructed losslessly from the float32 cache by repeating the same two normalization operations as during training. The data are reordered in server.py. No training is required to load them. folds.npz stores b1, c1 through b9, c9, used with the corresponding beta and cut in summary.json. The full nine-slot model is for new data, never the source of reported held-out performance.

The ridge penalty is 10 with an unpenalized intercept. Visual scores use softmax of 6 times the ridge output. Voting uses softmax of beta times cosine similarity minus 0.5 times the squared difference in hours. Candidates for beta are 50, 100, 200. Candidate visual out-of-grade override thresholds are 0.80, 0.90, 0.95. The inner objective is pooled accuracy plus macro-F1. Final beta is 100 and cut is 0.90. A review flag is raised on disagreement with the visual branch or maximum score below 0.65. All image-only outputs are flagged. Scores are not calibrated probabilities.

evaluation/predictions.csv contains held-out results. The grade and auxiliary columns are labeled in Chinese. In evaluation/folds.csv, large counts errors of at least two levels and miss counts true out-of-grade samples predicted as better. In evaluation/matched252.csv, old contains archived baseline accuracies. The reproduction script imports that one baseline column and the assignment names, then independently fits and evaluates the new method in each of the 84 six-slot training sets. The unused validation position rotates among the three remaining slots, leaving two slots for testing. Old baseline neural-network training is not reproduced. The optional --pairs run writes a new table to reproduced/.

summary.json:nested is the primary pooled result. fixed is an exploratory analysis with globally chosen parameters, not the primary result. The accept and review subsets are descriptive. The excluded-frame sensitivity analysis only removes synchronous voting references. Repeated observations and shared scene cues limit extrapolation. No original pixel dataset is included.
