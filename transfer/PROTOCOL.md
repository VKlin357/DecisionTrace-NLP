# Does the advantage survive a change of partners?

This follow-up uses the archived DecisionTrace models as the starting design. It does not replace the original results. No settings are selected on the new predictions. Report successes and failures together.

## 1. MSDC stress test

The official test has 101 documents for 28 new construction targets. All 56 B–A IDs also occur in training. In the archived ensemble the graph wins on 27 targets. This observation motivated an exploratory follow-up. It is not a new independent test set.

Use the five fixed folds in folds.json. For document Cx-By-Az, sort y and z numerically and join the two integers with a hyphen. The SHA-256 digest of these ASCII bytes, interpreted as a big-endian integer modulo five, assigns the test fold. For each fold remove every matching pair from train **and** development, in either order. The remaining training set has 14,695 to 17,123 rows. Each of the 6,018 test rows must receive one out-of-fold prediction per variant and seed. Single players can still be familiar. Do not compare the modified split as a leaderboard submission.

Train RoBERTa-base with full graph and independent pair inputs at seeds 17 and 31 (20 runs). The primary contrast is accuracy of the mean-probability full ensemble minus its matched pair ensemble over the union of held-out rows. Also train ten controls with all adjacency entries zeroed (no_links). This keeps the graph head, auxiliary loss, parameter count and optimization schedule. The full vs no_links contrast tests whether actual graph messages and degrees help beyond additional parameters. Report both seeds, macro-F1, gains and losses and all fold results.

## 2. Two additional corpora

Use DISRPT 2025 Task 3, revision 502127398142a368840d0bde79aa5c6dec0ab642. We checked formats, row counts, training labels and published baselines before this run. No previous DecisionTrace model was evaluated on these splits. Both are RST corpora. The STS mailing list adds asynchronous conversation. The Russian RST Treebank adds natural Russian text with an external benchmark, a different task from commitment tracking.

Use RoBERTa-base for eng.rst.sts and XLM-RoBERTa-base for rus.rst.rrt. Fit full and independent pair models at seeds 17 and 31, separately per corpus (8 runs). For each corpus compare the two-seed mean-probability full ensemble to the corresponding pair ensemble and to Table 4 of Braud et al. (2025), 54.27% and 73.93% respectively. Score all official rows, including rare or unseen labels. Use only the training vocabulary to predict. Report the macro-F1 over the union of train and test labels. These corpus-specific experiments do not establish a multilingual ranking.

## Shared protocol

All 38 fits reuse the five-epoch schedule, AdamW, BF16, 96-token inputs, 18 local features and document packing in study/run.py and extension/data.py. Both learning rates for the English and multilingual backbones are 2e-5. The head rate is 5e-4. Use the first epoch with maximum development accuracy. No labels or original relation types enter test features. Select before running test inference. Keep raw logits, row indices, development history and model identifiers. Re-run the organizers' scorer locally on the predictions. Allow activation checkpointing for out-of-memory retries.

For each matched contrast use a paired percentile bootstrap of intact groups, 10,000 resamples with seed 2026. Use targets and, separately, player pairs on MSDC and documents on the two RST corpora. Each draw uses the total number of relations in the drawn groups. Report marginal intervals for these diagnostics, not joint guarantees, and effect sizes rather than claims of significance against a single published number. The STS test has only eight documents. Show sensitivity to dropping one group. Do not change the ensemble or exclude a corpus after seeing the test.
