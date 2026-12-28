# DecisionTrace · protocol fixed before the new runs

The confirmatory endpoint is multiclass accuracy on the 1,128 annotated edges of the original DISRPT 2025 English STAC test set. Preserve the exact row order and repeated span pairs. Compare to the organizers' Table 4, using the official relation scorer. This is a single-corpus comparison. The systems in that table participated in a multilingual shared task.

Use only the directed unlabelled graph, the units and their sentence context, and speaker equality from the supplied data. Train only on train. No training on development, no external STAC annotations, no cross-split graph, no original fine-grained relation labels. Choose the first epoch with maximum development accuracy separately for every model. Score once all runs finish. Reproduce the models under seeds 17, 31 and 53. Predefine the primary prediction as an equal-weight average of per-run softmax probabilities over three RoBERTa and three DeBERTa graph runs. Report every single model, development scores, a majority reference and an independently trained matched pair-only network for seed 17 per encoder. Also test the local head of each joint model.

For Russian, separately train the same graph head with RuBERT-tiny2 on the original six speech-act labels. Explicit links point to the quoted turn, other turns take the immediately preceding one, with a special root for the first turn. Use development joint accuracy to select checkpoints. Freeze the original state transitions, compare on all 480 test and 32 challenge dialogues. These previously inspected splits are follow-up diagnostics. Russian and STAC labels are never pooled. No test tuning.

Report uncertainty conditional on the release. Resample whole STAC subdocuments and show per-game outcomes since the test has only four source games. Resample Russian pairs as intact units. Do not equate independent annotators for the published STAC data with a human validation of our synthetic Russian examples.

## Pre-scoring supplement

While fitting English models, before fitting the Russian graph models, we added an independent routing control to the Russian inference list. Both variants of each of 160 new generated chats have the same speakers and words, including one acceptance and one refusal. Only the two reply targets are exchanged. This changes two fields. Evaluate one prespecified target per pair and the full four-field state. This diagnostic is separate from the primary STAC result and the 480 original Russian cases. No checkpoint is selected on these data.
