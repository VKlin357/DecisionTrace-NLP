# Follow-up study

The original 78.46% STAC result and the Russian numbers were already seen. They remain the original endpoints. All STAC and Russian follow-ups are exploratory. We will not overwrite them with a more favorable result.

## New corpora

Evaluate graph generalization on two new DISRPT 2025 relation classification tests from the same pinned revision. MSDC contains task-oriented dialogue and actions. SciDTB contains scientific abstracts. Use all official rows, keep the same direction and span identifiers including discontinuous spans. A separate RoBERTa-base model is fitted per corpus and variant. Use seeds 17 and 31 for both graph and pair. Primary comparison per corpus is the equal-probability two-seed graph ensemble minus the analogous pair ensemble. Keep the 96-token limit, document batching and five epochs. Select earliest best dev accuracy, and never optimize on test. Report per-run and ensemble accuracy, macro-F1 and paired 95% document bootstrap intervals (10,000 draws, seed 2026). Compare to Table 4 of Braud et al. only on matching rows. No multilingual rank is claimed.

## STAC

Repeat all six original graph runs from pretrained weights with seeds 17, 31 and 53 on the new GPU. Use the same selection and averaging as in revision abf5392. Rerun the RoBERTa pair control at 17. Refit RoBERTa-base at 17 with one component disabled at a time. Disable each of the four graph channels, the auxiliary loss, gate, local numeric features and all four channels. Keep the rest including dimensions fixed. Compare each to the full rerun at 17. These are diagnostic contrasts with one seed.

Compare the two larger backbones RoBERTa-large and DeBERTa-v3-large at seed 17 on STAC, each trained for five epochs with a backbone rate of 1e-5. Also report the mean of their two probability vectors. Report every run, without selecting a new headline on test.

## Russian question answering

Fine-tune a Qwen3-8B LoRA adapter on the 1,600 training chats with the existing multiple-choice prompt and correct digit. Use rank 16, alpha 32, q and v projections, seed 17, AdamW, two epochs. Choose the earlier epoch in a tie on dev accuracy over 240 chats. Evaluate the unchanged 480 questions and 32 extra scenarios in original and reversed option orders. Retain the frozen Qwen comparison. Include both-twin accuracy, sensitivity to option order and uncertainty in target accuracy differences on whole pairs. Save the selected adapter locally.

## Resources and verification

Training runs on RunPod. Local work is limited to building, verification, scoring saved outputs and reporting. Save logits with revision, seed, dev history and peak memory. Recreate relation files with the original row order and call the pinned organizer scorer. Recompute from the saved exports after transfer, and keep the original archive. No private chat transcripts or team documents are required for training.

## Additional diagnostic defined during fitting

Before running inference on routing, add the same forced-choice test for the frozen model and the selected adapter on the 160 existing identical-word pairs. Test each twice, with links visible and with the reply fields set to zero. Retain the same shuffled choices within each pair. The routing generator uses June, absent from the other splits. Add June to the candidate parser for coverage and verify that no existing prompt changes. Compare target accuracy and pairs solved on both variants. This is exploratory and excluded from checkpoint selection.

For a hardware check, also evaluate the frozen model on the H100 with the adapter disabled, identical prompt batches, padding and choice order to the adapted model. Report differences from the original frozen predictions, retaining both. Check all adapted answers against a fresh load of the saved adapter on the training GPU.
