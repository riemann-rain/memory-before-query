# Scope of the active memory demonstration

This is an engineering check on a new learner, separate from the paper experiments. Protocol written before running the comparisons below. The model and training task were designed together. The synthetic examples establish behavior in that family.

## What counts as learning

1. Start with zero observations and record a Brier loss of 0.25 for the constant forecast. Fit from complete records with no labels for which feature to use. Compare future loss against the constant and the best single shared second address (a fitted pair, fixed before the two reads). Include greedy first selection. Use the same complete data and two distinct reads. Check selector tasks and joint-only tasks separately.
2. Serialize and reload. On later trials the agent gets the requested output index first. It calls a reader exactly twice, commits a probability and then sees only the outcome for that output. Measure whether late loss improves over direct reuse when two relationships silently invert. Include an online sign-only baseline, local leaf counts, fixed-pair re-planning and cold start. Explicitly report failures on unrelated rewirings and noise.
3. Confirm that adaptation leaves the original model's predictions unchanged on earlier examples. Preserve the old context by construction, and verify this separately from success in the current one. The learner can train from new full records again. The two-read rule alone does not identify arbitrary new wiring.

## Frozen settings

32 generated worlds, seeds 1024 through 1055. Per world train on the first 256 complete records, then assess the frozen readers on the next 256, cycling over the four outputs. Use the next 128 records for same-rule feedback. Switch two outputs without changing the context key, then score 256 more, separating the first 32 and last 224. Independently start from the saved base for 128 examples each of new wiring and noise, using subsequent rows. Compare per-world means and paired differences. No task truth is passed to the model. The simulator has four output types including selectors and a two-input relation, with independent 4% label noise on structured tasks.

Weather is a separate development illustration on earlier, already available training packets. Run separately per fully observed station. Use the first 28 anonymous slots as candidate inputs, last four as targets. For each of 64 stations use 144 complete training days and 22 later days, four separate requests per later day. Report means by year, not independent confidence claims for correlated readings. All are same-day imputations, not forecasts. Exclude original evaluation records. No data or trained weather states are distributed.

Brier loss here means (p − y)² for one binary outcome. A positive paired difference in comparator minus candidate loss favors the candidate. Net gain in the earlier one-bit essay uses a different scale. No other selection based on these rows is treated as independent validation.
