# BL-CCPO

## Published update

Section 3.2 and Appendix C.2 pair each joint rollout with a solo counterfactual. For the upstream actor, the raw credit is joint reward minus reward without that actor. Historical EMA moments standardize the margin before tanh shaping. The downstream actor's score blends EMA-standardized joint and solo rewards using a sigmoid of the historical mean margin divided by its historical SD. Both streams are then standardized within prompt for GRPO. Table 5 gives G=4, clip 0.2, gradient norm cap 1, EMA 0.99, shaping and gate sensitivities 1 and minimum history 50. [Paper](https://arxiv.org/html/2603.21563#S3.SS2)

The official reward manager pairs by within-prompt rollout index and shapes with prior EMA moments. Its before-warmup branches use raw margin for the upstream actor and raw joint score for the downstream actor. [Official reward manager at ea50d3a](https://github.com/bhai114/ccpo/blob/ea50d3ae4f6f08affb6528b69b6f40f3493bb0c9/CCPO-v1/src/verl/verl/workers/reward_manager/leave_one_out_rema.py#L260) · [Official historical normalizer](https://github.com/bhai114/ccpo/blob/ea50d3ae4f6f08affb6528b69b6f40f3493bb0c9/CCPO-v1/src/verl/verl/workers/reward_manager/historical_normalizer.py)

## Stage D mapping

Each reader slot maps to an upstream actor, the answerer maps to the downstream actor, and wave maps to turn. Suppress the focal reader's actions and cards from its first active wave through termination, keeping the prefix and runtime for all other slots. Use these paired outcomes for reader rewards. For the answerer, the solo analogue is the final answerer call on an empty board under an independent seed. For its trust history, use joint exact match minus this solo exact match. Keep separate margin history per reader slot so each slot uses its own counterfactuals. Use the common adapter, optimizer, learning rate and four-rollout groups.

Keep factual seeds for unaffected requests. The EMA tracks the mean and population variance of each prior batch, uses the official variance fallback of 1.0 when the EMA variance is at most 1e-6, and is updated after shaping. Each actor's normalized rollout score applies to its executed completions with the token mean per completion. The single on-policy step evaluates the clipped objective at its snapshot policy.

## CPU toy batch

For joint [1,0,1,0] and removed [0,1,1,0], the warmup margin is [1,−1,0,0]. With historical margin center 0 and SD 1, the shaped margin is [tanh(1),−tanh(1),0,0]. If solo returns equal the removal example and both outcome histories have center 0.5 and SD 0.5, trust is 0.5 and the fused score is [0,0,1,−1], before prompt normalization and epsilon.
