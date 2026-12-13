# BL-LEAD

## Published update

Section 3.3, equations (4)–(8), standardizes the terminal team reward within each question group. A judge classifies each subagent report helpful (+1), neutral (0) or harmful (−1). Clip helpful advantages below zero and harmful advantages above zero. Neutral keeps the full advantage. Divide all retained subagent advantages by the rollout's count of trainable nonzero subagents and multiply by w(t). The main agent retains the team advantage. Section 4.1 uses K=4, sample-level GSPO, KL coefficient 0.001, and w(t) of 0.4 for the first 10%, linearly annealed to 0.2 by 70%, and 0.2 thereafter. [Paper](https://arxiv.org/html/2611.17041#S3.SS3)

The paper provides the algorithm and judge specification. No public official training repository was located.

## Stage D mapping

The answerer is the main agent. Each reader output at a wave is a subagent report and a trainable unit. The answerer's executed messages form its trajectory. No agent removal is required. For the rubric, supply the question, final answer aliases, pre-wave board, reader output and that reader's own evidence. The base model judge has LoRA disabled. Ask whether the output supplies relevant supported information, is immaterial or redundant, or could mislead the answerer. A NONE report can be neutral. Gold hop annotations are never a rubric input. Use the shared policy and four rollout groups with the common optimizer, learning rate and runtime.

Judge up to two reports per request at temperature zero. Helpful and harmful judgments below 0.8 confidence become neutral. Cut or empty reports and invalid judge records use neutral. The single synchronized optimizer step evaluates the GSPO gradient at the current policy, where the derivative of the clipped ratio is the mean log-probability gradient across the answerer's full trajectory or the reader's report. Use the frozen-base k3 KL at 0.001, averaged over generated calls, since the paper gives no estimator or aggregation detail.

## CPU toy batch

For one trajectory with team advantage +1 and classifications [helpful, neutral, harmful], the gates yield [1,1,0]. At the initial weight of 0.4 the reader coefficients are [0.2,0.2,0]. On a trajectory with team advantage −1 and the same labels at the final weight 0.2, the coefficients are [0,−0.1,−0.1].
