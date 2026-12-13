# BL-MAGRPO

## Published update

Section MAGRPO, Algorithm 1 and equations (1)–(2), give every agent the same joint advantage at a turn. For trajectory g at turn t, \(A_{g,t}=R_{g,t}-\operatorname{mean}_j R_{j,t}\), where \(R_{g,t}\) is the sum of joint rewards from t to termination. The objective averages \(A_{g,t}\log\pi(a_{i,g,t}\mid h_{i,g,t})\) across joint samples. Equation (2) uses no importance ratio, clip, or KL penalty. Appendix C gives learning rates of 5e-6 for writing and multi-turn coding and 1e-6 for single-turn coding, discount 1 for multi-turn coding, and a writing configuration with beta 0.02. [Paper](https://arxiv.org/html/2508.04652#S5)

CoMLRL defaults to four aligned generations and discount 1. Its `MAGRPOTrainer` supports the paper's mean-centered score, sums completion log-probabilities and averages over samples. Its generic configuration also enables optional standardization. The reproduction follows the explicit centering in equation (1), and the code's mean mode with the standardization flag disabled implements that choice. [Official code at 27f309e](https://github.com/OpenMLRL/CoMLRL/blob/27f309ede6857b453ba8d1c984d6ff42aa32c92a/comlrl/trainers/reinforce/magrpo.py#L1570)

## Stage D mapping

A reader slot or the answerer is an agent. A wave is a turn, and a reader output is its message. No agent removal is required. The only joint reward is exact match on the terminating answer, so reward-to-go is constant along each executed trajectory. All executed reader and answerer outputs in that trajectory receive its joint advantage. The four sampled trajectories are aligned by rollout index. The stage-D schedule replaces the fixed horizon and data-specific reward functions. It also supplies shared weights, optimizer, learning rate and the decoding settings. The code's recursive branching after every joint action is replaced by continuing each of the four trajectories under the shared rollout budget.

For each four-update block, F uses the same ordered 64 tasks at every update. To fit four samples per task into the 64-rollout budget, use the next 16 tasks at each update and run four trajectories per task. This gives the same ordered set of unique tasks across the block. Retain an F injection only when it is scheduled for that selected task at that update. Rollout ordinal 0 uses F's factual seed and ordinals 1–3 have distinct seeds. Use one on-policy AdamW step per collected batch with the joint sequence log-probabilities from equation (2).

## CPU toy batch

With joint returns \([1,0,1,0]\), the baseline is 0.5. Every output in trajectories 1 and 3 gets +0.5, every output in 2 and 4 gets −0.5. A group of four correct answers gives zero throughout.
