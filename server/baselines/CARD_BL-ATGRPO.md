# BL-ATGRPO

## Published update

Section 4.1, equations (1)–(3) and Algorithm 1 sample four alternatives at every actor's turn from its exact prompt. Group by environment, agent and turn. Standardize the sum of global and local reward within the group and advance from its highest-reward alternative. Appendix B.1 gives a binary terminal team score and a verifiability-masked local score, using weights 0.20 for format, 0 for tool use and 0.80 for locally verified correctness. Appendix C uses four samples per prompt, gamma and lambda of 1, and entropy regularization off. [Paper](https://arxiv.org/html/2510.11062#S4.SS1)

The public PettingLLMs math reasoner folds team and local correctness into two copies of the same binary correctness in its current environment. Follow the paper's explicit split, including its local mask. Use alpha=1 for the explicit sum where the paper and current math reward function provide no other coefficient. [Official math reward at a054fb1](https://github.com/pettingllms-ai/PettingLLMs/blob/a054fb18b83f4dc7c1d49aba3b71669d1f93ca71/pettingllms/multi_agent_env/math/agents/reasoning_agent.py#L129)

## Stage D mapping

A reader slot or the answerer is an agent. A wave is a turn. Reader alternatives have the same pre-wave board and evidence, and a selected alternative goes through the standard card validator. Reader candidates are grouped by one exact prompt for one actor in one trajectory and wave. The answerer uses its own group. No agent removal is needed. Text EM replaces numerical equivalence. Under A58, readers receive 0.20 for a correctly formatted VALUE or NONE. Their intermediate correctness term is masked because there are no verifiable intermediate targets. Answerer alternatives receive 0.20 for a valid ANSWER or a legal MORE, plus 0.80 for correct ANSWER. The highest local reward advances, with sample index breaking ties. The terminal EM is added to each chosen action along the tree. Other alternatives keep their local rewards. The rollout budget is 64 selected trajectories on F's tasks with four alternatives per decision. Evaluation uses the common ungated runtime. The trainer applies one clipped step without an explicit KL term, as in equations (2)–(3).

## CPU toy batch

For four alternatives with team reward zero, the local checks are (format and correct, format only, unchecked target, neither). Their mixed rewards are [1,0.2,0,0]. The group mean is 0.3 and SD is √17/10, giving advantages [7,−1,−3,−3]/√17 before epsilon. The first alternative advances.

If a reader's four outputs are malformed, `VALUE: Unknown`, `NONE`, and `NONE`, their format rewards are [0,0.2,0.2,0.2]. Sample 1 advances even if Unknown is absent from the evidence. With a successful selected path, the final rewards are [0,1.2,0.2,0.2], yielding advantages [−4,8,−2,−2]/√22 before epsilon.
