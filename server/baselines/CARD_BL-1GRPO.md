# BL-1GRPO

## Published update

Sections 4.1.1–4.1.2, equation (3), use group-relative outcome advantages, (r−mean(r))/std(r), broadcast to every completion token. The objective averages clipped token-level importance-ratio terms within each completion and adds the k3 reference KL estimator. Section 4.2 uses G=64, KL coefficient 0.04, LR 1e-6, and one update per exploration stage. [Paper](https://arxiv.org/html/2402.03300#S4.SS1)

The official repository supplies inference and evaluation code and links to the released RL model. It does not supply the original GRPO trainer. The reproduction uses the published objective, population SD and an epsilon of 1e-6 for constant groups. [Official repository at b8b0f8c](https://github.com/deepseek-ai/DeepSeek-Math/tree/b8b0f8ce093d80bf8e9a641e44142f06d092c305)

## Stage D mapping

The one-agent readout is the only actor. It sees the full evidence and produces one completion. There are no reader slots or agent removals. Use the frozen stage-D one-agent no-thinking request, common exact match, group size four and common LoRA, optimizer and learning rate. This is the one-agent control specified in Amendment 19, with a different runtime from I8⁗.

## CPU toy batch

For returns [1,0,1,0], mean and population standard deviation are both 0.5. Advantages are [+1,−1,+1,−1], to rounding from epsilon. Every token in an answer inherits its advantage and a constant group yields zero.
