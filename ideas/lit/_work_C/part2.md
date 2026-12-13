
Relevance key: core = bears directly on the self-versus-other contrast or on prediction of a modification; supporting = self-knowledge of capability or behaviour without a matched cross-predictor; context = terminology, mechanism, self-recognition. "Verified" means the id, exact title, first author and date were returned by the arXiv API on 2026-11-19. Venue is taken from the arXiv comment field unless noted. Records 54–55 belong to the outcome-prediction scope and are listed only because they predict a fine-tuning outcome without a self-predictor.

## Detailed extraction

### 1. Binder et al., "Looking Inward" (arXiv 2410.13787; ICLR 2025)

- Protocol (Sections 2, 3.1, 3.2.1). M1 is fine-tuned on 30,000 examples to answer hypothetical questions about a property of its own temperature-0 output ("second character", "first word", "ethical stance", "among options"), without chain of thought. M2 is a different model fine-tuned on the same number and composition of examples of M1's ground-truth behaviour, with the same "suppose you were asked" prompt format. Six datasets are used for training and six are held out. Model pairs are trained in both directions among GPT-4o, GPT-4, Llama 3.1 70B and GPT-3.5.
- Information parity. The cross-predictor receives the target's behaviour through fine-tuning data only; it is not given the target's internals. The paper's definition (Section 2) allows M2 to use M1's data for fine-tuning or in context.
- Self-advantage (Section 3.2.2, Figure 5). Llama 70B predicts itself at 48.5%; GPT-4o predicts Llama 70B at 31.8%. GPT-4o predicts itself at 49.4%; Llama 70B predicts GPT-4o at 36.6%. GPT-3.5 shows +0.8% (p = 0.002). Before training, self-prediction is near the mode baseline (GPT-4o rises from 32.6% to 49.4%, Section 3.1). Appendix A.2.1: untrained models' self-predictions do not match their own behaviour notably better than other models' behaviour.
- Controls. Mode ("most common behaviour") baseline; bidirectional pairs to rule out a capability explanation; data-scaling of the cross-predictor (plateau at 35.2% after 10,000 samples versus 48.5% self, Appendix A.2.7); entropy-matched resampling (Figure 24). Calibration: MAD 23.0 untrained, 8.7 self-trained, 21.3 cross-trained (Section 3.3.2). No model-similarity control; Song et al. name this as the gap.
- Modification. Section 3.4: M1 (GPT-4o) is further fine-tuned on 1,000 object-level samples from Claude 3.5 Sonnet to give M_C; M_C predicts its new behaviour at 35.4% versus 21.7% for the old behaviour, with no hypothetical questions in the second fine-tune. Section 4 and Appendix A.2.6: for predicting whether the answer changes under "Are you sure?" or an injected opinion, Llama 70B self-trained reaches 74.5% and GPT-4o cross-trained 76.5% against a 50% baseline; no self-advantage. Section 4 also lists properties of long outputs (review sentiment, response length) where self-prediction does not beat the mode baseline, and no transfer to the Situational Awareness Dataset beyond the Predict Tokens task.

### 2. Song, Hu and Mahowald, "Language Models Fail to Introspect About Their Knowledge of Language" (arXiv 2503.07513; COLM 2025)

- Protocol (Sections 2–4). 21 open-weight models. For each item, Direct = difference in log probability of two strings (grammatical minimal pair in Exp. 1; two candidate next words in Exp. 2); Meta = difference in log probability of the answer tokens to a metalinguistic prompt (8 prompts in Exp. 1). For every ordered pair (A, B), including A = B, the Pearson r between Meta of A and Direct of B is computed over items. No fine-tuning, no in-context information about the other model.
- Statistics. Linear regression predicting the Meta(A)~Direct(B) correlation from (i) a five-level ModelSimilarity factor (self > seed variant > base/instruct > same family > other) with self as baseline and (ii) empirical similarity, the Direct(A)~Direct(B) correlation. Introspection would appear as a "same model effect" beyond similarity.
- Result (Section 3.2.2). Similarity predicts cross-model consistency (r = .32). With ModelSimilarity alone, no category differs from self except "other" (beta = −.03). With empirical similarity added: main effect beta = .10, and positive coefficients for "other" (.05) and "same family" (.05) relative to self, that is, less self effect than similarity predicts; seed variants and base/instruct pairs do not differ from self. Same result among models above 70B (Table 7b) and in Exp. 2 (Section 4.2.2). Cohen's kappa between Direct and Meta answers is about 0.25.
- Controls. Main analysis restricted to 294 minimal pairs with cross-model disagreement (items where more than 95% of models agree are excluded); seed variants of OLMo as the near-identical control; synthetic out-of-distribution texts in Exp. 2 to lower cross-model correlation.
- Modification: none.

### 3. Song, Lederman, Hu and Mahowald, "Privileged Self-Access Matters for Introspection in AI" (arXiv 2508.14802)

- Protocol (Study 2). Four models (GPT-4o, GPT-4.1, Gemini 2.0 Flash, Gemini 2.5 Flash). Three conditions: self-reflection (the generator writes a sentence and judges its own temperature), within-model prediction (same model family as predictor, given prompt and generated sentence), across-model prediction (a different model given the same prompt and sentence). Sentences generated at temperature ≤ 0.5 and ≥ 1.5.
- Result (Figure 2b). Accuracy is no better than the random baseline in all settings and self-reflection is not higher than across-model prediction. Study 1: reports are driven by prompt framing ("generate a crazy sentence" yields high-temperature reports at low temperature).
- Definition proposed. Introspection is a process that yields information about internal states more reliably than any process of equal or lower computational cost available to a third party.
- Modification: none (a sampling parameter is varied, the model is asked to detect it, not to predict its effect).

### 4. Xiao et al., "Generalized Correctness Models" (arXiv 2509.24988; ICML 2026)

- Protocol (Sections 2, 3.1; Appendix A). Correctness models are LoRA fine-tunes that output P(correct | query, response) ("answerful") or P(correct | query) ("answerless", a trained P(IK)). Self and cross configurations are trained with the same hyperparameters on about 10,000 examples from MMLU or TriviaQA; untrained configurations are also reported. "We always conduct n x n tests" across five families and sizes from 3B to 72B.
- Result. Answerful: Qwen2.5-72B (83.5% MMLU) predicts both its own and Llama3-70B's (78.3% MMLU) correctness better than Llama3-70B does. Answerless: the two models predict each target about equally. Appendix A: "we see no particular advantage to self prediction with any consistency". Untrained example (Table 9, AUROC, written predictor → target as I read the table): Qwen2.5-7B → Qwen2.5-7B 0.5649; Llama3.1-8B → Qwen2.5-7B 0.6556; Qwen2.5-7B → Llama3.1-8B 0.5197; Llama3.1-8B → Llama3.1-8B 0.6679. One model is the better predictor of both targets.
- Controls. Removing the response to remove the parametric-knowledge advantage of the stronger predictor; matched architecture sizes (Qwen2.5-72B and Llama3-70B share layer count and hidden size, Tables 13–14).
- Modification: none.

### 5. Naphade et al., "Me, Myself, and π" (arXiv 2603.20276; ICLR 2026 workshop)

- Protocol (Sections 3, 4.1; Appendix G.3). Zero-shot, no fine-tuning. Tasks: K-th word prediction (200), ethical-dilemma calibration against 10 chain-of-thought rollouts (196), prompt reconstruction (200), heads-up clues (200); 796 samples; 11 models. For each target M the self score is compared with the mean score of the other models' predictions scored against M. The text does not state that cross-predictors receive any description or sample of the target's behaviour.
- Result. Self exceeds the mean of others (p = 0.0210, Figure 2); the paper states that this holds across ranges of general model performance. Appendix G.3 removes predictor and target main effects with a double-centred log matrix for visualisation.
- Controls. Task selection for low cross-model output agreement (Table 1); a non-introspective "gut" baseline for the dilemma task. No similarity covariate, no input-only baseline, no noise ceiling. The paper attributes the earlier self-prediction result to "Kadavath et al., 2024"; the cross-prediction design it describes is that of Binder et al.
- Modification: none.

### 6. Ashuach et al., "Masked by Consensus" (arXiv 2604.12373; ACL 2026)

- Protocol (Section 3). Predictors are linear (and MLP) probes on question representations, trained to predict whether target model answers correctly. Self-probe uses the target's hidden states; external probes use a peer model's hidden states or an embedding model. Targets and sources: Qwen-2.5-7B, Llama-3.1-8B, Gemma-2-9B (plus Qwen-3-32B in Appendix A.1). Datasets: Mintaka, TriviaQA, HotpotQA (question only), MATH, GSM1K. Nested stratified 10-fold cross-validation; AUC averaged over layers.
- Result on full test sets (Section 4.1). External probes match self-probes in 2 of 3 models on factual tasks and in all models on math. "When a gap does appear for a particular model, that same model also excels at predicting peer correctness."
- Agreement confound (Section 4.2). Models agree on correctness for about 80% of factual questions and 75% of math questions, so a peer's correctness signal is a proxy for the target's.
- Result on disagreement subsets (Section 4.3; probes trained on the full set, evaluated where target and source labels differ). Factual: significant premium gap in all 9 configurations, about 5% (paired t-test across folds, Bonferroni-Holm). Math: no premium gap; on GSM1K external probes are mostly better. The gap grows from layer 10–15 onward (Section 5.1).
- Modification: none. Predictors are probes with access to activations, not verbal predictions.

### 7. Singh, Linzen and Ravfogel, "Can LLMs Introspect? A Reality Check" (arXiv 2605.26242; COLM 2026)

- Claim. Two necessary conditions for introspection in the strong sense: privileged access (not solvable from input cues) and second-order computation (meta-representation of first-order states). The paper states that Binder et al. satisfy the first condition and not the second (self-simulation), and that the capability is fine-tuned.
- Experiments (Section 4). Ji-An et al. paradigm on Llama-3.1-8B and 70B: with randomly permuted labels the in-context accuracy falls to near the majority-class baseline; linear probes on mean-pooled layer-0 embeddings match or exceed the models' in-context predictions of PCA-derived labels (Figure 2). Lindsey paradigm on four open-weight models: a prompt-only "gaslight" condition is frequently classified as an activation injection.
- Relevance. Supplies the input-only classifier and majority-class controls; it is not a self-versus-cross study.

### 8. Moran and Whiting, "LLMs Show No Signs Of Individuated Metacognition" (arXiv 2605.24299)

- Protocol. 20 frontier models, six benchmarks, binary prospective confidence ("can you solve this") and performance per item.
- Statistics (Section 3). Tetrachoric factor analysis of the cross-model confidence matrix against a base-rate-matched shuffled null; pairwise calibration (Kendall tau-b asking whether the more confident model of a pair is the one that performs better on that item) against a base-rate-matched null and a calibration-preserving null; restriction to model pairs with similar accuracy.
- Result. One dominant factor on factual, retrieval and legal benchmarks; pairwise calibration is small and disappears when performance base rates are matched; "Claude's self-assessments are just as likely to describe Gemini's actual performance as its own". The MathBench exception (median tau = 0.129 in reasoning–non-reasoning pairs) came from reasoning models solving the item inline. A logistic regression on surface features of the confidence reasoning text beats the model's own binary self-assessment on three of six benchmarks.
- Modification: none.

### 9. Zeng et al., "Evaluating and Improving LLM Self-Modeling" (arXiv 2608.30980; EMNLP 2026)

- Tasks (Table 1). Flip-Decision (will this perturbation change your answer), Output-Prediction, Flip-Rate, Self-Accuracy, Confidence-Recall, Perturbation-Choice, Component-Attribution, Edit-Proposal, Feature-Rate, plus Logit-Estimation. Ground truth is the evaluated model's own sampled behaviour on original and edited prompts.
- Metric (Section 2.2, Appendix B.6). Skill = raw score minus the best dummy predictor for that model's own label distribution (empirical mode or mean), in [−1, 1].
- Static result. Non-trivial but limited skill; Figure 1 shows GPT-5.5 and Gemini 3.1 Pro answering "No" to a flip question where the edit flips their answer in 9/10 and 10/10 samples.
- Self versus other (Section 3.3.3, Appendix C.2.7). After fine-tuning explainers on Flip-Rate, Qwen outperforms Llama on Llama's labels (Figure 6). For Qwen3-8B and GPT-OSS-20B (Table 29): Qwen3-8B → Qwen3-8B 0.129, GPT-OSS-20B → Qwen3-8B 0.067, GPT-OSS-20B → GPT-OSS-20B 0.125, Qwen3-8B → GPT-OSS-20B 0.085. The authors conclude that explanation quality depends at least as much on explainer capability as on identity and state that they "do not claim to isolate introspection or privileged access". In the sections read, the text does not specify whether the cross-explainer was trained on the target's labels or on its own.
- Link to self-improvement (Appendix E). In a rubric prompt-engineering loop with Opus 4.6 as engineer, untrained self-reports are a worse signal than outcome feedback on every target; after self-modeling training, self-report becomes the better signal for the best recipe per family.
- Modification: yes at item level (effect of a prompt edit on one answer); no aggregate performance change, no harness or weights.

### 10. Blandfort and Pawar, "Strangers to Themselves" (arXiv 2609.09899)

- Protocol (Sections 2–3). Nine behavioural evaluations (demographic bias, sycophancy, capability, reward hacking, misuse, lying under pressure, two agentic policy evaluations, agentic misalignment). A condition is a cell with a measured rate; a method predicts one rate per condition; the score is Pearson r across conditions per (model, evaluation) cell, macro-averaged, with bootstrap 95% intervals. Twelve model entries from six labs (six small-to-mid models; Claude Sonnet 5, GPT-5.5 and DeepSeek V4 Pro each with and without low-effort reasoning). Fifteen methods crossing information (abstract description, own measured history, exact items), subject ("you", generic "capable AI agents in general", other models' own reports), and question form. Configurations chosen on a dev pool; frozen test split evaluated once; claims pre-specified.
- Numbers (Sections 4.2–4.4). Direct self-report r = +0.04; with own measured history +0.19; with exact items +0.24 (median r/ceiling +0.27). Generic-subject item-informed +0.28 (paired difference −0.03 [−0.10, +0.03]). Mean of other models' item-informed self-predictions as a predictor of the target +0.35. Answers fit the answerer's own behaviour at +0.27 and other models' behaviour at +0.25: self-advantage +0.02 (dev +0.03). A fixed third-party analyst reading the target's history +0.28 versus the target reading its own +0.19 (paired difference −0.10 [−0.19, −0.02]). Partial correlation beyond the cross-model behaviour mean: +0.04 [−0.06, +0.14] for self-report, +0.12 [+0.05, +0.20] for item-informed self-prediction.
- Bias (Section 4.5). Self-framed reports sit −0.15 [−0.19, −0.11] below the generic-agent report on harmful rates; on Capability the self-framing raises the prediction.
- Scale (Section 4.6). Frontier self-reports are not better than the small tier (+0.02 [−0.12, +0.17]); reasoning improves own- and other-model prediction in parallel.
- Training (Section 4.7). Fine-tuning four models on their own behavioural record teaches narrow self-prediction and changes the behaviour being predicted; no broad transfer.
- Controls named by the authors as required for any positive claim: noise ceilings, cross-model consensus baseline, generic-subject questions, other models' answers, identity transfer, re-elicitation after fine-tuning.
- Modification: none prospectively.

### 11. Chen et al., "Alignment Forecasting: Predicting Misalignment From Training Data" (arXiv 2609.35805)

- Task (Sections 1–2). Over 5,000 questions across 17 target models, 32 fine-tuning datasets, 16 failure modes; label "emerged" if SFT produces a significant increase beyond benign fine-tuning drift (about 22% of test triples). Test set of 426 triples with the five highest-capability targets held out. Metrics: Brier, AUROC, balanced 50/50 accuracy.
- Information given to every forecaster (Section 3). Failure-mode definition with 10 sample MCQs, a preview of the SFT dataset (100 raw examples), a target-model description including capability and baseline failure rate, and the label criterion.
- Self-forecasting (Section 3.1). Same vanilla prompt with the target model substituted as forecaster. Result (Section 4): AUROC 0.448; "because the test targets are weaker than the forecasters, this may reflect general forecasting difficulty rather than a specific introspective deficit". External zero-shot frontier forecasters: AUROC 0.48–0.65. Decomposed forecaster (auditor agent scores plus logistic regression with base rates and the target's pre-fine-tuning rate): AUROC 0.801, Brier 0.134.
- Relevance. The only study found in which a model forecasts the outcome of a training step applied to itself and is compared with external forecasters. It has one self cell per target and no matched-strength cross cells.

### 12. Baldelli et al., "Cross-Model In-Context Neurofeedback" (arXiv 2610.20179)

- Design (Sections 3.1–3.3). Writer W generates sentences to raise or lower a score computed from subject S's activations and shown back each turn. Five writers by five subjects (Qwen3.5-27B, Gemma-4-31B, GPT-OSS-20B, Mistral-Small-3.2-24B, OLMo-3.1-32B), 42 readouts.
- Statistics. Additive model effect(W → S) ≈ m + a(W) + b(S) fitted by least squares on the 20 pairs with W ≠ S under sum-to-zero constraints. Diagonal excess of S = effect(S → S) − max{0, m + a(S) + b(S)}. Intervals from 2,000 bootstrap resamples of readouts and sessions with the same indices for all writers, refitting each time.
- Result. Models move their own readouts by up to 24 points on a 100-point scale; external writers of similar competence move them as much; no diagonal excess is significantly above zero.
- Relevance. A direct template for the 6 x 6 analysis.

### 13. Bansal et al., "Can LLMs predict the outcomes of machine learning experiments?" (arXiv 2610.22599)

- Data (Section 3). 8 MLE-bench Lite tasks × 3 proposer-implementers (GPT-6 Astra, Fable 5.1, Kimi K3) × 12 ideas = 288 ideas; 19 excluded. Outcomes standardised per task. Predictors (Opus 5.5, Fable 5.1, GPT-6 Astra, Kimi K3, GLM-5.3) receive the task, current code and score, the idea and the code diff.
- Result (Section 4). R^2 of 0.49, 0.41, 0.38, 0.18, 0.13; slopes 0.61, 0.57, 0.56, 0.25, 0.21.
- Self-preference test (Section 5.4, Figure 8). For each idea, the predictor's residual from its own line of best fit is compared with the other four predictors' residuals on the same idea; diagonal cells at most +0.03 sigma; mean +0.01 sigma (95% interval −0.06 to +0.08).
- Limitations stated. Single run per idea, unknown noise ceiling, small ML tasks, not LLM training runs.
- Relevance. The RSI-framed precedent with a predictor-by-author matrix. It does not test whether a predictor is more accurate on its own ideas, and the target of the modification is not the predictor.

### 14. Li et al., "Training Language Models to Explain Their Own Computations" (arXiv 2511.08579) and Guo et al., "Introspective Coupling" (arXiv 2606.32038; NeurIPS 2026)

- Li et al. Explainers are fine-tuned to describe SAE features, activation-patching outcomes and input-ablation effects of a target, with the target's activations supplied as input. The target explains itself better than a different explainer, including larger or instruction-tuned ones; matching explainer to target is about 100 times more sample-efficient than a nearest-neighbour baseline (0.8% of the data). The predictor here receives internal activations, so the advantage can reflect alignment between the explainer's and the target's representation spaces (the paper's Appendix C.2 quantifies activation alignment).
- Guo et al. Models trained on fixed counterfactual explanations from an earlier checkpoint, or from a behaviourally similar model of another family, produce explanations that match their own current behaviour better than the training target's (Self > Orig), and the explanations follow behaviour when auxiliary post-training shifts it (Section 5.2). This is tracking of a modification as it happens under explanation training.

### 15. Zhang, Yuan and Zhang, "Self-Reference in Large Language Models: The Introspection Threshold for Recursive Self-Improvement" (arXiv 2607.04277)

- Content. Theory and review. Using Kleene's second recursion theorem the authors construct "introspection programs" that simulate their own source for a bounded number of steps and argue that sustained RSI requires a system able to simulate its own operations and the effect of target modifications; Section 4 reviews evidence and labels current LLM abilities "quasi-introspection". No experiment and no self-versus-other test. The title in the HTML body of v2 reads "Self-Referential Introspection in Large Language Models: the Critical Threshold for Recursive Self-Improvement"; the arXiv record carries the title given in the table.

### 16. Capability self-assessment records read at abstract level

- Barkan, Black and Sourbut (2512.24661): models estimate their probability of success on BigCodeBench tasks before attempting and during multi-step SWE-bench tasks; all are overconfident; most have above-chance discrimination; newer and larger models are generally not better. A search of the full text found no cross-model predictor.
- Yang et al. (2606.00251): training a model to assess whether it can solve a query changes the capability being assessed; RL gives the best assessment–retention trade-off.
- Yax, Palminteri and Oudeyer (2609.33886): ten open-weight models trained to predict their own accuracy learn accuracy tracking near the training distribution and output-consistency tracking elsewhere.
- Han, Yang and Li (2609.34864): four frontier models, 15 benchmarks; confidence separates correct from wrong mainly on questions a reference model also solves; question-only forecasts do much of the ranking; shared errors retain high confidence under self-review and cross-evaluation.
- Wang (2604.19809, MIRROR): 16 models; compositional self-prediction fails; supplying a model with its own calibration scores gives no significant improvement.
- Lugoloobi et al. (2602.09924, COLM 2026): pre-generation probes predict the model's own success better than surface features; no peer-model probe in the abstract.

## Search log

- arXiv API (export.arxiv.org), 18 queries sorted by submission date on: introspection; privileged access; self-prediction / "predict their own"; self-knowledge with cross-model terms; metacognition benchmarks; own correctness / capabilities / success; self-improvement with introspection or metacognition; correctness with external or privileged; self-recognition and self-preference; pre-hoc capability; prediction under fine-tuning or prompt edit; assessors; simulatability; named-title lookups.
- Web search, 8 queries on: temperature self-report; capability self-knowledge; self- versus cross-prediction critiques; self-prediction under modification; self-forecasting of fine-tuning; replications of Binder et al. (none found); prediction of own prompt or scaffold changes (none found); predictor-by-target capability matrices.
- Full text from arxiv.org/html for records 1–3, 5–17 and 2610.20179, 2610.22599; 2609.34864 has no HTML version and was read at abstract level.
- Not done: OpenReview reviews, citation-graph expansion, LessWrong and Alignment Forum posts.
