# BIB_LEDGER: references.bib for the swarm RL + rubric paper

Built 2026-11-26 by `lit/_work_K/build_bib.py`. 68 entries, all checked against a primary record fetched on that date: 60 chosen for related work and the experimental setup, plus 8 added because `sections/related.tex` already cites them (marked in the Used-for column). Raw records are kept in `lit/_work_K/` (`*.jsonl` from the arXiv API, `venue1.jsonl` to `venue4.jsonl` from the OpenReview API and Crossref, `usenix_*.html`, `neurips_db2021.html`, `crossref_manual.jsonl`).

Rules applied:

- Title, authors and year are copied by script from the fetched record. Where a venue record exists (Crossref DOI, OpenReview acceptance record, USENIX page, NeurIPS proceedings page) the entry follows that record and keeps the arXiv id in `eprint` and `note`; otherwise the entry is an arXiv preprint with the v1 year.
- If the OpenReview author list names the same people as the arXiv record, the arXiv spelling is used (OpenReview profiles sometimes store names in lower case). Any other difference between the venue record and the arXiv record is listed in the Notes column.
- Venue names for OpenReview-verified entries are written without ordinal numbers or page ranges, because the OpenReview record gives only the venue label.
- DBLP was not queried. Requests carried a generic User-Agent and no personal or project information.
- Key: `arx` + arXiv id without the dot; `firstauthorYEARword` for the one entry with no arXiv id.

## Verified entries

| Key | Id / DOI | Source checked | Date | Used for | Notes |
|---|---|---|---|---|---|
| `arx230514325` | arXiv:2305.14325 | OpenReview API record 'ICML 2024 Poster' (forum zj7YuTE4t8); arXiv API | 2026-11-26 | multi-agent debate (structure I2) | ICML 2024 Poster record. |
| `arx230808155` | arXiv:2308.08155 | OpenReview API record 'COLM' (forum BAakY1hNKS); arXiv API | 2026-11-26 | multi-agent conversation framework | COLM 2024 title ends in "Conversations"; the arXiv title ends in "Conversation". |
| `arx220311171` | arXiv:2203.11171 | OpenReview API record 'ICLR 2023 poster' (forum 1PL1NIMMrw); arXiv API | 2026-11-26 | sampling plus voting baseline (I1) | Names as in the ICLR record (Quoc V Le, Ed H. Chi); arXiv lists Quoc Le, Ed Chi. |
| `arx250817536` | doi:10.52202/085713-3405; arXiv:2508.17536 | Crossref DOI record; arXiv API | 2026-11-26 | debate vs voting, theory and evidence | Proceedings list the second author as Jerry Zhu; arXiv lists Xiaojin Zhu. |
| `arx260935875` | arXiv:2609.35875 | arXiv API id_list (v1 2026-09-26) | 2026-11-26 | budget-matched debate vs voting on small models |  |
| `arx250701701` | arXiv:2507.01701 | arXiv API id_list (v1 2025-07-02) | 2026-11-26 | blackboard-style LLM multi-agent system |  |
| `arx261016120` | arXiv:2610.16120 | arXiv API id_list (v1 2026-10-12) | 2026-11-26 | shared-datastore coordination at scale |  |
| `arx260402460` | arXiv:2604.02460 | arXiv API id_list (v1 2026-04-02) | 2026-11-26 | single agent vs multi-agent at equal thinking-token budget (cited in related.tex) |  |
| `arx260501566` | doi:10.18653/v1/2026.acl-srw.1; arXiv:2605.01566 | Crossref DOI record; arXiv API | 2026-11-26 | debate vs self-consistency at equal compute (cited in related.tex) | ACL 2026 Student Research Workshop volume. |
| `arx261004686` | arXiv:2610.04686 | OpenReview API record 'NeurIPS 2026 poster' (forum B2PDGRTWWu); arXiv API | 2026-11-26 | conditions under which debate helps (cited in related.tex) | Acceptance record; proceedings volume and pages not yet published. |
| `arx260202276` | arXiv:2602.02276 | arXiv API id_list (v1 2026-02-02) | 2026-11-26 | Agent Swarm / PARL, orchestrator-only RL (R3) | arXiv record lists "Kimi Team" first, followed by 336 individual names; the corporate author is used. |
| `arx260123228` | arXiv:2601.23228 | arXiv API id_list (v1 2026-01-30) | 2026-11-26 | per-action judge reward for all agents (R4) |  |
| `arx260208335` | arXiv:2602.08335 | arXiv API id_list (v1 2026-02-09) | 2026-11-26 | leave-one-out Shapley credit (R5) |  |
| `arx250218439` | doi:10.18653/v1/2025.acl-long.1459; arXiv:2502.18439 | Crossref DOI record; arXiv API | 2026-11-26 | verifier score plus influence reward (R6) | ACL record: Asuman E. Ozdaglar (arXiv: Asuman Ozdaglar). |
| `arx251004678` | arXiv:2510.04678 | arXiv API id_list (v1 2025-10-06) | 2026-11-26 | planner and worker trained in one model |  |
| `arx250416129` | arXiv:2504.16129 | OpenReview API record 'DAI 2026 Oral' (forum BZEinPEht5); arXiv API | 2026-11-26 | multi-agent reinforcement fine-tuning framework | OpenReview record "DAI 2026 Oral"; the arXiv version is the extended version of that paper (arXiv comment). |
| `arx261132539` | arXiv:2611.32539 | arXiv API id_list (v1 2026-11-24) | 2026-11-26 | shared-policy organization trained from one collective advantage (R2) |  |
| `arx260306859` | arXiv:2603.06859 | arXiv API id_list (v1 2026-03-06) | 2026-11-26 | counterfactual continuation credit from the shared prefix |  |
| `arx260417693` | arXiv:2604.17693 | OpenReview API record 'NeurIPS 2026 poster' (forum gs2iunr5fs); arXiv API | 2026-11-26 | critic-free counterfactual credit for sequential teams | Acceptance record; proceedings volume and pages not yet published. |
| `arx260321563` | arXiv:2603.21563 | arXiv API id_list (v1 2026-03-23) | 2026-11-26 | agent-removal counterfactual credit |  |
| `arx251011062` | arXiv:2510.11062 | OpenReview API record 'ICLR 2026 Poster' (forum IdF6JqXWzx); arXiv API | 2026-11-26 | agent- and turn-wise GRPO groups |  |
| `arx260208847` | arXiv:2602.08847 | OpenReview API record 'NeurIPS 2026 poster' (forum bLgNMclTCO); arXiv API | 2026-11-26 | per-agent advantage normalization | Acceptance record; proceedings volume and pages not yet published. |
| `arx250804652` | arXiv:2508.04652 | arXiv API id_list (v1 2025-08-06) | 2026-11-26 | trajectory-level multi-agent GRPO | An OpenReview Archive record (self-uploaded) lists AAAI 2026 with four authors; no Crossref record found, so the entry stays a preprint with the five arXiv authors. |
| `arx260524202` | arXiv:2605.24202 | arXiv API id_list (v1 2026-05-22) | 2026-11-26 | single-agent RL vs multi-agent RL workflows |  |
| `arx261117041` | arXiv:2611.17041 | arXiv API id_list (v1 2026-11-12) | 2026-11-26 | rubric-gated credit in shared-policy swarm RL |  |
| `arx261106956` | arXiv:2611.06956 | arXiv API id_list (v1 2026-11-03) | 2026-11-26 | serving and RL co-designed around shared KV prefixes |  |
| `arx241008146` | arXiv:2410.08146 | OpenReview API record 'ICLR 2025 Spotlight' (forum A6Y7AqlzLW); arXiv API | 2026-11-26 | process reward fitted to rollout-measured step advantage | ICLR 2025 Spotlight record. |
| `arx170508926` | doi:10.1609/aaai.v32i1.11794; arXiv:1705.08926 | Crossref DOI record; arXiv API | 2026-11-26 | counterfactual baseline in multi-agent policy gradients |  |
| `wolpert2001optimal` | doi:10.1142/s0219525901000188 | Crossref title query (record is upper-case; case normalized, issue '02n03' written as 2--3) | 2026-11-26 | difference rewards | No arXiv id. |
| `arx250921240` | arXiv:2509.21240 | OpenReview API record 'ICLR 2026 Poster' (forum ZpQwAFhU13); arXiv API | 2026-11-26 | prefix-sharing tree rollouts, intra-tree groups |  |
| `arx260527621` | arXiv:2605.27621 | arXiv API id_list (v1 2026-05-26) | 2026-11-26 | judge attribution vs agent ablation |  |
| `arx260718255` | arXiv:2607.18255 | arXiv API id_list (v1 2026-05-14) | 2026-11-26 | single-trajectory semantic Shapley attribution |  |
| `arx260814375` | arXiv:2608.14375 | arXiv API id_list (v1 2026-08-14) | 2026-11-26 | value of a message measured by removal and replay |  |
| `arx260605263` | arXiv:2606.05263 | arXiv API id_list (v1 2026-06-03) | 2026-11-26 | predicted credit corrected by a replayed random subset | arXiv comment says accepted at ACML 2026; no venue record found on OpenReview or Crossref, so the entry stays a preprint. |
| `arx261017893` | arXiv:2610.17893 | arXiv API id_list (v1 2026-10-13) | 2026-11-26 | information-based per-message reward |  |
| `arx250717746` | arXiv:2507.17746 | OpenReview API record 'ICLR 2026 Poster' (forum c1bTcrDmt4); arXiv API | 2026-11-26 | rubric scores as RL reward | ICLR record: Sean M. Hendryx (arXiv: Sean Hendryx). |
| `arx261026932` | arXiv:2610.26932 | arXiv API id_list (v1 2026-10-17) | 2026-11-26 | expert rubrics as dense reward |  |
| `arx260604923` | arXiv:2606.04923 | arXiv API id_list (v1 2026-06-03) | 2026-11-26 | reward hacking in rubric RL, controlled testbed |  |
| `arx260811669` | arXiv:2608.11669 | arXiv API id_list (v1 2026-08-12) | 2026-11-26 | rubric dropout against reward hacking |  |
| `arx260621262` | arXiv:2606.21262 | arXiv API id_list (v1 2026-06-19) | 2026-11-26 | per-step rubric rewards co-evolving with the agent |  |
| `arx260701830` | arXiv:2607.01830 | arXiv API id_list (v1 2026-07-02) | 2026-11-26 | multi-role rubric generation for judging and reward |  |
| `arx260512474` | arXiv:2605.12474 | OpenReview API record 'NeurIPS 2026 poster' (forum Gor618iz3H); arXiv API | 2026-11-26 | reward hacking in rubric RL, verifier failure vs rubric design | Acceptance record; proceedings volume and pages not yet published. |
| `arx230605685` | doi:10.52202/075280-2020; arXiv:2306.05685 | Crossref DOI record; arXiv API | 2026-11-26 | LLM-as-a-judge | Proceedings record omits two middle initials that the arXiv record has (Eric P. Xing, Joseph E. Gonzalez). |
| `arx230906180` | doi:10.1145/3600006.3613165; arXiv:2309.06180 | Crossref DOI record; arXiv API | 2026-11-26 | vLLM serving engine | Also an OpenReview record "SOSP 2023". Proceedings list Joseph Gonzalez without the middle initial. |
| `arx231207104` | doi:10.52202/079017-2000; arXiv:2312.07104 | Crossref DOI record; arXiv API | 2026-11-26 | SGLang, radix-tree prefix cache | Proceedings list Cody Yu and Joseph Gonzalez (arXiv: Cody Hao Yu, Joseph E. Gonzalez). |
| `arx240205099` | arXiv:2402.05099 | arXiv API id_list (v1 2024-02-07) | 2026-11-26 | batched attention over a shared prefix (E5) |  |
| `arx240519888` | arXiv:2405.19888 | USENIX presentation page (citation meta tags); arXiv API | 2026-11-26 | application-level serving of LLM programs | Also an OpenReview record "OSDI 2024". |
| `arx250213965` | arXiv:2502.13965 | USENIX presentation page (citation meta tags); arXiv API | 2026-11-26 | program-level scheduling for agents | Published title is "Agentix: ..."; the arXiv title "Autellix: ..." is kept in the note field. Also an OpenReview record "NSDI 2026". |
| `arx251012872` | doi:10.52202/085713-0605; arXiv:2510.12872 | Crossref DOI record; arXiv API | 2026-11-26 | KV reuse across agent contexts |  |
| `arx241102820` | arXiv:2411.02820 | USENIX presentation page (citation meta tags); arXiv API | 2026-11-26 | KV sharing across fine-tuned models | Published title differs from the arXiv title, which is kept in the note field. |
| `arx260403143` | arXiv:2604.03143 | arXiv API id_list (v1 2026-04-03) | 2026-11-26 | round-level KV sharing for synchronized agents |  |
| `arx261108638` | arXiv:2611.08638 | arXiv API id_list (v1 2026-11-05) | 2026-11-26 | prompt reordering for prefix reuse |  |
| `arx260406370` | arXiv:2604.06370 | arXiv API id_list (v1 2026-04-07) | 2026-11-26 | copy-on-write KV cache for multi-LoRA agents (cited in related.tex) |  |
| `arx251003215` | arXiv:2510.03215 | OpenReview API record 'ICLR 2026 Poster' (forum LeatkxrBCi); arXiv API | 2026-11-26 | KV-cache messages between models (cited in related.tex) |  |
| `arx251120639` | arXiv:2511.20639 | OpenReview API record 'ICML 2026 spotlight' (forum syG9I9ofd8); arXiv API | 2026-11-26 | latent collaboration between agents (cited in related.tex) |  |
| `arx261023056` | arXiv:2610.23056 | arXiv API id_list (v1 2026-10-16) | 2026-11-26 | one-shot latent messages (cited in related.tex) |  |
| `arx261127119` | arXiv:2611.27119 | arXiv API id_list (v1 2026-11-20) | 2026-11-26 | training and rollout co-resident on one GPU (cited in related.tex) |  |
| `arx250308311` | doi:10.1109/cloud67622.2025.00036; arXiv:2503.08311 | Crossref DOI record; arXiv API | 2026-11-26 | memory-bound batched decoding (throughput bound) |  |
| `arx240203300` | arXiv:2402.03300 | arXiv API id_list (v1 2024-02-05) | 2026-11-26 | GRPO |  |
| `arx170706347` | arXiv:1707.06347 | arXiv API id_list (v1 2017-07-20) | 2026-11-26 | PPO |  |
| `arx210609685` | arXiv:2106.09685 | OpenReview API record 'ICLR 2022 Poster' (forum nZeVKeeFYf9); arXiv API | 2026-11-26 | LoRA |  |
| `arx210800573` | doi:10.1162/tacl_a_00475; arXiv:2108.00573 | Crossref DOI record; arXiv API | 2026-11-26 | MuSiQue (task T1) | The TACL record title starts with a musical-note glyph, dropped here. |
| `arx180909600` | doi:10.18653/v1/d18-1259; arXiv:1809.09600 | Crossref DOI record; arXiv API | 2026-11-26 | HotpotQA (task T1) | ACL Anthology DOI record lists William Cohen (arXiv: William W. Cohen). |
| `arx210303874` | arXiv:2103.03874 | NeurIPS Datasets and Benchmarks 2021 proceedings index page; arXiv API | 2026-11-26 | MATH (task T2) | Also an OpenReview record "NeurIPS 2021 Datasets and Benchmarks Track (Round 2)". |
| `arx250511556` | arXiv:2505.11556 | OpenReview API record 'ICML 2026 regular' (forum igHBKQaLLP); arXiv API | 2026-11-26 | HiddenBench (task T3) |  |
| `arx250708616` | arXiv:2507.08616 | arXiv API id_list (v1 2025-07-11) | 2026-11-26 | AgentsNet coordination benchmark |  |
| `arx250509388` | arXiv:2505.09388 | arXiv API id_list (v1 2025-05-14) | 2026-11-26 | Qwen3 family report (nearest citable report for Qwen3.5 / Qwen3.8) | All 60 authors of the arXiv record are listed. |
| `arx260702770` | arXiv:2607.02770 | arXiv API id_list (v1 2026-07-02) | 2026-11-26 | Gemma 4 base models | arXiv record lists "Gemma Team" first, followed by 322 individual names; the corporate author is used. One report covers the whole suite, 2.3B to 31B, dense and MoE (abstract). |

## UNVERIFIED (kept out of references.bib)

| Item | What was tried | Status |
|---|---|---|
| Technical report for the Qwen3.5 text models (Qwen3.5-9B) | arXiv title search for Qwen3.5 / Qwen 3.5 (11 hits) and an abstract search for Qwen3.5 with "technical report" | Not found. The only team report with that name is "Qwen3.5-Omni Technical Report" (arXiv:2604.15804), which describes the omni model. Cite the Qwen3 report (`arx250509388`) for the family and the model card for the checkpoint. |
| Technical report for Qwen3.8-27B | Same searches with Qwen3.8 / Qwen 3.8 | Not found. arXiv:2608.30320 describes the architecture of Qwen3.8-Flash-Next (125B sparse MoE) and arXiv:2609.25611 describes Qwen3.8-Omni; neither is a report for the 27B model. |
| Holm (1979), the Holm correction (the placeholder needcite{Holm} in sections/setup.tex) | Two Crossref bibliographic queries for the title, with and without a 1980 date cap | Not found in Crossref; the journal issue appears to have no DOI. From memory and unchecked: S. Holm, "A simple sequentially rejective multiple test procedure", Scandinavian Journal of Statistics 6(2), 65-70, 1979. Needs a manual check on the journal's JSTOR page before it enters the bib. |

## Venue claims that were not confirmed on a venue record

- `arx260605263` (PCCC-RL): ACML 2026 is stated only in the arXiv comment.
- `arx250804652` (MAGRPO): AAAI 2026 is stated only in a self-uploaded OpenReview Archive record whose author list has four names where arXiv has five.
- Entries verified only through the arXiv API were also searched on OpenReview and Crossref by title; where the table says nothing, no accepted-venue record was found on 2026-11-26. OpenReview returned HTTP 429 on some second-endpoint calls, so a missing venue record is weak evidence.

## Verified through the arXiv API in this session but not placed in the bib

These were fetched and matched in this session and can be added with the same script: 2604.22785 (Ben-Gal and Tong), 2402.05120 (More Agents Is All You Need, TMLR 2024), 2311.17371 (Should we be going MAD?, ICML 2024), 2406.04692 (Mixture-of-Agents, ICLR 2025), 2308.00352 (MetaGPT, ICLR 2024), 2303.17760 (CAMEL, NeurIPS 2023), 2512.08296, 2510.01285, 2503.13657, 2103.01955 (MAPPO, NeurIPS 2022), 2505.00212 (Who and When, ICML 2025), 2410.01679 (VinePPO, ICML 2025), 2412.01928 (MALT, COLM 2025), 2311.04934 (Prompt Cache, MLSys 2024), 2507.07400 (KVFlow), 2602.01053 (LRAgent, ICML 2026), 2601.21473 (ScaleSim, ICML 2026), 2603.13281 (ICaRus, ICLR 2026), 2504.06261 (Hogwild! Inference, NeurIPS 2025), 2611.03899 (EpiLoRA), 2608.15241 (LOCAL), 2607.14171 (BPO), 2511.13288 (M-GRPO), 2506.02718 (MHGPO, ACL 2026), 2604.10660 (CPMI, ACL 2026), 2512.23049 (Prompt Choreography, TACL 2026), 2610.37571 (TeamGym), 2611.16206 (OPSD4MAS), 2610.23234 (MultiAgent-OPD), 2610.23246, 2607.29575 (SLIM), 2605.06046 (Feather), 2312.08935 (Math-Shepherd), 2609.38847, 2610.21179, 2611.06543 (ORSD), 2610.38220 (Rubricon), 2603.13289 (RelayCaching), 2609.34060 (KVCMAS), 2501.12948 (DeepSeek-R1; arXiv journal_ref gives Nature 645, 633-638, 2025), 2503.19786 (Gemma 3 Technical Report). Venue labels in parentheses come from OpenReview or Crossref records fetched in this session.

## Added by the main line, 2026-11-26

| Key | Id | Source checked | Date | Used for | Notes |
|---|---|---|---|---|---|
| arx260615621 | arXiv 2606.15621 | arXiv API | 2026-11-26 | noise floor of the fork path | single author |
| arx210509938 | arXiv 2105.09938 | arXiv API | 2026-11-26 | coding task, training pool | arXiv comment says NeurIPS 2021; venue record not fetched, kept as preprint |
| arx240307974 | arXiv 2403.07974 | arXiv API | 2026-11-26 | coding task, test set | venue record not fetched, kept as preprint |
| arx250523281 | arXiv 2505.23281 | arXiv API | 2026-11-26 | AIME26 and HMMT26 source | venue record not fetched, kept as preprint |
| holm1979simple | JSTOR 4615733 | OpenAlex (checked for the SD4 papers) | 2026-11-17 | Holm correction | check the JSTOR page in a browser before submission |

2026-12-02 venue recheck (arXiv abs comments in the built-in browser; web search for AAAI):
- `arx260202710` (MaxRL): arXiv comment "ICML 2026" → @inproceedings ICML 2026.
- `arx250804652` (MAGRPO): AAAI-26 proceedings listing ojs.aaai.org/index.php/AAAI/article/view/40487 (vol. 40, no. 38, pp. 32150–32158; four authors, matching the OpenReview Archive record). The OJS page itself sits behind a bot check that was not bypassed; the listing was read from the search index → @inproceedings AAAI 2026 with four authors.
- No venue on arXiv for CCPO 2603.21563, SHARP 2602.08335, C3 2603.06859 (v3 retitled, title already current), LEAD 2611.17041.
