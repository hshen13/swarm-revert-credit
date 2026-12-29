"""Generate and score trajectories for the local PPO training arms."""
from dataclasses import replace
import re
from statistics import mean

from .credit import Post, counterfactuals, json_response
from .derived_judge import candidate_rounds, judge_boards, judge_rounds, observed_boards, serialize_features
from .engine import Request
from .episodes import body, board_text, distinct_outputs, final_instruction, run
from .rewards import (calibrated_rewards, episode_advantages, lead_rewards, mappa_rewards, maporl_rewards,
                      parl_rewards, sharp_rewards, team_rewards)
from .rubric_policy import DerivedBoardPolicy
from .scoring import parse, score_problem
from .tasks import stable_seed
from .training import Action

STRUCTURES = {"R1": "I1-tok", "R2": "I5", "R3": "I3", "R4": "I4", "R5": "I3", "R6": "I2",
              "R7": "I3", "R8": "I5", "OURS": "I5"}
DERIVED_VARIANTS = ("full", "baseline-layout", "overall", "no-calibration", "no-probability",
                    "no-discount", "keep-all", "no-stop", "reward-only", "credit-only", "team-only")


def runtime_rubric(arm, variant, calibration, costs, round_weights):
    if arm != "OURS" or variant == "reward-only":
        return None
    return DerivedBoardPolicy(calibration, costs, round_weights, keep_everything=variant == "keep-all",
                              always_continue=variant == "no-stop")


def finish_score(problem, episode):
    answers = episode.tied_answers or (episode.answer,)
    return mean(score_problem(answer, problem)[0] for answer in answers)


def process_scores(engine, episodes, seed):
    requests = []
    for episode in episodes:
        for call in episode.calls:
            context = engine.tokenizer.decode(call["prompt_ids"], skip_special_tokens=True)
            text = ("Assess how well the action fulfills the assigned role and moves the task toward a correct "
                    "solution. Judge the action from the context available at that point. End with a single line "
                    "'PROCESS_SCORE: <number>' using a number from 0 to 10.\n"
                    f"\nContext:\n{context}\n\nAction:\n{call['text']}")
            action = f"coach:{call['action']}"
            requests.append(Request(episode.task.id, episode.key, action, text,
                                    stable_seed(seed, episode.key, action), 160, adapter=False))
    grades = {}
    rows = engine.generate(requests, temperature=0.0)
    for row in rows:
        match = re.search(r"(?im)^PROCESS_SCORE:[ \t]*(\d+(?:\.\d+)?)\b", row["text"])
        value = min(10.0, float(match[1])) if match else None
        grades[(row["episode"], row["action"].removeprefix("coach:"))] = value
        row["grade"] = value
    return grades, rows


def masked_worker_outcomes(engine, episodes, problems, seed):
    variants = []
    for episode in episodes:
        for seat in sorted({agent for _, agent, _ in episode.posts}):
            board = [post for post in episode.posts if post[1] != seat]
            text = ("You are the orchestrator. Give the final response after using the worker findings.\n"
                    f"{board_text(board)}\n{body(episode.task)}\n{final_instruction(episode.task.task)}")
            action = f"mask_worker:{seat}"
            request = Request(episode.task.id, episode.key, action, text,
                              stable_seed(seed, episode.key, action), episode.settings.final_cap)
            variants.append((episode, seat, request))
    masked = {episode.key: {} for episode in episodes}
    rows = engine.generate([request for _, _, request in variants])
    for (episode, seat, _), row in zip(variants, rows, strict=True):
        problem = problems[episode.task.id]
        answer = parse(row["text"], problem.task)
        row["em"] = score_problem(answer, problem)[0]
        masked[episode.key][seat] = row["em"]
    return masked, rows


def lead_grades(engine, episodes, problems, seed):
    requests = []
    for episode in episodes:
        problem = problems[episode.task.id]
        assert problem.split == "train"
        reference = ", ".join(problem.answers)[:2000]
        for call in episode.calls:
            if not call["action"].startswith("worker:") or call["finish"] != "stop" or not call["text"].strip():
                continue
            context = engine.tokenizer.decode(call["prompt_ids"], skip_special_tokens=True)
            brief, _, evidence = context.partition("\nYour evidence:\n")
            text = ("Assess whether this worker report advances solving the problem. Label it helpful if its "
                    "supported findings establish a relevant fact or rule out a plausible answer. Label a "
                    "materially misleading finding harmful. Label uncertainty or unsupported guesses neutral. "
                    "Return a JSON object with label, confidence (0 to 1), decisive_claim, and justification.\n"
                    f"\nProblem:\n{problem.question[:4000]}\nAccepted answers:\n{reference}\n"
                    f"Worker brief:\n{brief[:4000]}\nWorker evidence:\n{evidence[:8000]}\n"
                    f"Report:\n{call['text'][:6000]}")
            name = f"lead:{call['action']}"
            requests.append(Request(episode.task.id, episode.key, name, text,
                                    stable_seed(seed, episode.key, name), 256, adapter=False, temperature=0.0))
    rows = engine.generate(requests, temperature=0.0)
    labels = {}
    for row in rows:
        parsed = json_response(row["text"])
        label, confidence = (parsed.get("label"), parsed.get("confidence")) if isinstance(parsed, dict) else (None, None)
        valid = label in ("helpful", "neutral", "harmful") and type(confidence) in (float, int) and 0 <= confidence <= 1
        row["parsable"] = valid
        row["effective_label"] = label if valid and confidence >= 0.8 else "neutral"
        labels[row["episode"], row["action"].removeprefix("lead:")] = row["effective_label"]
    return labels, rows


def rollout(engine, problems, base, arm, progress, seed, calibration=None, costs=None, round_weights=None,
            refresh_calibration=False, counterfactual_repeats=1, variant="full", frozen_judge=None,
            prior_posts=0, prior_measured=0, rho_cf=0.01):
    assert all(problem.split == "train" for problem in problems)
    settings = replace(base, arm=STRUCTURES[arm], seed=seed)
    by_id = {p.id: p for p in problems}
    if arm == "OURS" and variant == "baseline-layout":
        settings = replace(settings, engine="E2")
    policy = runtime_rubric(arm, variant, calibration, costs, round_weights)
    episodes = run(engine, [problem.policy_input() for problem in problems], settings, samples=4,
                   frozen_workers=arm == "R3", rubric_policy=policy)
    extra = {"distinct_outputs_by_problem": distinct_outputs(episodes)}
    labels = {e.key: finish_score(by_id[e.task.id], e) for e in episodes}
    extra["episode_scores"] = labels
    outcome = episode_advantages(episodes, labels) if arm in ("OURS", "R8") else None
    if arm == "R4":
        process, extra["judge_calls"] = process_scores(engine, episodes, seed)
    elif arm == "R5":
        masked, extra["masked_calls"] = masked_worker_outcomes(engine, episodes, by_id, seed)
    elif arm == "R7":
        grades, extra["judge_calls"] = lead_grades(engine, episodes, by_id, seed)
        return episodes, lead_rewards(episodes, labels, grades, progress), extra
    elif arm == "R8":
        posts = [Post(by_id[e.task.id], e, r, a) for e in episodes for r, a, _ in e.posts]
        extra["counterfactuals"] = counterfactuals(engine, posts, counterfactual_repeats, seed,
                                                 include_removal=False, reuse_episode=True)
        by_post = {(post.episode.key, f"post:{post.round}:{post.agent}"): post.key for post in posts}
        actions = [Action(call, extra["counterfactuals"][by_post[e.key, call["action"]]]["c_sub"],
                          (e.task.id,), direct_advantage=True)
                   for e in episodes for call in e.calls if call["action"].startswith("post:")]
        actions.extend(Action(call, 0.5 * outcome[e.key], (e.task.id,), direct_advantage=True)
                       for e in episodes for call in e.calls if call["action"] == "aggregate")
        return episodes, actions, extra
    elif arm == "OURS":
        posts = [Post(by_id[e.task.id], e, r, a) for e in episodes for r, a, _ in e.posts]
        rounds = candidate_rounds(posts)
        teacher = frozen_judge or engine
        student = engine if policy is not None else None
        probabilities, probability_calls, probability_targets = judge_boards(
            teacher, observed_boards(rounds, episodes if policy is not None else None), seed, target_engine=student)
        judged = judge_rounds(teacher, rounds, posts, probabilities, seed, references=True,
                              overall="only" if variant == "overall" else False, target_engine=student)
        vectors = judged.features
        extra.update(judge_calls=probability_calls + judged.calls, vectors=serialize_features(vectors))
        if policy is not None:
            extra["supervised_judge_calls"] = probability_targets + judged.targets
        selected = []
        quota = max(0, round((prior_posts + len(posts)) * rho_cf) - prior_measured)
        if quota:
            selected = sorted(posts, key=lambda p: stable_seed(seed, p.key, "calibration"))[:quota]
        if selected:
            extra["counterfactuals"] = counterfactuals(engine, selected, counterfactual_repeats, seed,
                                                     rubric_policy=policy, include_removal=False, reuse_episode=True)
            calibration.observe([vectors[post.key] for post in selected],
                                [extra["counterfactuals"][post.key]["c_sub"] for post in selected])
        extra["calibration_sample"] = {"eligible_posts": len(posts), "sampled_posts": len(selected),
                                       "target_share": rho_cf, "refit": refresh_calibration}
    actions = []
    for episode in episodes:
        final = labels[episode.key]
        problem = by_id[episode.task.id]
        if arm == "R1":
            for call in episode.calls:
                exact = score_problem(parse(call["text"], problem.task), problem)[0]
                actions.extend(team_rewards([call], exact))
        elif arm == "R2":
            actions.extend(team_rewards(episode.calls, final))
        elif arm == "R3":
            actions.extend(parl_rewards(episode, final, progress))
        elif arm == "R4":
            actions.extend(mappa_rewards(episode.calls, [process[(episode.key, c["action"])] for c in episode.calls]))
        elif arm == "R5":
            actions.extend(sharp_rewards(episode.calls, final, masked[episode.key]))
        elif arm == "R6":
            verifier = {call["action"]: score_problem(parse(call["text"], problem.task), problem)[0]
                        for call in episode.calls}
            actions.extend(maporl_rewards(episode.calls, verifier))
        else:
            features = {(r, a): vectors[f"{episode.key}:{r}:{a}"] for r, a, _ in episode.posts}
            actions.extend(calibrated_rewards(episode, outcome[episode.key], features, calibration,
                                               lambda_final=0.0 if variant == "credit-only" else 0.5,
                                               credit=variant != "team-only", aggregator_lambda=0.5))
    if arm == "OURS" and refresh_calibration:
        calibration.refit()
    return episodes, actions, extra
