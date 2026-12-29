"""Stage 0 contribution and rubric measurements on saved inference episodes."""
import argparse
import json
from math import copysign
from statistics import mean, pstdev

from scipy.stats import spearmanr

from .credit import Post, RUBRICS, counterfactuals, judge_posts
from .episodes import Episode, Settings
from .information import Bootstrap, estimate
from .runtime import MODELS, ROOT, SEED, guarded, write_json
from .scoring import canonical, score_problem
from .smoke import qualified_engine
from .tasks import load_problems, stable_seed

INFERENCE = ROOT / "results/smoke/inference"
CREDIT = ROOT / "results/smoke/credit"


def load_posts(policy):
    directory = INFERENCE / policy
    dataset = json.loads((directory / "t1_selection.json").read_text())["dataset"]
    saved = json.loads((directory / "qualified" / f"{dataset}_I5.json").read_text())
    problems = {problem.id: problem for problem in load_problems(dataset, "dev")}
    settings = Settings(**saved["settings"])
    posts = []
    for row in saved["episodes"]:
        problem = problems[row["problem"]]
        episode = Episode(problem.policy_input(), int(row["episode"].rsplit(":", 1)[1]), settings,
                          calls=row["calls"], answer=row["answer"])
        for call in episode.calls:
            if call["action"].startswith("post:"):
                _, turn, agent = call["action"].split(":")
                key = (int(turn), int(agent))
                episode.posts.append((*key, call["text"]))
                episode.post_tokens[key] = call["completion_tokens"]
        posts.extend(Post(problem, episode, turn, agent) for turn, agent, _ in episode.posts)
    assert len(saved["episodes"]) == 8
    return posts, saved["summary"]["gpu_seconds"]


def measure_contributions(engine, policy, posts, repeats):
    destination = CREDIT / policy
    counts_path = destination / "counterfactual.json"
    if not counts_path.is_file():
        continuations = counterfactuals(engine, posts, repeats, SEED)
        write_json(counts_path, {"K": repeats, "posts": continuations, "inference_stack": engine.stack})
    if not (destination / "fork_noise.json").is_file():
        sampled = sorted(posts, key=lambda post: stable_seed(SEED, post.key, "fork-noise"))[:32]
        seed = stable_seed(SEED, "fork-noise")
        runs = []
        for run_seed in (seed, seed, stable_seed(seed, "different")):
            assert engine.reset_cache()
            runs.append(counterfactuals(engine, sampled, repeats, run_seed, keep_only=True))
        def readout(row, task):
            return None if row["answer"] is None else canonical(row["answer"], task)

        spread, disagreements = [], []
        for post in sampled:
            a, b, c = (run[post.key]["with"] for run in runs)
            a_success, b_success, c_success = (mean(row["success"] for row in rows) for rows in (a, b, c))
            spread.append((a_success - b_success, a_success - c_success))
            disagreements.extend(readout(x, post.problem.task) != readout(y, post.problem.task)
                                 for x, y in zip(a, b, strict=True))
        same, different = zip(*spread, strict=True)
        write_json(destination / "fork_noise.json", {
            "posts": len(sampled), "K": repeats, "inference_stack": engine.stack,
            "same_seed_answer_disagreements": sum(disagreements), "pairs": len(disagreements),
            "same_seed_credit_sd": pstdev(same), "different_seed_credit_sd": pstdev(different),
            "same_seed_credits": same, "different_seed_credits": different, "branches": runs,
        })


def measure_credit(engine, policy, judge, repeats):
    posts, generation_seconds = load_posts(policy)
    destination = CREDIT / policy
    counts_path = destination / "counterfactual.json"
    if judge == policy:
        measure_contributions(engine, policy, posts, repeats)
    source = json.loads(counts_path.read_text())
    assert source["K"] == repeats
    contributions = {definition: [source["posts"][post.key][definition] for post in posts]
                     for definition in ("c_sub", "c_rem")}
    sub, rem = contributions.values()
    agreement = float(spearmanr(sub, rem).statistic) if len(set(sub)) > 1 and len(set(rem)) > 1 else None
    signs = lambda values: [0 if value == 0 else copysign(1, value) for value in values]
    sign_agreement = mean(a == b for a, b in zip(signs(sub), signs(rem), strict=True))
    groups = [post.problem.id for post in posts]
    outcomes = [score_problem(post.episode.answer, post.problem)[0] for post in posts]
    bootstrap = Bootstrap.create(groups)
    measured = {}
    for rubric in RUBRICS:
        if rubric != "U0":
            assert engine.reset_cache()
        features, calls = judge_posts(engine, posts, SEED, roots=(rubric,))
        tokens = sum(call["prompt_tokens"] + call["completion_tokens"] for call in calls)
        wall = max(call["end"] for call in calls) - min(call["start"] for call in calls) if calls else 0.0
        vectors = [features[post.key][rubric] for post in posts]
        summary = {definition: estimate(groups, values, outcomes, vectors, tokens, wall,
                                        generation_seconds, bootstrap)[0]
                   for definition, values in contributions.items()}
        measured[rubric] = {"summary": summary, "calls": calls, "features": features}
        print(policy, judge, rubric, summary, flush=True)
    write_json(destination / f"{judge}.json", {
        "policy": policy, "judge": judge, "generation_gpu_seconds": generation_seconds,
        "load_seconds": engine.load_seconds, "K": repeats, "grades": measured, "posts": len(posts),
        "inference_stack": engine.stack, "fork_inference_stack": source["inference_stack"],
        "credit_agreement": {"spearman": agreement, "sign_agreement": sign_agreement},
    })


def run_credit(policies, judge, repeats):
    pending = [policy for policy in policies if not (CREDIT / policy / f"{judge}.json").is_file()]
    if not pending:
        return
    engine = qualified_engine(judge, prefix_cache=True, max_context=16384)
    try:
        for policy in pending:
            measure_credit(engine, policy, judge, repeats)
    finally:
        engine.close()


def measure_derived_judge(engine, policy, judge, posts):
    from .derived_judge import candidate_rounds, judge_boards, judge_rounds, observed_boards, serialize_features
    from .derived_metrics import credit_metrics

    rounds = candidate_rounds(posts)
    episodes = {post.episode.key: post.episode for post in posts}
    probabilities, calls, _ = judge_boards(engine, observed_boards(rounds, episodes.values()), SEED)
    judged = judge_rounds(engine, rounds, posts, probabilities, SEED, overall=True, references=True)
    calls += judged.calls
    report = {"policy": policy, "judge": judge, "posts": len(posts), "load_seconds": engine.load_seconds,
              "parse_rate_by_kind": {kind: mean(row["parsable"] for row in calls if row["judge_kind"] == kind)
                                     for kind in ("probability", "claims", "overall")},
              "features": serialize_features(judged.features), "calls": calls, "inference_stack": engine.stack,
              "retention_features": serialize_features(judged.retained_features)}
    counts_path = CREDIT / policy / "counterfactual.json"
    if counts_path.is_file():
        credit = json.loads(counts_path.read_text())["posts"]
        report["credit_fit"] = credit_metrics({post.key: post.problem.id for post in posts}, judged.features,
                                             {post.key: post.episode.post_tokens[post.round, post.agent]
                                              for post in posts}, credit)
    write_json(CREDIT / policy / f"derived_judge_{judge}.json", report)


def run_contribution_smoke(policy, repeats):
    posts, _ = load_posts(policy)
    engine = qualified_engine(policy, prefix_cache=True, max_context=16384)
    try:
        measure_contributions(engine, policy, posts, repeats)
        _, calls = judge_posts(engine, posts[:1], SEED, roots=("U1",))
        call, = calls
        write_json(CREDIT / policy / "judge_parse_probe.json", {
            "parsed": call["parsable"], "call": call, "inference_stack": engine.stack,
        })
        if not call["parsable"]:
            raise RuntimeError("The smoke judge response did not parse")
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policies", nargs="+", choices=("qwen35_9b", "gemma4_12b"))
    parser.add_argument("judge", choices=MODELS)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--contribution-smoke", action="store_true")
    args = parser.parse_args()
    assert all(args.judge in (policy, "qwen38") for policy in args.policies) and args.repeats >= 1
    assert (ROOT / "results/preflight" / f"{args.judge}.json").is_file()
    if args.contribution_smoke:
        assert args.policies == [args.judge]
        run_contribution_smoke(args.judge, args.repeats)
    elif args.judge == "qwen38":
        from .judge_fit_smoke import co_location_smoke

        for policy in args.policies:
            co_location_smoke(policy, args.judge)
    else:
        raise ValueError("Use --contribution-smoke for the frozen-base judge")


if __name__ == "__main__":
    guarded(main)
