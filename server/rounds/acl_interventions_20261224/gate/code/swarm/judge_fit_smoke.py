"""Measure whether a small policy and the second frozen judge can run together."""
from dataclasses import replace

from .episodes import run
from .credit_run import CREDIT, load_posts, measure_derived_judge
from .runtime import write_json
from .smoke import qualified_engine


def co_location_smoke(policy, judge):
    destination = CREDIT / policy / f"co_location_{judge}.json"
    if destination.is_file():
        return
    posts, _ = load_posts(policy)
    # Leave a margin for driver and process allocations outside vLLM's budget.
    judge_fraction, policy_fraction = (0.73, 0.25) if policy == "qwen35_9b" else (0.68, 0.30)
    engines = []
    try:
        try:
            engines.append(qualified_engine(judge, prefix_cache=True, max_context=8192, memory=judge_fraction))
            engines.append(qualified_engine(policy, prefix_cache=True, max_context=8192, memory=policy_fraction))
        except (RuntimeError, ValueError) as error:
            write_json(destination, {"fits": False, "policy": policy, "judge": judge,
                                     "judge_fraction": judge_fraction, "policy_fraction": policy_fraction,
                                     "failure_stage": "judge" if not engines else "policy",
                                     "error": str(error)})
            return
        sample = list({post.episode.key: post.episode for post in posts}.values())
        probe = run(engines[1], [episode.task for episode in sample], replace(sample[0].settings, agents=8, rounds=1))
        measure_derived_judge(engines[0], policy, judge, posts)
        write_json(destination, {"fits": True, "policy": policy, "judge": judge,
                                 "judge_fraction": judge_fraction, "policy_fraction": policy_fraction,
                                 "judge_stack": engines[0].stack, "policy_stack": engines[1].stack,
                                 "policy_round_requests": sum(len(episode.posts) for episode in probe),
                                 "policy_probe": [call for episode in probe for call in episode.calls]})
    finally:
        for engine in reversed(engines):
            engine.close()
