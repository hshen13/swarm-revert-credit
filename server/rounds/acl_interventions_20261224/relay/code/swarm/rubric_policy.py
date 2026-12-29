"""Apply the training rubric to the live board with a local judge role."""
from dataclasses import dataclass
import json

from .credit import Post, SELECTABLE_RUBRICS, judge_posts
from .runtime import ROOT


@dataclass(frozen=True)
class RubricPolicy:
    rubric: str
    calibration: object
    filters: bool = True

    def __post_init__(self):
        if self.rubric not in SELECTABLE_RUBRICS:
            raise ValueError(f"Rubric {self.rubric} cannot score a live board")

    @property
    def guidance(self):
        wording = json.loads((ROOT / "plan/rubrics/draft.json").read_text())
        criteria, _, _ = wording[self.rubric].partition(" Return ")
        return f"Write a post that meets these judging criteria. {criteria}"

    def setup(self, engine, episodes, round_index):
        pass

    def score_round(self, engine, episodes, round_index):
        posts = [Post(None, episode, r, agent) for episode in episodes
                 for r, agent, _ in episode.posts if r == round_index]
        vectors, calls = judge_posts(engine, posts, episodes[0].settings.seed,
                                     roots=(self.rubric,), runtime=True)
        lookup = {episode.key: episode for episode in episodes}
        for call in calls:
            lookup[call["episode"]].calls.append(call)
        for episode in episodes:
            current = [post for post in episode.posts if post[0] == round_index]
            for r, agent, _ in current:
                feature = vectors[f"{episode.key}:{r}:{agent}"][self.rubric]
                episode.board_grades[r, agent] = self.calibration.predict(feature)
            ranked = sorted(current, key=lambda post: (-episode.board_grades[post[:2]], post[1]))
            kept = ranked[:(episode.settings.agents + 1) // 2]
            episode.kept_posts.extend(sorted(kept, key=lambda post: post[1]))


@dataclass(frozen=True)
class DerivedBoardPolicy:
    calibration: object
    costs: object
    round_weights: dict
    keep_everything: bool = False
    always_continue: bool = False
    keep_scale: float = 1.0
    stop_scale: float = 1.0

    filters = True
    rubric = "derived"

    @property
    def guidance(self):
        from .derived_judge import WORDING

        return WORDING["guidance"]

    def setup(self, engine, episodes, round_index):
        from .derived_judge import judge_boards

        boards = [(episode, round_index, episode.kept_posts) for episode in episodes
                  if round_index not in episode.board_probabilities]
        if not boards:
            return
        probabilities, calls, _ = judge_boards(engine, boards, episodes[0].settings.seed, runtime=True)
        by_episode = {call["episode"]: call for call in calls}
        for episode, turn, _ in boards:
            episode.board_probabilities[turn] = probabilities[episode.key, turn]
            episode.calls.append(by_episode[episode.key])

    def score_round(self, engine, episodes, round_index):
        from .derived_credit import continue_round, keep_post
        from .derived_judge import judge_rounds

        posts = [Post(None, episode, r, agent) for episode in episodes
                 for r, agent, _ in episode.posts if r == round_index]
        fit = self.calibration.model
        probabilities = {(episode.key, round_index - 1): episode.board_probabilities[round_index - 1]
                         for episode in episodes}
        judged = judge_rounds(engine, [(episode, round_index) for episode in episodes], posts, probabilities,
                              episodes[0].settings.seed, runtime=True, overall="only" if fit.overall else False)
        lookup = {episode.key: episode for episode in episodes}
        for call in judged.calls:
            lookup[call["episode"]].calls.append(call)
        for episode in episodes:
            threshold = self.keep_scale * self.costs.threshold(episode.settings, round_index)
            current = sorted((post for post in episode.posts if post[0] == round_index), key=lambda post: post[1])
            for entry in current:
                r, agent, _ = entry
                key = f"{episode.key}:{r}:{agent}"
                episode.board_grades[r, agent] = fit.predict(judged.features[key])
                tokens = episode.post_tokens[r, agent]
                if self.keep_everything or keep_post(judged.retained_features[key], fit, tokens, threshold):
                    episode.kept_posts.append(entry)
        self.setup(engine, episodes, round_index)
        for episode in episodes:
            p_hat = episode.board_probabilities[round_index]
            if (round_index < episode.settings.rounds and not self.always_continue and p_hat is not None
                    and not continue_round(p_hat, round_index, self.round_weights[round_index + 1], self.stop_scale)):
                episode.stopped_round = round_index
