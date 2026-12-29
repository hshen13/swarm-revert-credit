"""Calibration and decision rules registered in amendment 03."""
from dataclasses import dataclass
from math import ceil, log1p


@dataclass(frozen=True)
class CreditFeatures:
    p_hat: float
    n_plus: int
    n_minus: int
    remaining: int
    overall: int | None = None


@dataclass(frozen=True)
class CreditFit:
    beta: float = 1.0
    gamma: float = 1.0
    delta: float = 1.0
    overall_weight: float = 0.0
    probability_factor: bool = True
    overall: bool = False

    def bracket(self, features):
        if self.overall:
            return self.overall_weight * (features.overall or 0)
        return (self.beta * self.delta ** features.remaining * features.n_plus
                - self.gamma * features.n_minus)

    def predict(self, features):
        if features is None:
            return 0.0
        factor = features.p_hat * (1 - features.p_hat) if self.probability_factor else 1.0
        return factor * self.bracket(features)


def fit_credit(rows, probability_factor=True, fixed_delta=None, overall=False):
    import numpy as np
    from scipy.optimize import least_squares, nnls

    if not rows:
        raise ValueError("Calibration requires at least one parsable post")
    features, target = zip(*rows, strict=True)
    y = np.asarray(target)
    p = np.array([row.p_hat for row in features])
    factor = p * (1 - p) if probability_factor else np.ones(len(p))
    if overall:
        x = factor * np.array([row.overall or 0 for row in features])
        scale = float(x @ y / (x @ x)) if np.any(x) else 0.0
        return CreditFit(overall_weight=scale, probability_factor=probability_factor, overall=True)

    positive = factor * np.array([row.n_plus for row in features])
    negative = -factor * np.array([row.n_minus for row in features])
    remaining = np.array([row.remaining for row in features])

    def design(delta):
        return np.column_stack((positive * delta ** remaining, negative))

    if fixed_delta is not None or not np.any(positive * remaining):
        delta = 1.0 if fixed_delta is None else fixed_delta
        beta, gamma = nnls(design(delta), y)[0]
    else:
        x0 = (*nnls(design(0.5), y)[0], 0.5)

        def residual(parameters):
            return design(parameters[2]) @ parameters[:2] - y

        beta, gamma, delta = least_squares(residual, x0, bounds=((0, 0, 0), (np.inf, np.inf, 1))).x
    return CreditFit(float(beta), float(gamma), float(delta), probability_factor=probability_factor)


class DerivedCalibration:
    def __init__(self, fit=None, variant="full"):
        self.model = fit
        self.variant = variant
        self.rows = []

    def observe(self, features, contributions):
        self.rows.extend((row, outcome) for row, outcome in zip(features, contributions, strict=True)
                         if row is not None)

    def refit(self):
        if self.variant == "no-calibration":
            self.model = CreditFit()
        elif self.rows:
            self.model = fit_credit(self.rows, probability_factor=self.variant != "no-probability",
                                    fixed_delta=1.0 if self.variant == "no-discount" else None,
                                    overall=self.variant == "overall")

    def predict(self, features):
        return 0.0 if self.model is None else self.model.predict(features)


@dataclass(frozen=True)
class BoardCosts:
    token_compute_seconds: float
    kv_bytes_per_token: float
    bandwidth: float
    episode_seconds: float

    def threshold(self, settings, round_index):
        future = settings.agents * settings.post_cap * (settings.rounds - round_index) + settings.final_cap
        return (self.token_compute_seconds + self.kv_bytes_per_token * future / self.bandwidth) / self.episode_seconds


def keep_post(features, fit, token_count, threshold):
    return (features is not None
            and (1 - features.p_hat) * fit.bracket(features) > threshold * token_count)


def continue_round(p_hat, round_index, next_round_weight, scale=1.0):
    return (1 - p_hat) * next_round_weight > scale * log1p(1 / round_index)


def calibration_size(p, variance, repeats=4):
    if variance <= 0:
        return 800
    return max(200, min(800, ceil(30 * (2 * p * (1 - p) / repeats) / variance)))


def agent_count(p, beta, m, q, bandwidth_knee):
    choices = (2, 4, 8, 16)
    eligible = [n for n in choices
                if (1 - p) * beta * m * q * (1 - q) ** (n - 1) >= 1 / (bandwidth_knee + n)]
    return max(eligible, default=choices[0])
