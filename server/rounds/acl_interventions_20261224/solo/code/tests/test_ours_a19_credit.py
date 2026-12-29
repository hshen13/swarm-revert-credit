"""Toy-batch checks specified in the Amendment 19 reproduction cards."""

import unittest

from swarm.ours_a19_credit import (
    atgrpo_rewards, c3_advantages, ccpo_answerer_rewards, ccpo_reader_rewards,
    cosac_advantage, cosac_coefficients, drmas_advantages, gae, grpo_advantages,
    lead_reader_advantages, magrpo_advantages, maxrl_advantages, sharp_rewards,
)


class PaperCreditTests(unittest.TestCase):
    def test_magrpo_joint_return_is_centered_without_standardization(self):
        self.assertEqual(magrpo_advantages([1, 0, 1, 0]), [0.5, -0.5, 0.5, -0.5])
        self.assertEqual(magrpo_advantages([1, 1, 1, 1]), [0.0] * 4)

    def test_c3_excludes_self_and_weights_other_alternatives_by_draws(self):
        self.assertEqual(c3_advantages([[1, 1], [0, 1], [0, 0]]), [0.75, 0.0, -0.75])
        for actual, expected in zip(c3_advantages([[1, 1], [0], [1, 0, 0]]), [0.75, -0.6, -1 / 3]):
            self.assertAlmostEqual(actual, expected)

    def test_drmas_counts_each_active_step_and_separates_agent_slots(self):
        rewards = [(0, 1), (0, 1), (0, 1), (0, 0), ("answerer", 1), ("answerer", 0), (1, 1)]
        reader_scale = (3 / 16) ** 0.5 + 1e-6
        answerer_scale = 0.5 + 1e-6
        expected = [0.25 / reader_scale] * 3 + [-0.75 / reader_scale, 0.5 / answerer_scale,
                                                -0.5 / answerer_scale, 0]
        for actual, value in zip(drmas_advantages(rewards), expected):
            self.assertAlmostEqual(actual, value)

    def test_lead_routes_gated_credit_and_divides_by_active_readers(self):
        self.assertEqual(lead_reader_advantages(1, [1, 0, -1], 0.1), [0.2, 0.2, 0])
        self.assertEqual(lead_reader_advantages(-1, [1, 0, -1], 0.75), [0, -0.1, -0.1])
        self.assertEqual(lead_reader_advantages(-1, [1], 0.75), [0])

    def test_atgrpo_masks_local_reward_and_normalizes_within_one_prompt(self):
        rewards = atgrpo_rewards([0, 0, 0, 0], [(1, 1, 1), (1, 0, 1), (1, 1, 0), (0, 0, 1)])
        self.assertEqual(rewards, [1, 0.2, 0, 0])
        for actual, expected in zip(grpo_advantages(rewards), [7, -1, -3, -3]):
            self.assertAlmostEqual(actual, expected / 17**0.5, places=5)

    def test_sharp_mixes_terminal_marginal_and_process_rewards(self):
        readers, answerer = sharp_rewards(1, [0, 1], [1, 0.5], 1)
        for actual, expected in zip([*readers, answerer], [1.9, 0.95, 1.45]):
            self.assertAlmostEqual(actual, expected)
        advantages = grpo_advantages([readers[0], 0.1], epsilon=0)
        for actual, expected in zip(advantages, [1, -1]):
            self.assertAlmostEqual(actual, expected)

    def test_ccpo_shapes_reader_marginal_and_fuses_answerer_streams(self):
        joint = [1, 0, 1, 0]
        self.assertEqual(ccpo_reader_rewards(joint, [0, 1, 1, 0]), [1, -1, 0, 0])
        shaped = ccpo_reader_rewards(joint, [0, 1, 1, 0], (0, 1), epsilon=0)
        self.assertAlmostEqual(shaped[0], 0.76159416)
        self.assertEqual(shaped[1:], [-shaped[0], 0, 0])
        answerer = ccpo_answerer_rewards(joint, [0, 1, 1, 0], (0, 1), (0.5, 0.5), (0.5, 0.5), epsilon=0)
        self.assertEqual(answerer, [0, 0, 1, -1])

    def test_cosac_ridge_fit_and_two_conditional_continuation_means(self):
        coefficient = cosac_coefficients([[1, 0], [0, 1]], [1, 0], ridge=1)
        self.assertEqual(coefficient.tolist(), [0.5, 0.0])
        self.assertEqual(cosac_advantage(coefficient, [[1, 0], [1, 0]], [[0, 1], [1, 0]]), 0.25)

    def test_maxrl_centers_then_scales_by_pass_rate(self):
        self.assertEqual(maxrl_advantages([1, 0, 0, 0], epsilon=0), [3, -1, -1, -1])
        self.assertEqual(maxrl_advantages([0, 0, 0, 0]), [0] * 4)

    def test_one_agent_grpo_spreads_one_normalized_score_over_all_tokens(self):
        self.assertEqual(grpo_advantages([1, 0, 1, 0], epsilon=0), [1, -1, 1, -1])
        self.assertEqual(grpo_advantages([1, 1, 1, 1]), [0] * 4)

    def test_mappo_gae_bootstraps_between_waves_but_not_after_terminal(self):
        advantages, targets = gae([0, 1], [0.2, 0.4])
        for actual, value in zip(advantages, [0.7603, 0.6]):
            self.assertAlmostEqual(actual, value)
        for actual, value in zip(targets, [0.9603, 1.0]):
            self.assertAlmostEqual(actual, value)
