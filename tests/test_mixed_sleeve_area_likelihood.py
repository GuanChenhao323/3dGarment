import math
import unittest

import numpy as np

from scripts.mixed_sleeve_area_likelihood import predict_side


class SleeveAreaLikelihoodTest(unittest.TestCase):
    def test_uniform_prior_is_invariant_to_unequal_grid_subdivision(self):
        # Only the first log area changes. Its marginal over q has a closed form.
        sigma = 0.08
        r = 0.2
        observation = [np.exp(r), 1.0]
        gaussian = (np.zeros(2), np.eye(2) / sigma**2, 4 * math.log(sigma))
        argument = math.sqrt(2) * sigma
        mass = (
            sigma
            * math.sqrt(math.pi / 2)
            * (math.erf((1 - r) / argument) + math.erf(r / argument))
        )
        expected = mass / (mass + math.exp(-0.5 * (r / sigma) ** 2))
        for nodes in ([1.0, 2.0], [1.0, 1.01, 1.11, 1.76, 2.0]):
            grid = [(q, np.array([np.exp(q - 1), 1.0])) for q in nodes]
            q, probability = predict_side(grid, observation, (gaussian, gaussian))
            self.assertAlmostEqual(probability, expected, places=10)
            self.assertAlmostEqual(q, 1 + r, places=12)

    def test_zero_measured_area_abstains(self):
        grid = [(1.0, np.ones(2)), (2.0, 2 * np.ones(2))]
        model = (np.zeros(2), np.eye(2), 0.0)
        self.assertEqual(predict_side(grid, [1.0, 0.0], (model, model)), (None, None))


if __name__ == "__main__":
    unittest.main()
