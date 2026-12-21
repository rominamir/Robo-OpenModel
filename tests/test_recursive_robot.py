import unittest
import numpy as np
from scripts.recursive_robot import solve, validate, group


class PracticeRidge(unittest.TestCase):
    p = dict(attention=1, feedforward=1, time=1, ridge=.1, guard=.6, tier_a=.25)

    def test_schema(self):
        validate(self.p)
        for d in (dict(time=True), dict(time=-1), dict(extra=1), dict(ridge=0),
                  dict(guard=1.01), dict(tier_a=float("nan"))):
            with self.assertRaises(ValueError):
                validate({**self.p, **d})
        with self.assertRaises(ValueError):
            validate({})
        self.assertEqual(group("model.action_in_proj"), "fixed")
        with self.assertRaises(ValueError):
            group("other")

    def test_ridge(self):
        a = np.array([[1., 2.], [1., -1.]])
        new = np.array([[2., .4], [.4, 2.]])
        guard, spatial = np.diag([0., 3.]), np.diag([2., 0.])
        x = solve(a, new, guard, spatial, self.p)
        h = new / 2 + .1 * np.eye(2)
        np.testing.assert_allclose(x @ (h + np.diag([.3, .9])), a @ h)
        np.testing.assert_array_equal(
            solve(a, new, guard, spatial, dict(self.p, guard=0)), a)
        with self.assertRaises(ValueError):
            solve(a, new, guard, spatial * 0, self.p)
