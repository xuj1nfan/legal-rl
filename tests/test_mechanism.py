import math
import unittest
from legal_rl.mechanism import (early_commitment, quadrant, pivotal_slot, branch_prefix,
                                flip_response, sampling_weight, fixed_prefix)

SEED = '[facts] yes: a\n[rule] no: b\n[exception] unknown: c\n[final] B'


class MechanismTests(unittest.TestCase):
    def test_eci_baseline_smoothing_and_clipping(self):
        self.assertEqual(early_commitment(.2, .2, 1/3), 0)
        self.assertAlmostEqual(early_commitment(.4, .8, .2), 1/3)
        self.assertAlmostEqual(early_commitment(.35, .32, .3), .5)
        self.assertEqual(early_commitment(.9, .4, .2), 1)

    def test_all_four_quadrants(self):
        self.assertEqual(quadrant(.2, .1), 'discovery')
        self.assertEqual(quadrant(.9, .1), 'formal_justification')
        self.assertEqual(quadrant(.9, .001), 'justification')
        self.assertEqual(quadrant(.2, .001), 'bypass')
        self.assertIsNone(quadrant(None, .1))

    def test_pivotal_gold_jump_and_fallback(self):
        slot, _, fallback = pivotal_slot(dict(start=.8, facts=.81, rule=.1, exception=.12))
        self.assertEqual(slot, 'rule'); self.assertFalse(fallback)
        slot, _, fallback = pivotal_slot(dict(start=.8, facts=.81, rule=.82, exception=.83), 'facts')
        self.assertEqual(slot, 'facts'); self.assertTrue(fallback)

    def test_prefix_ends_at_slot_marker_without_pivotal_state(self):
        prefix = branch_prefix(SEED, 'rule')
        self.assertEqual(prefix, '[facts] yes: a\n[rule]')
        self.assertNotIn('[final]', prefix)
        with self.assertRaises(ValueError): branch_prefix('[final] A\n' + SEED, 'rule')

    def test_signed_flip_responses(self):
        weakens = flip_response(-1, -3, 'A', 'B', 'A')
        self.assertAlmostEqual(weakens['C'], math.tanh(2)); self.assertEqual(weakens['E'], 0)
        fixes = flip_response(-3, -1, 'B', 'A', 'A')
        self.assertAlmostEqual(fixes['E'], math.tanh(2)); self.assertEqual(fixes['C'], 0)
        self.assertEqual(fixes['Q'], 1)
        self.assertEqual(flip_response(-1, -3, 'B', 'B', 'A')['E'], 0)

    def test_five_methods_and_no_flip_feature_dependency(self):
        row = dict(group='discovery', completion=SEED, bottleneck='rule', diagnostic_status='ok', correct=False)
        self.assertTrue(fixed_prefix(row, 'map'))  # wrong seeds must also branch
        self.assertEqual(fixed_prefix(row, 'gating'), '')
        row['group'] = 'formal_justification'
        self.assertEqual(fixed_prefix(row, 'map'), '')
        self.assertTrue(fixed_prefix(row, 'branch'))
        self.assertEqual(sampling_weight(dict(row, C=100, E=100, Q=100), 'map'), .7)
        self.assertEqual(sampling_weight(dict(group='bypass'), 'map'), 0)
        self.assertEqual(sampling_weight({}, 'standard'), 1)
        with self.assertRaises(ValueError): sampling_weight({}, 'learnalign')


class SelectionEdgeTests(unittest.TestCase):
    def test_learnalign_null_is_zero_but_missing_fields_fail(self):
        self.assertEqual(sampling_weight(dict(U=.5, alignment=None, correct=False), 'learnalign'), 0.)
        self.assertAlmostEqual(sampling_weight(dict(U=.5, alignment=.2), 'learnalign'), .7)
        self.assertEqual(sampling_weight(dict(U=.1, alignment=-.8), 'learnalign'), 0.)
        for row in ({'U': .5}, {'alignment': None}, {'U': None, 'alignment': None}):
            with self.assertRaises(ValueError): sampling_weight(row, 'learnalign')

    def test_branch_filters_invalid_without_changing_other_groups(self):
        self.assertEqual(sampling_weight({'diagnostic_status': 'invalid'}, 'branch'), 0.)
        self.assertEqual(sampling_weight({'diagnostic_status': 'ok'}, 'branch'), 1.)
        self.assertEqual(sampling_weight({'diagnostic_status': 'invalid'}, 'standard'), 1.)


if __name__ == '__main__': unittest.main()
