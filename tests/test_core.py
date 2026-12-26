"""Tests of the numpy / standard-library parts: python -m unittest discover tests"""
import json
import os
import random
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pccr import annotations, crrm, metrics, pchc, prompts
from pccr.config import load_config


def relu(x):
    return np.maximum(x, 0)


class CounterfactualLoss(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)  # noqa: E731
        self.img = {k: unit(rng.normal(size=(5, 8))) for k in 'abc'}
        self.txt = {k: unit(rng.normal(size=(5, 8))) for k in 'ac'}

    def s(self, t, i):
        return (self.txt[t] * self.img[i]).sum(-1)

    def test_fields(self):
        self.assertEqual(pchc.CRS_MODES['pair'], ('img_a', 'img_c', 'text_a', 'text_c'))
        self.assertEqual(pchc.CRS_MODES['chain'], ('img_a', 'img_b', 'img_c', 'text_a', 'text_c'))
        self.assertEqual(pchc.CRS_MODES['no_cs'], ('img_a', 'img_b', 'text_a'))

    def test_values(self):
        g, s = 0.1, self.s
        pair = relu(g + s('a', 'c') - s('a', 'a')) + relu(g + s('c', 'a') - s('c', 'c'))
        chain = pair + relu(g + s('c', 'b') - s('c', 'a')) + relu(g + s('a', 'b') - s('a', 'c'))
        np.testing.assert_allclose(pchc.crs_loss('pair', s, g, relu), pair)
        np.testing.assert_allclose(pchc.crs_loss('chain', s, g, relu), chain)
        np.testing.assert_allclose(pchc.crs_loss('no_cs', s, g, relu), relu(g + s('a', 'b') - s('a', 'a')))

    def test_zero_when_satisfied(self):
        scores = {('a', 'a'): 0.9, ('a', 'c'): 0.5, ('c', 'c'): 0.8, ('c', 'a'): 0.6}
        self.assertEqual(pchc.crs_loss('pair', lambda t, i: scores[t, i], 0.1, relu), 0)


class PCHC(unittest.TestCase):
    def test_part_selection(self):
        scores = {'head': 0.9, 'upper_body': 0.4, 'lower_body': 0.7, 'footwear': pchc.MISSING_PART_SCORE}
        self.assertEqual(pchc.select_discrepant_part(scores), ('upper_body', 0.4))
        self.assertEqual(pchc.select_discrepant_part({'head': -1.0}), (None, None))

    def test_indicator_and_threshold(self):
        self.assertEqual(pchc.semantic_discrepancy('yes', 'white pants', 'blue jeans'), 1)
        self.assertEqual(pchc.semantic_discrepancy('yes', 'NS', 'blue jeans'), 0)
        self.assertEqual(pchc.semantic_discrepancy('no', 'white pants', 'blue jeans'), 0)
        self.assertTrue(pchc.should_construct(1, 0.6, 0.65))
        self.assertFalse(pchc.should_construct(1, 0.65, 0.65))
        self.assertFalse(pchc.should_construct(0, 0.1, 0.65))

    def test_caption(self):
        self.assertEqual(pchc.counterfactual_caption('He wears White  pants and shoes.', 'white pants', 'blue jeans'),
                         'He wears blue jeans and shoes.')
        self.assertIsNone(pchc.counterfactual_caption('He wears shorts.', 'white pants', 'blue jeans'))

    def test_part_masks(self):
        masks = pchc.part_masks(np.array([[0, 2, 5], [9, 18, 13]]), 'lip')
        self.assertEqual({k: int(m.sum()) for k, m in masks.items()},
                         {'head': 2, 'upper_body': 1, 'lower_body': 1, 'footwear': 1})

    def test_resume_check(self):
        a = [{'caption': 'x', 'pos_image': '1.jpg', 'neg_image': '2.jpg'}]
        self.assertTrue(pchc.same_records(a, [dict(a[0], extra=1)]))
        self.assertFalse(pchc.same_records(a, [dict(a[0], neg_image='3.jpg')]))


class CRRM(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.S0 = rng.normal(size=(40, 30))
        self.views = {}
        for q in range(40):
            idx = crrm.top_k_indices(self.S0[q], 4)
            self.views[q] = {'view_scores': rng.normal(size=(4, 30)), 'topk_scores': self.S0[q, idx],
                             'semantic_conf': rng.uniform(size=4)}

    def test_weights(self):
        p = crrm.CRRMParams()
        s, v = np.array([3.0, 2.0, 1.0, 0.5]), np.array([0.9, 0.1, 0.5, 0.5])
        z = lambda x: (x - x.mean()) / (x.std() + 1e-6)  # noqa: E731
        u = p.mu_s * z(s) + p.mu_v * z(v)
        w = np.exp(u / p.eta) * p.delta ** np.arange(4)
        np.testing.assert_allclose(crrm.view_weights(s, v, p), w / w.sum(), rtol=1e-9)
        np.testing.assert_allclose(crrm.view_weights(s, v, crrm.CRRMParams(scs=False)), [0.25] * 4)

    def test_algorithm(self):
        p = crrm.CRRMParams()
        S, info = crrm.crrm_rerank(self.S0, self.views, p)
        margin = np.sort(self.S0, axis=1)[:, -1] - np.sort(self.S0, axis=1)[:, -2]
        self.assertEqual(info['reranked'], int((margin < p.tau_c).sum()))
        for q in range(40):
            expected = self.S0[q]
            if margin[q] < p.tau_c:
                view = self.views[q]
                w = crrm.view_weights(view['topk_scores'], view['semantic_conf'], p)
                expected = p.lam * self.S0[q] + (1 - p.lam) * (w[:, None] * view['view_scores']).sum(0)
            np.testing.assert_allclose(S[q], expected, rtol=1e-5, atol=1e-6)

    def test_ablation_and_missing(self):
        _, info = crrm.crrm_rerank(self.S0, self.views, crrm.CRRMParams(gating=False))
        self.assertEqual(info['reranked'], 40)
        S, info = crrm.crrm_rerank(self.S0, {}, crrm.CRRMParams())
        self.assertEqual(info['missing'], info['low_confidence'])
        np.testing.assert_allclose(S, self.S0, rtol=1e-6)

    def test_semantic_confidence(self):
        np.testing.assert_allclose(crrm.semantic_confidence([[1.0, None], [None], [0.0, 0.5]]), [1.0, 0.625, 0.25])

    def test_params(self):
        with self.assertRaises(ValueError):
            crrm.CRRMParams.from_dict({'temperature': 1})


class Metrics(unittest.TestCase):
    def test_known_ranking(self):
        # query 0: relevant images at ranks 1 and 3; query 1: at rank 2
        scores = np.array([[0.9, 0.5, 0.4, 0.1], [0.2, 0.3, 0.9, 0.1]])
        ranks, ap = metrics.per_query_metrics(scores, [0, 1], img2pid=[7, 8, 7, 9], txt2pid=[7, 8])
        np.testing.assert_allclose(ranks, [0, 1])
        np.testing.assert_allclose(ap, [(1 + 2 / 3) / 2, 0.5], rtol=1e-6)
        r = metrics.summarize(ranks, ap)
        self.assertEqual((r['img_r1'], r['img_r5']), (50.0, 100.0))


class Annotations(unittest.TestCase):
    ITEMS = [
        {'split': 'train', 'id': 1, 'file_path': 'a.jpg', 'captions': ['A man.', 'Tall man.', 'third']},
        {'split': 'test', 'id': 5, 'img_path': 'b.jpg', 'captions': ['A woman in RED.', 'She walks.'],
         'attributes': [['red'], []]},
        {'split': 'test', 'id': 5, 'img_path': 'c.jpg', 'captions': ['Red coat.', 'Boots.']},
    ]

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, 'ann.json')
        with open(self.path, 'w') as f:
            json.dump(self.ITEMS, f)

    def tearDown(self):
        self.dir.cleanup()

    def test_splits(self):
        self.assertEqual([t['caption'] for t in annotations.load_train_list(self.path, 2)], ['A man.', 'Tall man.'])
        with self.assertRaises(RuntimeError):
            annotations.load_train_list(self.path, 2, use_detailed_captions=True)
        with self.assertRaises(RuntimeError):
            annotations.load_test_list(self.path, split='val')

    def test_index(self):
        index = annotations.load_test_index({'ann_file': self.path, 'captions_per_image': 2})
        self.assertEqual(index.text, ['a woman in red', 'she walks', 'red coat', 'boots'])
        self.assertEqual(index.txt2img, {t: [0, 1] for t in range(4)})
        self.assertEqual(index.attributes, [['red'], [], None, None])

    def test_erasure(self):
        text = ' '.join('w%d' % i for i in range(10))
        for ratio, kept in ((0, 10), (0.2, 8), (0.6, 4), (1.0, 1)):
            words = annotations.erase_words(text, ratio, random.Random(0)).split()
            self.assertEqual(len(words), kept)
            self.assertEqual(words, sorted(words, key=lambda w: int(w[1:])))
        index = annotations.load_test_index({'ann_file': self.path, 'captions_per_image': 2}, erase_ratio=0.5)
        self.assertEqual(index.attributes, [None] * 4)


class ConfigsAndPrompts(unittest.TestCase):
    def test_configs(self):
        for name in ('cuhk', 'icfg', 'rstp'):
            path = os.path.join(ROOT, 'configs', name + '.yaml')
            cfg = load_config(path, data_root='/data')
            self.assertEqual(cfg['dataset'], name)
            self.assertTrue(cfg['ann_file'].startswith('/data'))
            self.assertTrue(cfg['pchc']['enable_crs'])
            self.assertEqual(crrm.CRRMParams.from_dict(cfg['crrm']), crrm.CRRMParams())
            self.assertFalse(any(v for k, v in cfg['legacy'].items() if k != 'num_pos_samples'))
            legacy = load_config(path, legacy=True)
            self.assertFalse(legacy['pchc']['enable_crs'])
            self.assertTrue(legacy['legacy']['cf_as_new_ids'])
        self.assertEqual(load_config(os.path.join(ROOT, 'configs', 'pretrain_luperson.yaml'))['dataset'], 'luperson')

    def test_prompts(self):
        self.assertIn('"different"', prompts.semantic_verification('a', 'b', 'head'))
        positive, negative = prompts.edit_prompts('upper body', 'white shirt', 'blue jacket')
        self.assertIn('blue jacket', positive)
        self.assertEqual(negative, 'white shirt')


if __name__ == '__main__':
    unittest.main()
