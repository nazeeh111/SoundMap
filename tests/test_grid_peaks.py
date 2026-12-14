"""Independent neighborhood oracle and recorded-map regression checks."""
import json
from pathlib import Path
import unittest

import numpy as np

from evaluation.peaks import select_peaks


def grid(power):
    x, y = np.indices(power.shape)
    return np.array([x * 0.4, y * 0.1, np.full_like(x, 1.5, dtype=float)])


def regional_maxima(power):
    # Flood every equal-height plateau and compare its whole boundary.
    todo = set(map(tuple, np.argwhere(power > 0)))
    maxima = []
    while todo:
        stack = [todo.pop()]
        level = power[stack[0]]
        region = set()
        higher = False
        while stack:
            point = stack.pop()
            region.add(point)
            i, j = point
            for a in range(max(0, i-1), min(power.shape[0], i+2)):
                for b in range(max(0, j-1), min(power.shape[1], j+2)):
                    higher |= power[a, b] > level
                    if power[a, b] == level and (a, b) in todo:
                        stack.append((a, b))
                        todo.remove((a, b))
        if not higher:
            maxima.append((min(region), len(region)))
    return sorted(maxima, key=lambda pair: (-power[pair[0]], pair[0]))


class GridPeakTests(unittest.TestCase):
    def test_only_one_peak_per_plateau_and_no_high_shoulders(self):
        power = np.array([[1., 3., 3., 3., 3., 5., 1.],
                          [1., 1., 1., 1., 1., 1., 1.],
                          [4., 4., 1., 2., 1., 1., 1.]])
        found = select_peaks(power, grid(power), 10, .01, 'local')
        self.assertEqual([p['power'] for p in found], [5., 4., 2.])
        self.assertEqual([p['plateau_cells'] for p in found], [1, 2, 1])
        self.assertTrue(all(p['touches_scan_edge'] for p in found))
        self.assertEqual(found[1]['position_m'], [.8, 0., 1.5])

    def test_matches_independent_flood_fill_on_integer_and_degenerate_grids(self):
        rng = np.random.default_rng(193)
        arrays = [np.ones((5, 5)), np.ones((1, 1)), np.array([[3., 1., 3., 1.]])]
        arrays += [rng.integers(-1, 5, size=(7, 8)).astype(float) for _ in range(100)]
        for a in arrays:
            xyz = grid(a)
            result = select_peaks(a, xyz, 20, .001, 'local')
            expected = regional_maxima(a)[:20]
            self.assertEqual([p['position_m'] for p in result],
                             [xyz[:, *index].tolist() for index, _ in expected])
            self.assertEqual([p['plateau_cells'] for p in result], [size for _, size in expected])

    def test_separation_uses_metres_not_indices_and_levels_stay_finite(self):
        p = np.zeros((3, 4))
        p[0, 0], p[0, 2], p[2, 0] = 1e200, 1., 1e-200
        found = select_peaks(p, grid(p), 3, .3, 'local')
        self.assertEqual([x['power'] for x in found], [1e200, 1e-200])
        self.assertEqual(found[-1]['level_relative_to_map_peak_db'], -4000.)

    def test_recorded_maps_and_legacy_point_selection(self):
        for hz in (4000, 5000):
            stem = Path(__file__).resolve().parents[1] / 'docs/presentation' / f'band-{hz}'
            report = json.loads(stem.with_suffix('.json').read_text())
            with np.load(stem.with_suffix('.npz')) as data:
                args = data['power'], data['coordinates_m'], 3, report['peak_separation_m']
                points = select_peaks(*args, mode='points')
                local = select_peaks(*args, mode='local')
            self.assertEqual(points[0]['position_m'], local[0]['position_m'])
            for actual, old in zip(points, report['peaks'], strict=True):
                self.assertEqual(actual['position_m'], old['position_m'])
                self.assertEqual(actual['power'], old['power'])
                self.assertAlmostEqual(actual['level_relative_to_map_peak_db'], old['level_relative_to_map_peak_db'])
            if hz == 4000:
                self.assertNotIn(points[1]['position_m'], [p['position_m'] for p in local])

    def test_count_disconnected_ties_before_suppression_in_both_modes(self):
        for mode in ('local', 'points'):
            for row, count, regions in [([3, 1, 3], 2, 2), ([3, 3, 1, 3], 3, 2), ([3, 3, 3], 3, 1)]:
                power = np.array([row], dtype=float)
                peak, = select_peaks(power, grid(power), 1, 100., mode)
                self.assertEqual(peak['strongest_regions'], regions)
                self.assertEqual(peak['strongest_cells'], count)
                self.assertTrue(peak['position_is_representative'])
