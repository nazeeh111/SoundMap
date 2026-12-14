"""Publication, grid geometry, overlap and preview integrity."""
from base64 import b64decode
from io import BytesIO
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import acoular as ac
from bokeh.embed import file_html
from bokeh.palettes import Magma256
import numpy as np
from PIL import Image

from evaluation import offline
from evaluation.comparison import shared_bins


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.output = Path(folder.name) / 'maps'
        grid = ac.RectGrid(x_min=0, x_max=1, y_min=0, y_max=.8, increment=.3, z=1.5)
        self.xyz = grid.pos.reshape(3, *grid.shape)
        self.power = 1 / (1 + 10 * ((self.xyz[0] - .3)**2 + (self.xyz[1] - .3)**2))
        self.report = dict(frequency_hz=4000., scan_depth_m=1.5, increment_m=.3, compute_seconds=.1,
                           algorithm='conventional', method='Method <user>', input='/private/recording',
                           frequency_band=dict(fft_bin_indices=[9, 10, 11], fft_frequencies_hz=[3600., 4000., 4400.]))

    def test_exported_positions_and_raster_centers_agree_on_both_axes(self):
        def inspect(layout, *args):
            image = layout.children[1].renderers[0].glyph
            x = image.x + (np.arange(4) + .5) * image.dw / 4
            y = image.y + (np.arange(4) + .5) * image.dh / 4
            np.testing.assert_allclose(x, self.xyz[0, :, 0], atol=1e-14)
            np.testing.assert_allclose(y, self.xyz[1, 0, :], atol=1e-14)
            return file_html(layout, *args)

        with patch('bokeh.embed.file_html', side_effect=inspect):
            saved = offline.save_map(self.output, self.power, self.xyz, self.report)
        np.testing.assert_allclose(saved['grid_spacing_xy_m'], [1/3, .8/3])
        self.assertEqual(len(saved['peaks']), 1)
        self.assertFalse(saved['peaks'][0]['touches_scan_edge'])

    def test_singletons_have_no_spacing_estimate(self):
        result = offline.save_map(self.output, self.power[:1], self.xyz[:, :1], self.report)
        self.assertIsNone(result['grid_spacing_xy_m'][0])
        self.assertTrue(result['peaks'][0]['touches_scan_edge'])

    def test_all_bin_pairs_including_equal_nonadjacent_and_disjoint(self):
        pairs = shared_bins([dict(fft_bin_indices=bins) for bins in [[2, 3], [3, 4], [8], [2, 3]]])
        self.assertEqual(pairs, [dict(bands=[1, 2], shared_count=1, identical=False),
                                 dict(bands=[1, 4], shared_count=2, identical=True),
                                 dict(bands=[2, 4], shared_count=1, identical=False)])

    def test_sweep_has_human_and_machine_paths_without_path_disclosure(self):
        reports = [self.report, dict(self.report, frequency_hz=4010.)]
        summary = offline.save_maps(self.output, [self.power]*2, self.xyz, reports)
        self.assertEqual(json.loads((self.output/'sweep.json').read_text()), summary)
        self.assertEqual(summary['bin_overlap'], [dict(bands=[1, 2], shared_count=3, identical=True)])
        html = (self.output / summary['comparison']).read_text()
        self.assertNotIn('/private/', html)
        self.assertIn('Method &lt;user&gt;', html)
        self.assertIn('identical bins', html)
        self.assertNotIn('<script', html)
        paths = re.findall(r'href="([^"]+)"', html)
        self.assertEqual(len(paths), 7)
        self.assertTrue(all((self.output/file).is_file() for file in paths))
        png = b64decode(re.search(r'base64,([^"]+)', html)[1])
        rgb = np.array(Image.open(BytesIO(png)).convert('RGB'))
        bright = list(bytes.fromhex(Magma256[-1][1:]))
        np.testing.assert_array_equal(rgb[2, 1], bright)
        self.assertFalse((rgb[1, 2] == bright).all())

    def test_failure_leaves_no_partial_sweep_and_mismatched_inputs_fail(self):
        reports = [self.report, dict(self.report, frequency_hz=4010.)]
        with patch('evaluation.offline.write_comparison', side_effect=OSError('disk full')):
            with self.assertRaisesRegex(OSError, 'disk full'):
                offline.save_maps(self.output, [self.power]*2, self.xyz, reports)
        self.assertFalse(list(self.output.parent.iterdir()))
        with self.assertRaisesRegex(ValueError, 'common inputs'):
            offline.save_maps(self.output, [self.power]*2, self.xyz,
                              [self.report, dict(reports[1], input_sha256='other')])
        self.assertFalse(self.output.exists())
        result = offline.save_maps(self.output, [self.power]*2, self.xyz, reports, peak_mode='points')
        self.assertEqual(len(result['bands'][0]['peaks']), 3)
        self.assertEqual(result['peak_mode'], 'points')

    def test_demo_maps_two_known_tones_with_no_local_input_paths(self):
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO
        from scripts.offline_map import main

        command = ['demo', '--output', str(self.output)]
        with redirect_stdout(StringIO()) as result:
            self.assertEqual(main(command), 0)
        summary = json.loads(result.getvalue())
        self.assertEqual(summary['comparison'], 'index.html')
        self.assertEqual(summary['bin_overlap'], [])
        self.assertIn('Synthetic two-tone demo', (self.output / 'index.html').read_text())
        for band, position in zip(summary['bands'], [[-.4, .3, 1.5], [.5, -.3, 1.5]], strict=True):
            metadata = json.loads((self.output / band['directory'] / 'measurements.json').read_text())
            self.assertFalse(Path(metadata['input']).is_absolute())
            self.assertEqual(metadata['expected_position_m'], position)
            np.testing.assert_allclose(band['peaks'][0]['position_m'], position, atol=.05)
        with redirect_stderr(StringIO()) as failure, self.assertRaises(SystemExit) as refused:
            main(command)
        self.assertEqual(refused.exception.code, 2)
        self.assertIn('choose a new directory', failure.getvalue())

    def test_straight_array_mirror_ambiguity_with_one_marker(self):
        import h5py

        root = self.output.parent
        positions = np.linspace(-.25, .25, 16)
        geometry = root / 'array.xml'
        elements = ''.join(f'<pos Name="m{i}" x="{x}" y="0" z="0"/>' for i, x in enumerate(positions))
        geometry.write_text(f'<MicArray>{elements}</MicArray>')
        signal = root / 'source.h5'
        # Opposite signs of the source y coordinate give the same distances.
        distance = np.sqrt((positions - .3)**2 + .5**2 + 1.5**2)
        times = np.arange(8192)[:, None] / 16384
        data = .01 * np.sin(2 * np.pi * 4096 * (times - distance / 343)) / distance
        with h5py.File(signal, 'w') as stream:
            stream.create_dataset('time_data', data=data).attrs['sample_freq'] = 16384.
        powers, xyz, reports = offline.source_maps(
            signal, geometry, frequencies=[4096.], z=1.5, bounds=(-1., 1., -2., 2.),
            increment=.0625, block_size=256)
        grid = powers[0]
        tied = xyz[:, grid == grid.max()]
        self.assertEqual(tied.shape, (3, 2))
        self.assertEqual(tied[1, 0], -tied[1, 1])
        summary = offline.save_maps(self.output, powers, xyz, reports, peaks=1)
        peak, = summary['bands'][0]['peaks']
        self.assertEqual(peak['strongest_regions'], 2)
        self.assertTrue(peak['position_is_representative'])
        self.assertFalse(peak['touches_scan_edge'])
        for name in ('index.html', 'band-01/map.html'):
            self.assertIn('2 disconnected regions tie', (self.output / name).read_text())
