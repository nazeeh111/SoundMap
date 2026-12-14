"""Plain, offline band comparisons built from the same arrays as the NPZ exports."""

from base64 import b64encode
from io import BytesIO
from pathlib import Path

import numpy as np


def sampling(coordinates):
    """Actual center-to-center steps, separate from the requested increment."""
    axes = coordinates[0, :, 0], coordinates[1, 0, :]
    return [float((a[-1] - a[0]) / (len(a) - 1)) if len(a) > 1 and a[-1] > a[0] else None
            for a in axes]


def shared_bins(bands):
    """Return each overlapping pair once, in sweep order (including non-neighbors)."""
    bins = [set(band['fft_bin_indices']) for band in bands]
    pairs = []
    for i, first in enumerate(bins):
        for j in range(i + 1, len(bins)):
            shared = first & bins[j]
            if shared:
                pairs.append(dict(bands=[i + 1, j + 1], shared_count=len(shared),
                                  identical=first == bins[j]))
    return pairs


def _preview(power):
    # x increases to the right, y upwards. PNG rows start at the top.
    from bokeh.palettes import Magma256
    from PIL import Image

    db = 10 * np.log10(np.maximum(power / power.max(), 1e-12))
    colors = np.minimum(255, 256 * np.clip((db + 20) / 20, 0, 1)).astype('uint8')
    image = Image.fromarray(colors.T[::-1])
    image.putpalette(bytes.fromhex(''.join(color[1:] for color in Magma256)))
    buffer = BytesIO()
    image.save(buffer, 'PNG')
    return b64encode(buffer.getvalue()).decode('ascii')


def write_comparison(stage, powers, coordinates, reports, summary):
    from jinja2 import Environment

    report = reports[0]
    nx, ny = powers[0].shape
    dx, dy = sampling(coordinates)
    width = nx * (dx or report['increment_m'])
    height = ny * (dy or report['increment_m'])
    maps = []
    for number, (power, band) in enumerate(zip(powers, summary['bands']), 1):
        i, j = np.unravel_index(np.argmax(power), power.shape)
        maps.append(dict(band, number=number, image=_preview(power),
                         left=100 * (i + .5) / nx, top=100 * (1 - (j + .5) / ny)))
    template = Path(__file__).with_name('comparison.html').read_text(encoding='utf-8')
    html = Environment(autoescape=True).from_string(template).render(
        maps=maps, summary=summary, report=report, nx=nx, ny=ny, dx=dx, dy=dy,
        aspect=width / height, x=coordinates[0, :, 0], y=coordinates[1, 0, :])
    (stage / 'index.html').write_text(html, encoding='utf-8')
