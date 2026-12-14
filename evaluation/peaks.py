"""Separate grid maxima from other strong samples on the same lobe."""

import numpy as np
from scipy.ndimage import label, maximum_filter


def _maxima(power):
    # Neighboring candidates must have equal power. A candidate component
    # bordering an equal non-candidate is a shoulder connected to a higher cell.
    neighbors = np.ones((3, 3), dtype=bool)
    neighbors[1, 1] = False
    outside_peak = maximum_filter(power, footprint=neighbors, mode='constant', cval=0)
    candidates = (power > 0) & (power >= outside_peak)
    # Continuous maps usually have isolated maxima, so avoid component labeling.
    if not np.any(candidates & (power == outside_peak)):
        first = np.flatnonzero(candidates)
        i, j = np.unravel_index(first, power.shape)
        edge = (i == 0) | (j == 0) | (i == power.shape[0] - 1) | (j == power.shape[1] - 1)
        return first, np.ones_like(first), edge
    labels, count = label(candidates, structure=np.ones((3, 3)))
    outside = maximum_filter(np.where(candidates, -np.inf, power), size=3)
    rejected = np.zeros(count + 1, dtype=bool)
    rejected[labels[candidates & (outside == power)]] = True
    rejected[0] = True
    ids, first, sizes = np.unique(labels, return_index=True, return_counts=True)
    keep = ~rejected[ids]
    edge = np.zeros(count + 1, dtype=bool)
    edge[labels[[0, -1], :]] = True
    edge[labels[:, [0, -1]]] = True
    return first[keep], sizes[keep], edge[ids[keep]]


def select_peaks(power, coordinates, limit, separation, mode):
    """Rank positive local maxima or reproduce the old separated-sample rule."""
    if mode == 'local':
        indices, sizes, edges = _maxima(power)
    elif mode == 'points':
        indices = np.flatnonzero(power > 0)
    else:
        raise ValueError('Peak mode must be local or points')
    values = power.ravel()[indices].astype(float)
    positions = coordinates.reshape(3, -1)[:, indices]
    found = []
    maximum = values.max()
    # Count exact ties on the unsuppressed grid. A straight microphone
    # array, for example, cannot distinguish a source from its reflection.
    tied = values == maximum
    if mode == 'local':
        regions = int(tied.sum())
        cells = int(sizes[tied].sum())
    else:
        cells = int(tied.sum())
        regions = label(power == maximum, structure=np.ones((3, 3)))[1] if cells > 1 else 1
    while len(found) < limit:
        i = int(values.argmax())
        value = values[i]
        if value <= 0:
            break
        xyz = positions[:, i]
        entry = dict(position_m=xyz.tolist(), power=float(value),
                     level_relative_to_map_peak_db=float(10 * (np.log10(value) - np.log10(maximum))))
        if value == maximum:
            entry.update(strongest_regions=regions, strongest_cells=cells,
                         position_is_representative=cells > 1)
        if mode == 'local':
            entry.update(plateau_cells=int(sizes[i]), touches_scan_edge=bool(edges[i]))
        found.append(entry)
        distance = np.linalg.norm(positions[:2] - xyz[:2, None], axis=0)
        values[distance < separation] = -np.inf
    return found
