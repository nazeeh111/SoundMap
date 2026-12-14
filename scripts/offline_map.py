"""Map a multichannel HDF5 or integer PCM WAV recording without microphones, camera or weights."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import wave
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _arguments(argv):
    demo = argv[:1] == ['demo']
    parser = argparse.ArgumentParser(
        prog='soundmap-offline demo' if demo else None,
        description='Map two synthetic tones at known positions.' if demo else __doc__,
        epilog=None if demo else 'No recording? Run soundmap-offline demo --output first-sweep')
    parser.add_argument('--output', required=True, type=Path, help='New result directory')
    parser.add_argument('--method', choices=['conventional', 'clean-sc'], default='conventional',
                        help='Conventional beamforming (default) or CLEAN-SC deconvolution')
    if demo:
        return parser, parser.parse_args(argv[1:]), demo
    parser.add_argument('--input', required=True, type=Path, help='Acoular HDF5 or interleaved integer PCM .wav')
    parser.add_argument('--geometry', required=True, type=Path, help='XML positions in recorded channel order, metres')
    parser.add_argument('--calibration', type=Path, help='XML channel factors in the same order')
    parser.add_argument('--invalid-channels', type=int, nargs='*', default=[],
                        help='Zero-based bad channels, removed from data, geometry and calibration together')
    parser.add_argument('--start', type=int, default=0, help='First frame included (default 0)')
    parser.add_argument('--stop', type=int, help='First frame excluded (default end of file)')
    bands = parser.add_mutually_exclusive_group(required=True)
    bands.add_argument('--frequency', type=float, help='One center frequency in Hz')
    bands.add_argument('--frequencies', type=float, nargs='+',
                       help='1..32 distinct band centers in Hz with an offline comparison at index.html')
    parser.add_argument('--z', required=True, type=float, help='Known scan-plane depth in metres')
    parser.add_argument('--bounds', nargs=4, type=float, default=(-1.5, 1.5, -1.5, 1.5),
                        metavar=('XMIN', 'XMAX', 'YMIN', 'YMAX'), help='Scan bounds in geometry XML metres')
    parser.add_argument('--increment', type=float, default=0.05, help='Requested grid spacing in metres (default 0.05)')
    parser.add_argument('--speed', type=float, default=343.0, help='Sound speed in m/s (default 343)')
    parser.add_argument('--block-size', type=int, default=1024, help='FFT power of two from 128 to 4096 (default 1024)')
    parser.add_argument('--peaks', type=int, default=3, help='Maximum markers per band (1..20, default 3)')
    parser.add_argument('--peak-mode', choices=['local', 'points'], default='local',
                        help='Local maxima (default), or separated grid points to reproduce earlier rankings')
    parser.add_argument('--peak-separation', type=float, default=0.2,
                        help='Minimum distance between markers in metres (default 0.2)')
    return parser, parser.parse_args(argv), demo


def _demo(method):
    """Generate delayed spherical tones independently of the Acoular solver."""
    import acoular as ac
    import numpy as np
    from evaluation.offline import source_maps

    geometry = Path(ac.__file__).parent / 'xml/minidsp_uma-16_mirrored.xml'
    positions = np.array([[float(p.attrib[a]) for a in 'xyz'] for p in ET.parse(geometry).findall('.//pos')])
    sources = {3072: [-.4, .3, 1.5], 5120: [.5, -.3, 1.5]}
    t = np.arange(8192)[:, None] / 16384
    signal = np.zeros((len(t), len(positions)))
    for frequency, source in sources.items():
        distance = np.linalg.norm(positions - source, axis=1)
        signal += .3 * np.sin(2 * np.pi * frequency * (t - distance / 343)) / distance
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'tones.wav'
        with wave.open(str(path), 'wb') as output:
            output.setparams((len(positions), 2, 16384, 0, 'NONE', ''))
            output.writeframes(np.rint(signal * 32768).astype('<i2').tobytes())
        powers, coordinates, reports = source_maps(
            path, geometry, method=method, frequencies=sources, z=1.5,
            bounds=(-.8, .8, -.7, .7), increment=.05, block_size=256)
    for report in reports:
        report.update(demo='Synthetic two-tone demo. Positions are specified by the generator.',
                      input='tones.wav', geometry=geometry.name, expected_position_m=sources[report['frequency_hz']])
    return powers, coordinates, reports


def main(argv=None):
    parser, args, demo = _arguments(sys.argv[1:] if argv is None else argv)
    try:
        if os.path.lexists(args.output):
            raise FileExistsError(f'Output already exists, choose a new directory: {args.output}')
        from evaluation.offline import source_maps, save_map, save_maps

        if demo:
            powers, coordinates, reports = _demo(args.method)
            marker_options = dict(peaks=1)
        else:
            powers, coordinates, reports = source_maps(
                args.input, args.geometry, calibration=args.calibration,
                frequencies=args.frequencies or [args.frequency], z=args.z, bounds=args.bounds,
                increment=args.increment, speed=args.speed, block_size=args.block_size,
                invalid_channels=args.invalid_channels, start=args.start, stop=args.stop, method=args.method)
            marker_options = dict(peaks=args.peaks, separation=args.peak_separation, peak_mode=args.peak_mode)
        if demo or args.frequencies is not None:
            report = save_maps(args.output, powers, coordinates, reports, **marker_options)
            result = {k: report[k] for k in ('comparison', 'bands', 'bin_overlap')}
            if demo:
                result['demo'] = report['demo']
        else:
            report = save_map(args.output, powers[0], coordinates, reports[0], **marker_options)
            result = {'peaks': report['peaks']}
    except (ValueError, OSError, KeyError, ET.ParseError) as error:
        parser.exit(2, f'SoundMap: {error}\n')
    print(json.dumps(dict(output=str(args.output), algorithm=args.method, **result,
                          compute_seconds=report['compute_seconds'])))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
