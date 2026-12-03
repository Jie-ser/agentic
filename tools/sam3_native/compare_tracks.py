"""Compare two tracked videos on their original time axes and calibrated image planes."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True, help='reference track result.json')
    parser.add_argument('--simulation', type=Path, required=True, help='simulation track result.json')
    parser.add_argument('--reference-id', type=int, required=True)
    parser.add_argument('--simulation-id', type=int, required=True)
    parser.add_argument('--simulation-time-offset', type=float, default=0.0,
                        help='seconds added to simulation source timestamps; no automatic time warping')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.simulation_time_offset):
        parser.error('simulation time offset must be finite')
    root = Path(os.environ['SPJ_ROOT']).resolve(strict=True)
    output = args.output.resolve()
    if not output.is_relative_to(root):
        parser.error('output must stay inside SPJ_ROOT')
    if output.exists():
        parser.error('output already exists; choose a new directory')
    import numpy as np
    from PIL import Image, ImageDraw

    reference = json.loads(args.reference.resolve(strict=True).read_text())
    simulation = json.loads(args.simulation.resolve(strict=True).read_text())
    for document in (reference, simulation):
        if document.get('backend') != 'native-sam3-video' or document.get('status') != 'completed':
            raise ValueError('Both inputs must be completed native SAM3 video results')
        if not document['frames']:
            raise ValueError('Tracking result is empty')
    width, height = reference['width'], reference['height']
    if abs((simulation['width'] / simulation['height']) / (width / height) - 1) > 0.02:
        raise ValueError('Camera image aspect ratios differ by more than 2%; calibrate before comparison')
    tolerance = 0.5 / min(reference['sample_fps'], simulation['sample_fps']) + 1e-6
    sim_times = np.array([f['source_time_seconds'] + args.simulation_time_offset for f in simulation['frames']])
    if not np.all(np.diff(sim_times) > 0):
        raise ValueError('Simulation times must be strictly increasing')
    output.mkdir(parents=True)
    rows, images = [], []

    def get_mask(frame, object_id):
        archive = Path(frame['mask_archive']).resolve(strict=True)
        if not archive.is_relative_to(root):
            raise ValueError('Mask archive must stay inside SPJ_ROOT')
        with np.load(archive, allow_pickle=False) as data:
            matches = np.flatnonzero(data['object_ids'] == object_id)
            if len(matches) > 1:
                raise ValueError('Duplicate object IDs in mask archive')
            return data['masks'][matches[0]].astype(bool) if len(matches) else None

    for frame in reference['frames']:
        time = frame['source_time_seconds']
        index = int(np.argmin(np.abs(sim_times - time)))
        distance = abs(float(sim_times[index]) - time)
        row = {'reference_frame': frame['frame_index'], 'reference_time_seconds': time,
               'simulation_frame': index, 'simulation_time_seconds': float(sim_times[index]),
               'time_difference_seconds': distance, 'status': 'unmatched_time',
               'mask_iou': '', 'centroid_error_normalized': '', 'area_ratio_simulation_reference': ''}
        if distance <= tolerance:
            other = simulation['frames'][index]
            first = get_mask(frame, args.reference_id)
            second = get_mask(other, args.simulation_id)
            if first is None or second is None:
                row['status'] = 'missing_both' if first is None and second is None else (
                    'missing_reference' if first is None else 'missing_simulation')
            else:
                if second.shape != (height, width):
                    second = np.asarray(Image.fromarray(second).resize((width, height), Image.Resampling.NEAREST)).astype(bool)
                if first.shape != (height, width):
                    raise ValueError('Reference mask dimensions differ from metadata')
                union = np.logical_or(first, second).sum()
                if union == 0 or not first.any() or not second.any():
                    row['status'] = 'empty_mask'
                else:
                    first_center = np.array(np.nonzero(first)).mean(axis=1) / [height, width]
                    second_center = np.array(np.nonzero(second)).mean(axis=1) / [height, width]
                    row.update(status='compared', mask_iou=float(np.logical_and(first, second).sum() / union),
                               centroid_error_normalized=float(np.linalg.norm(first_center - second_center)),
                               area_ratio_simulation_reference=float(second.sum() / first.sum()))
                    if len(images) < 8:
                        left = Image.open(frame['image']).convert('RGB').resize((width, height))
                        right = Image.open(other['image']).convert('RGB').resize((width, height))
                        for image, mask in [(left, first), (right, second)]:
                            array = np.asarray(image).astype(float)
                            array[mask] = array[mask] * 0.5 + np.array([230, 70, 50]) * 0.5
                            image.paste(Image.fromarray(array.astype(np.uint8)))
                        pair = Image.new('RGB', (width * 2, height + 28), 'white')
                        pair.paste(left, (0, 28))
                        pair.paste(right, (width, 28))
                        ImageDraw.Draw(pair).text((8, 6), f'Reference / Simulation  t={time:.3f}s  IoU={row["mask_iou"]:.3f}', fill='black')
                        images.append(pair)
        rows.append(row)
    compared = [row for row in rows if row['status'] == 'compared']
    with (output / 'frame-metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if images:
        sheet = Image.new('RGB', (width * 2, (height + 28) * len(images)), 'white')
        for i, pair in enumerate(images):
            sheet.paste(pair, (0, i * (height + 28)))
        sheet.save(output / 'comparison.jpg')
    result = {'reference': str(args.reference), 'simulation': str(args.simulation),
              'reference_id': args.reference_id, 'simulation_id': args.simulation_id,
              'simulation_time_offset': args.simulation_time_offset, 'time_tolerance_seconds': tolerance,
              'reference_frames': len(rows), 'compared_frames': len(compared),
              'missing_or_unmatched_frames': len(rows) - len(compared),
              'mean_mask_iou': float(np.mean([r['mask_iou'] for r in compared])) if compared else None,
              'mean_centroid_error_normalized': float(np.mean([r['centroid_error_normalized'] for r in compared])) if compared else None,
              'status_counts': {status: sum(row['status'] == status for row in rows) for status in sorted({r['status'] for r in rows})},
              'limitations': '2D SAM3 mask agreement only; requires calibrated corresponding cameras. Missing frames excluded from mean and reported separately. No inferred 3D accuracy or automatic time warping.'}
    (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
