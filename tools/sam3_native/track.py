"""Track text-selected objects through a video with native SAM3 on GPU 7."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', required=True, type=Path)
    parser.add_argument('--prompt', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--sample-fps', type=float, default=5.0)
    parser.add_argument('--start', type=float, default=0.0)
    parser.add_argument('--duration', type=float)
    parser.add_argument('--max-frames', type=int, default=600)
    parser.add_argument('--max-width', type=int, default=960)
    parser.add_argument('--threshold', type=float, default=0.5)
    args = parser.parse_args()
    if (not all(math.isfinite(x) for x in [args.sample_fps, args.start, args.threshold,
                                                   *([] if args.duration is None else [args.duration])])
            or args.sample_fps <= 0 or args.start < 0 or args.max_frames < 2 or args.max_width < 64
            or not 0 <= args.threshold <= 1 or not args.prompt.strip()
            or (args.duration is not None and args.duration <= 0)):
        parser.error('invalid sampling, size, duration, threshold, or prompt')
    root = Path(os.environ['SPJ_ROOT']).resolve(strict=True)
    output = args.output.resolve()
    if not output.is_relative_to(root):
        parser.error('output must stay inside SPJ_ROOT')
    if output.exists():
        parser.error('output already exists; choose a new directory')
    video = args.video.resolve(strict=True)
    checkpoint = Path(os.environ['SAM3_CHECKPOINT']).resolve(strict=True)
    source = Path(os.environ['SAM3_SOURCE']).resolve(strict=True)
    if not source.is_relative_to(root) or not checkpoint.is_relative_to(root):
        parser.error('source and checkpoint must stay inside SPJ_ROOT')
    assigned = 'GPU-64962ceb-20a3-35f6-dc74-abd57030518d'
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('7', assigned):
        parser.error('only assigned physical GPU 7 is supported')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import cv2
    import numpy as np
    import torch
    from PIL import Image, ImageDraw

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('one usable CUDA GPU required; no CPU fallback')
    torch.set_num_threads(8)
    torch.cuda.set_device(0)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f'Cannot open video: {video}')
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    count_hint = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not np.isfinite(fps) or fps <= 0:
        capture.release()
        raise RuntimeError('Video has no valid frame rate')
    output.mkdir(parents=True)
    frame_dir, mask_dir, overlay_dir = (output / name for name in ['frames', 'masks', 'overlays'])
    for folder in (frame_dir, mask_dir, overlay_dir):
        folder.mkdir()
    frame_map = []
    next_time = args.start
    decoded = 0
    width = height = None
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            source_time = decoded / fps
            source_index = decoded
            decoded += 1
            if source_time + 1e-8 < args.start:
                continue
            if args.duration is not None and source_time >= args.start + args.duration - 1e-8:
                break
            if source_time + 1e-8 < next_time:
                continue
            if len(frame_map) >= args.max_frames:
                raise RuntimeError('Frame budget exceeded; lower --sample-fps or set --duration. No silent truncation.')
            original_height, original_width = frame.shape[:2]
            scale = min(1.0, args.max_width / original_width)
            new_size = (max(2, int(original_width * scale) // 2 * 2),
                        max(2, int(original_height * scale) // 2 * 2))
            if width is None:
                width, height = new_size
            elif (width, height) != new_size:
                raise RuntimeError('Variable frame sizes are unsupported')
            if frame.shape[1::-1] != new_size:
                frame = cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)
            path = frame_dir / f'{len(frame_map):06d}.jpg'
            if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise RuntimeError('Cannot write extracted frame')
            frame_map.append({'frame_index': len(frame_map), 'source_frame_index': source_index,
                              'source_time_seconds': source_time,
                              'elapsed_seconds': source_time - args.start, 'image': str(path)})
            next_time += 1.0 / min(args.sample_fps, fps)
    finally:
        capture.release()
    if len(frame_map) < 2:
        raise RuntimeError('Need at least two sampled frames')
    effective_fps = min(args.sample_fps, fps)
    (output / 'frame-map.json').write_text(json.dumps(frame_map, indent=2) + '\n')
    print('VIDEO_SAMPLED', len(frame_map), width, height, 'fps', effective_fps, flush=True)

    from sam3.model.sam3_video_predictor import Sam3VideoPredictor
    start = time.perf_counter()
    # A concrete local checkpoint disables the upstream download branch. Strict
    # loading covers both detector and tracker rather than accepting partial weights.
    predictor = Sam3VideoPredictor(checkpoint_path=str(checkpoint),
                                  bpe_path=str(source / 'sam3/assets/bpe_simple_vocab_16e6.txt.gz'),
                                  strict_state_dict_loading=True, async_loading_frames=False,
                                  video_loader_type='cv2', compile=False)
    torch.cuda.synchronize()
    loading_seconds = time.perf_counter() - start
    print('VIDEO_MODEL_LOADED_STRICT', round(loading_seconds, 3), flush=True)
    session = None
    writer = cv2.VideoWriter(str(output / 'overlay.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                             effective_fps, (width, height))
    if not writer.isOpened():
        predictor.shutdown()
        raise RuntimeError('Video encoder could not open overlay.mp4')
    rows, records, thumbnails = [], [], []
    colors = [(230, 70, 50), (40, 170, 230), (70, 210, 80), (230, 170, 30), (180, 60, 220)]
    inference_start = time.perf_counter()
    try:
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            session = predictor.handle_request({'type': 'start_session', 'resource_path': str(frame_dir),
                                               'offload_video_to_cpu': True})['session_id']
            seed = predictor.handle_request({'type': 'add_prompt', 'session_id': session,
                                             'frame_index': 0, 'text': args.prompt,
                                             'output_prob_thresh': args.threshold})
            print('VIDEO_SEED_IDS', np.asarray(seed['outputs']['out_obj_ids']).tolist(), flush=True)
            stream = predictor.handle_stream_request({'type': 'propagate_in_video', 'session_id': session,
                                                       'propagation_direction': 'forward', 'start_frame_index': 0,
                                                       'output_prob_thresh': args.threshold,
                                                       'evict_cached_frame_outputs': True})
            for response in stream:
                index = int(response['frame_index'])
                if index != len(records) or not 0 <= index < len(frame_map):
                    raise RuntimeError(f'Unexpected frame order: {index}, expected {len(records)}')
                data = response['outputs']
                ids = np.asarray(data['out_obj_ids'], dtype=np.int64).reshape(-1)
                masks = np.asarray(data['out_binary_masks'], dtype=bool).reshape(-1, height, width)
                scores = np.asarray(data['out_probs'], dtype=np.float32).reshape(-1)
                if len(ids) != len(set(ids.tolist())) or not len(ids) == len(masks) == len(scores):
                    raise RuntimeError('Invalid native tracking output lengths or duplicate IDs')
                if not np.isfinite(scores).all():
                    raise RuntimeError('Nonfinite object probabilities')
                rgb = np.asarray(Image.open(frame_map[index]['image']).convert('RGB')).copy()
                overlay = rgb.astype(np.float32)
                objects = []
                for obj_id, mask, score in zip(ids, masks, scores, strict=True):
                    obj_id = int(obj_id)
                    ys, xs = np.nonzero(mask)
                    if not len(xs):
                        continue
                    color = np.array(colors[obj_id % len(colors)])
                    overlay[mask] = 0.5 * overlay[mask] + 0.5 * color
                    box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                    center = [float(xs.mean()), float(ys.mean())]
                    row = {'frame_index': index, 'source_frame_index': frame_map[index]['source_frame_index'],
                           'time_seconds': frame_map[index]['source_time_seconds'], 'object_id': obj_id,
                           'score': float(score), 'center_x': center[0], 'center_y': center[1],
                           'area_pixels': int(mask.sum()), 'x0': box[0], 'y0': box[1], 'x1': box[2], 'y1': box[3]}
                    rows.append(row)
                    objects.append({'object_id': obj_id, 'score': float(score), 'box_xyxy_pixels': box,
                                    'centroid_pixels': center, 'area_pixels': int(mask.sum())})
                display = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))
                draw = ImageDraw.Draw(display)
                for obj in objects:
                    color = colors[obj['object_id'] % len(colors)]
                    box = obj['box_xyxy_pixels']
                    draw.rectangle(box, outline=color, width=2)
                    draw.text((max(0, box[0]), max(0, box[1] - 14)),
                              f'ID {obj["object_id"]} {obj["score"]:.2f}', fill=color)
                draw.text((8, 8), f'{args.prompt} | t={frame_map[index]["source_time_seconds"]:.2f}s', fill='white')
                mask_path = mask_dir / f'{index:06d}.npz'
                np.savez_compressed(mask_path, object_ids=ids, masks=masks, scores=scores)
                path = overlay_dir / f'{index:06d}.png'
                display.save(path)
                writer.write(cv2.cvtColor(np.asarray(display), cv2.COLOR_RGB2BGR))
                record = {**frame_map[index], 'objects': objects, 'mask_archive': str(mask_path), 'overlay': str(path)}
                records.append(record)
                if index in set(np.linspace(0, len(frame_map) - 1, min(8, len(frame_map))).astype(int)):
                    thumbnails.append(display.copy())
                print('TRACK_FRAME', index, 'ids', ids.tolist(), flush=True)
            torch.cuda.synchronize()
    finally:
        writer.release()
        if session is not None:
            predictor.handle_request({'type': 'close_session', 'session_id': session})
        predictor.shutdown()
    if len(records) != len(frame_map):
        raise RuntimeError('Tracking did not return every sampled frame')
    check = cv2.VideoCapture(str(output / 'overlay.mp4'))
    decoded_output = 0
    while True:
        ok, frame = check.read()
        if not ok:
            break
        decoded_output += 1
    check.release()
    if decoded_output != len(records):
        raise RuntimeError(f'Encoded video has {decoded_output} frames; expected {len(records)}')
    with (output / 'trajectories.csv').open('w', newline='') as file:
        fields = ['frame_index', 'source_frame_index', 'time_seconds', 'object_id', 'score',
                  'center_x', 'center_y', 'area_pixels', 'x0', 'y0', 'x1', 'y1']
        writer_csv = csv.DictWriter(file, fieldnames=fields)
        writer_csv.writeheader()
        writer_csv.writerows(rows)
    sheet = Image.new('RGB', (width * min(4, len(thumbnails)), height * ((len(thumbnails) + 3) // 4)), 'black')
    for index, thumb in enumerate(thumbnails):
        sheet.paste(thumb, ((index % 4) * width, (index // 4) * height))
    sheet.save(output / 'contact-sheet.jpg')
    tracks = []
    for obj_id in sorted({row['object_id'] for row in rows}):
        sightings = [row for row in rows if row['object_id'] == obj_id]
        tracks.append({'object_id': obj_id, 'observed_frames': len(sightings),
                       'first_time_seconds': sightings[0]['time_seconds'],
                       'last_time_seconds': sightings[-1]['time_seconds'],
                       'missing_frame_indices': [i for i in range(sightings[0]['frame_index'], sightings[-1]['frame_index'] + 1)
                                                 if i not in {r['frame_index'] for r in sightings}]})
    report = {'status': 'completed', 'backend': 'native-sam3-video', 'video': str(video),
              'prompt': args.prompt, 'gpu': assigned, 'python': sys.executable,
              'torch': torch.__version__, 'checkpoint': str(checkpoint), 'strict_checkpoint_loading': True,
              'source_fps': fps, 'source_frame_count_hint': count_hint, 'sample_fps': effective_fps,
              'timestamp_basis': 'source frame index / reported FPS; variable-frame-rate timing is not exact',
              'start_seconds': args.start, 'requested_duration_seconds': args.duration,
              'width': width, 'height': height, 'processed_frames': len(records), 'tracks': tracks,
              'load_seconds': loading_seconds, 'tracking_seconds': time.perf_counter() - inference_start,
              'peak_gpu_memory_bytes': torch.cuda.max_memory_allocated(), 'frames': records,
              'overlay_video': str(output / 'overlay.mp4'), 'trajectories': str(output / 'trajectories.csv'),
              'limitations': 'IDs and masks are model estimates; no 3D reconstruction or ground-truth accuracy implied.'}
    (output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    print('VIDEO_TRACKING_COMPLETE', len(records), 'tracks', len(tracks), str(output / 'result.json'), flush=True)


if __name__ == '__main__':
    main()
