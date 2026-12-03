"""Offline native SAM3 image segmentation in its own Python environment."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', required=True, action='append', type=Path)
    parser.add_argument('--prompt', required=True, action='append')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--max-results', type=int, default=20)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1 or args.max_results < 1:
        parser.error('threshold must be in [0, 1] and max-results must be positive')
    if not all(p.strip() for p in args.prompt):
        parser.error('prompts must not be empty')

    root = Path(os.environ['SPJ_ROOT']).resolve(strict=True)
    output = args.output.resolve()
    if not output.is_relative_to(root):
        parser.error('output must stay inside SPJ_ROOT')
    if output.exists():
        parser.error('output already exists; use a new directory to preserve previous results')
    images = [image.resolve(strict=True) for image in args.image]
    checkpoint = Path(os.environ['SAM3_CHECKPOINT']).resolve(strict=True)
    source = Path(os.environ['SAM3_SOURCE']).resolve(strict=True)
    if not checkpoint.is_relative_to(root) or not source.is_relative_to(root):
        parser.error('checkpoint and native source must stay inside SPJ_ROOT')

    # These are fixed to the user's assigned physical GPU, before importing torch/SAM3.
    assigned = 'GPU-64962ceb-20a3-35f6-dc74-abd57030518d'
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('7', assigned):
        parser.error('this deployment is assigned physical GPU 7 only')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageOps

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one usable CUDA GPU is required; CPU fallback is disabled')
    torch.set_num_threads(8)
    torch.cuda.set_device(0)
    a = torch.arange(1024, device='cuda', dtype=torch.float32)
    torch.testing.assert_close(a * 2, torch.arange(1024, device='cuda') * 2.0)
    torch.cuda.synchronize()
    print('CUDA_OK', torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), flush=True)

    import sam3.model_builder as builder
    from sam3.model.sam3_image_processor import Sam3Processor

    if not Path(builder.__file__).resolve().is_relative_to(source):
        raise RuntimeError('SAM3 was imported from a different source checkout')
    output.mkdir(parents=True)
    loading: dict = {}

    # The native upstream loader uses strict=False. Inspect the same detector mapping
    # and refuse missing image weights. The disabled interactive SAM2 branch has
    # extra convolution weights in the combined native image/video checkpoint.
    def checked_loader(model, path):
        state = torch.load(path, map_location='cpu', weights_only=True)
        if 'model' in state and isinstance(state['model'], dict):
            state = state['model']
        detector = {k.removeprefix('detector.'): v for k, v in state.items() if k.startswith('detector.')}
        if not detector:
            raise RuntimeError('Checkpoint has no native SAM3 detector weights')
        incompatible = model.load_state_dict(detector, strict=False)
        optional_prefix = 'backbone.vision_backbone.sam2_convs.'
        unexpected = list(incompatible.unexpected_keys)
        unused_interactive = [key for key in unexpected if key.startswith(optional_prefix)]
        loading.update(detector_keys=len(detector), missing_keys=list(incompatible.missing_keys),
                       unexpected_keys=[key for key in unexpected if key not in unused_interactive],
                       unused_interactive_keys=unused_interactive)
        if loading['missing_keys'] or loading['unexpected_keys']:
            raise RuntimeError('Native checkpoint mismatch: ' + json.dumps(loading))

    start = time.perf_counter()
    previous = builder._load_checkpoint
    try:
        builder._load_checkpoint = checked_loader
        model = builder.build_sam3_image_model(
            checkpoint_path=str(checkpoint),
            bpe_path=str(source / 'sam3/assets/bpe_simple_vocab_16e6.txt.gz'),
            device='cuda', eval_mode=True, load_from_HF=False, compile=False,
            enable_inst_interactivity=False,
        )
    finally:
        builder._load_checkpoint = previous
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - start
    print('MODEL_LOADED', json.dumps(loading), 'seconds', round(load_seconds, 3), flush=True)
    processor = Sam3Processor(model, device='cuda', confidence_threshold=args.threshold)
    report = {
        'backend': 'native-sam3', 'python': sys.executable, 'torch': torch.__version__,
        'torch_cuda': torch.version.cuda, 'source': str(source), 'checkpoint': str(checkpoint),
        'gpu': assigned, 'gpu_name': torch.cuda.get_device_name(0), 'precision': 'bfloat16 autocast',
        'checkpoint_loading': loading, 'load_seconds': load_seconds,
        'threshold': args.threshold, 'results': [],
    }
    palette = [(230, 70, 50), (40, 170, 230), (70, 210, 80), (230, 170, 30), (180, 60, 220)]
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for image_index, path in enumerate(images):
            image = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
            width, height = image.size
            start = time.perf_counter()
            state = processor.set_image(image)
            torch.cuda.synchronize()
            image_seconds = time.perf_counter() - start
            for prompt_index, prompt in enumerate(args.prompt):
                destination = output / f'image_{image_index:03d}_prompt_{prompt_index:03d}'
                destination.mkdir()
                processor.reset_all_prompts(state)
                start = time.perf_counter()
                state = processor.set_text_prompt(prompt=prompt, state=state)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                masks = state['masks'].detach().cpu().numpy().reshape(-1, height, width).astype(bool)
                boxes = state['boxes'].float().detach().cpu().numpy().reshape(-1, 4)
                scores = state['scores'].float().detach().cpu().numpy().reshape(-1)
                if not np.isfinite(scores).all() or not np.isfinite(boxes).all():
                    raise RuntimeError('Nonfinite segmentation output')
                order = np.argsort(-scores)[:args.max_results]
                masks, boxes, scores = masks[order], boxes[order], scores[order]
                overlay = np.asarray(image).astype(np.float32).copy()
                detections = []
                union = np.zeros((height, width), dtype=bool)
                for i, (mask, box, score) in enumerate(zip(masks, boxes, scores, strict=True)):
                    union |= mask
                    color = np.asarray(palette[i % len(palette)])
                    overlay[mask] = overlay[mask] * 0.5 + color * 0.5
                    mask_path = destination / f'mask_{i:03d}.png'
                    Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
                    detections.append({'score': float(score), 'box_xyxy_pixels': box.tolist(),
                                       'mask_pixels': int(mask.sum()), 'mask': str(mask_path)})
                visual = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))
                draw = ImageDraw.Draw(visual)
                for i, detection in enumerate(detections):
                    box = detection['box_xyxy_pixels']
                    draw.rectangle(box, outline=palette[i % len(palette)], width=2)
                    draw.text((max(0, box[0]), max(0, box[1] - 14)),
                              f'{i}: {detection["score"]:.3f}', fill=palette[i % len(palette)])
                visual.save(destination / 'overlay.png')
                Image.fromarray(union.astype(np.uint8) * 255).save(destination / 'union.png')
                np.savez_compressed(destination / 'masks.npz', masks=masks, boxes=boxes, scores=scores)
                entry = {'image': str(path), 'prompt': prompt, 'width': width, 'height': height,
                         'count': len(detections), 'image_encode_seconds': image_seconds,
                         'prompt_seconds': seconds, 'detections': detections,
                         'overlay': str(destination / 'overlay.png'), 'union': str(destination / 'union.png')}
                (destination / 'result.json').write_text(json.dumps(entry, indent=2) + '\n')
                report['results'].append(entry)
                print('SEGMENTED', prompt, len(detections), 'seconds', round(seconds, 3), flush=True)
    report['peak_gpu_memory_bytes'] = torch.cuda.max_memory_allocated()
    report['status'] = 'completed'
    (output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    print('RESULT', str(output / 'result.json'), flush=True)


if __name__ == '__main__':
    main()
