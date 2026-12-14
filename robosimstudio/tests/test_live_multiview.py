# SPDX-License-Identifier: Apache-2.0
"""Simulation-clock recording and saved-file playback, without a GPU."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from robosimstudio_real2sim_agent.multiview import (
    MultiViewRecorder, frames_due, playback_html, recordings, video_path,
)

TIER = 'fast'


class TestMultiView(unittest.TestCase):
    def test_twenty_seconds_has_no_extra_endpoint(self):
        self.assertEqual(frames_due(1000, 50, 10), 200)
        self.assertEqual(frames_due(1000, 50, 25), 500)
        # Non-divisible rates keep simulation duration to one video frame.
        self.assertEqual(frames_due(1000, 50, 24), 480)
        self.assertEqual(frames_due(0, 50, 10), 0)

    def test_same_states_all_cameras_and_partial_cleanup(self):
        class Writer:
            def __init__(self, path, **kwargs):
                self.path, self.frames, self.closed = path, [], False
            def append(self, frame):
                self.frames.append(frame.copy())
            def close(self):
                self.closed = True
                self.path.write_bytes(b'test-video')
        with tempfile.TemporaryDirectory() as folder:
            sim = SimpleNamespace(
                request=SimpleNamespace(physics=SimpleNamespace(control_hz=50)),
                cameras=[SimpleNamespace(name='high', background=''), SimpleNamespace(name='wrist', background='')],
                last_post_step_hooks=[], sync=lambda: None, value=0,
            )
            class Renderer:
                warms_up = False
                def render(self, state):
                    return {c.name: {'rgb': np.full((2, 2, 3), sim.value, dtype=np.uint8)} for c in sim.cameras}
                def close(self): pass
            sim.state = None
            sim.platform = SimpleNamespace(renderer_for=lambda _: ('gl', ''))
            sim.make_renderer = lambda *args, **kwargs: Renderer()
            host = SimpleNamespace(sim=sim, run_dir=folder, scene_id='scene-hash')
            with patch('robosimstudio.core.render.video.VideoWriter', Writer):
                recorder = MultiViewRecorder(host, 'fold', 10)
                for step in range(1, 101):
                    sim.value = step
                    recorder.capture(sim)
                result = recorder.finish('stopped: reset')
            self.assertEqual(result['video_seconds'], 2)
            self.assertEqual(result['frames'], 20)
            self.assertEqual(result['status'], 'partial')
            self.assertFalse(sim.last_post_step_hooks)
            a, b = recorder.writers.values()
            self.assertTrue(a.closed and b.closed)
            self.assertEqual([int(f[0, 0, 0]) for f in a.frames], list(range(5, 101, 5)))
            for left, right in zip(a.frames, b.frames):
                np.testing.assert_array_equal(left, right)
            self.assertIn(recorder.name, recordings(folder))
            path = video_path(folder, recorder.name, 'high')
            self.assertIn('data:video/mp4;base64,', playback_html(path, '<unsafe>'))
            self.assertIn('&lt;unsafe&gt;', playback_html(path, '<unsafe>'))
            self.assertIsNone(recorder.finish('finished'))

    def test_manifest_cannot_escape_recordings(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'outside.mp4').write_bytes(b'private')
            take = root/'recordings'/'take'; take.mkdir(parents=True)
            (take/'manifest.json').write_text(json.dumps({'frames': 1, 'cameras': {'high': '../../outside.mp4'}}))
            with self.assertRaises(ValueError):
                video_path(root, 'take', 'high')


if __name__ == '__main__':
    unittest.main()
