# SPDX-License-Identifier: Apache-2.0
"""A single simulation run recorded through every camera, with offline playback."""
from __future__ import annotations

import base64
import html
import json
import math
import time
import uuid
from pathlib import Path


def frames_due(steps: int, hz: float, fps: int) -> int:
    """Completed frame intervals on the simulation clock (no extra endpoint frame)."""
    return math.floor(steps * fps / hz + 1e-9)


def recordings(run_dir):
    root = Path(run_dir) / 'recordings'
    found = {}
    for path in sorted(root.glob('*/manifest.json'), reverse=True):
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
            if data.get('frames', 0) > 0:
                found[path.parent.name] = data
        except (OSError, ValueError):
            continue
    return found


def video_path(run_dir, take, camera):
    root = (Path(run_dir) / 'recordings').resolve()
    manifest = recordings(run_dir).get(take)
    if manifest is None or camera not in manifest['cameras']:
        raise ValueError('Recording or camera no longer exists')
    path = (root / take / manifest['cameras'][camera]).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('Invalid recording path')
    return path


def playback_html(path, title):
    """Embed saved bytes; playback makes no calls to the simulation or renderer."""
    if path.stat().st_size > 128 * 1024 * 1024:
        raise ValueError('Video exceeds the 128 MiB embedded-player limit; use the saved server file')
    encoded = base64.b64encode(path.read_bytes()).decode('ascii')
    return (f'<p>{html.escape(title)}</p><video controls playsinline preload="metadata" '
            f'style="width:100%;max-height:70vh;background:#111" '
            f'src="data:video/mp4;base64,{encoded}"></video>')


class MultiViewRecorder:
    def __init__(self, host, routine, fps=10):
        from robosimstudio.core.render.video import VideoWriter

        self.sim = host.sim
        self.hz = float(self.sim.request.physics.control_hz)
        self.fps = int(fps)
        if not 1 <= self.fps <= self.hz:
            raise ValueError('Recording FPS must be between 1 and the control frequency')
        self.cameras = list(self.sim.cameras)
        if not self.cameras:
            raise ValueError('This scene has no cameras')
        self.name = time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8]
        self.folder = Path(host.run_dir) / 'recordings' / self.name
        self.folder.mkdir(parents=True, exist_ok=False)
        self.writers = {}
        self.files = {}
        for i, camera in enumerate(self.cameras):
            filename = f'camera_{i:02}.mp4'
            self.files[camera.name] = filename
            self.writers[camera.name] = VideoWriter(self.folder / filename, fps=self.fps, threads=1)
        self.routine = routine
        self.scene_hash = host.scene_id
        self.steps = 0
        self.frames = 0
        self.serial = None
        self.started = time.perf_counter()
        self.closed = False
        self.error = ''
        self.renderer = None
        self.sim.last_post_step_hooks.append(self.capture)

    def capture(self, sim):
        from .stills import to_uint8

        self.steps += 1
        due = frames_due(self.steps, self.hz, self.fps)
        if due <= self.frames:
            return
        try:
            sim.sync()
            if self.renderer is None:
                from robosimstudio.core.render.base import warms_up
                from robosimstudio.solvers.render import supported_channels

                backend = sim.platform.renderer_for('')[0]
                channels = ['rgb']
                if any(c.background for c in self.cameras) and 'depth' in supported_channels(backend):
                    channels.append('depth')
                self.renderer = sim.make_renderer(backend, cameras=self.cameras, channels=channels)
                if warms_up(type(self.renderer)):
                    self.renderer.render(sim.state)
            # One persistent renderer, all cameras at the same physical state.
            frames = self.renderer.render(sim.state)
            pictures = {}
            for cam in self.cameras:
                frame = frames[cam.name]
                rgb = frame['rgb']
                if cam.background:
                    rgb = sim.over_plate(cam, rgb, depth=frame.get('depth'))
                pictures[cam.name] = to_uint8(rgb)
            for name, picture in pictures.items():
                self.writers[name].append(picture)
            self.frames += 1
        except Exception as exc:
            self.error = str(exc)
            raise

    def finish(self, outcome):
        if self.closed:
            return
        self.closed = True
        if self.capture in self.sim.last_post_step_hooks:
            self.sim.last_post_step_hooks.remove(self.capture)
        for writer in self.writers.values():
            try:
                writer.close()
            except Exception as exc:
                self.error = self.error or str(exc)
        if self.renderer is not None:
            try:
                self.renderer.close()
            except Exception as exc:
                self.error = self.error or str(exc)
        manifest = {'take': self.name, 'routine': self.routine, 'cameras': self.files,
                    'fps': self.fps, 'frames': self.frames, 'steps': self.steps,
                    'control_hz': self.hz, 'simulation_seconds': self.steps / self.hz,
                    'video_seconds': self.frames / self.fps,
                    'wall_seconds': time.perf_counter() - self.started,
                    'status': 'complete' if outcome == 'finished' and not self.error else 'partial',
                    'outcome': outcome, 'error': self.error, 'scene_hash': self.scene_hash}
        temporary = self.folder / 'manifest.tmp'
        temporary.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        temporary.replace(self.folder / 'manifest.json')
        return manifest


def build_panel(session):
    """GUI events are queued; recording and file reads run on the Live thread."""
    gui = session.server.gui
    names = session.host.routine_names()
    with gui.add_folder('多视角录像与播放'):
        choices = names or ['无可用动作']
        routine = gui.add_dropdown('录制动作', options=choices,
                                   initial_value='full_20s' if 'full_20s' in names else choices[0])
        fps = gui.add_dropdown('录像帧率', options=['10', '25'], initial_value='10')
        record = gui.add_button('录制全部视角', disabled=not names)
        record.on_click(lambda _: session.host.clicks.put(('multiview_start', (routine.value, int(fps.value)))))
        stop = gui.add_button('停止录制并保存')
        stop.on_click(lambda _: session.host.clicks.put(('multiview_stop', None)))
        gui.add_markdown('录制会从初态运行所选动作一次。视频按仿真时间保存。')
        take = gui.add_dropdown('已保存录像', options=['暂无录像'])
        camera = gui.add_dropdown('播放视角', options=['暂无视角'])
        refresh = gui.add_button('刷新录像列表')
        refresh.on_click(lambda _: session.host.clicks.put(('multiview_refresh', None)))
        take.on_update(lambda _: session.host.clicks.put(('multiview_refresh', None)))
        play = gui.add_button('播放已保存视频')
        play.on_click(lambda _: session.host.clicks.put(('multiview_play', (take.value, camera.value))))
        status = gui.add_markdown('播放只读取已保存文件，不重新计算仿真。')
    session.media_widgets = {'take': take, 'camera': camera, 'status': status}
    refresh_panel(session)


def refresh_panel(session):
    widgets = getattr(session, 'media_widgets', None)
    if not widgets:
        return
    catalog = recordings(session.host.run_dir)
    options = list(catalog) or ['暂无录像']
    previous = widgets['take'].value
    if tuple(widgets['take'].options) != tuple(options):
        widgets['take'].options = options
    if previous in options:
        widgets['take'].value = previous
    selected = catalog.get(widgets['take'].value, {})
    cameras = list(selected.get('cameras', {})) or ['暂无视角']
    if tuple(widgets['camera'].options) != tuple(cameras):
        widgets['camera'].options = cameras
    if selected:
        widgets['status'].content = (f"{selected['status']} · {selected['video_seconds']:.2f} 秒 · "
                                    f"{selected['fps']} fps · {len(selected['cameras'])} 个视角")
