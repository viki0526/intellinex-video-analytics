"""One FFmpeg session per pilot camera, compressed ring + latest decoded frame."""
from collections import deque
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import threading
import time

import numpy as np

from .storage import atomic_json, utc_now


@dataclass
class Frame:
    image: np.ndarray
    index: int
    pts: float
    received_monotonic: float
    received_utc: str
    drift_seconds: float


class Ingest:
    def __init__(self, config, directory):
        self.config = config
        self.directory = Path(directory)
        self.ring = self.directory / 'ring'
        self.ring.mkdir(parents=True, exist_ok=True)
        self.condition = threading.Condition()
        self.latest = None
        self.closed = False
        self.stopping = False
        self.error = None
        self.source_size = None
        self.errors = deque(maxlen=12)
        self.timestamps = queue.Queue(maxsize=128)
        width, height = config['analysis_size']
        # Joining an HEVC stream mid-GOP can return concealed grey/P-frame
        # garbage. Start analysis at the first independently decoded I frame;
        # keep original PTS so recording and analysis remain aligned.
        filters = (f"select='if(eq(pict_type,I),1,gt(selected_n,0))',fps={config['analysis_fps']},scale={width}:{height}:force_original_aspect_ratio=decrease,"
                   f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,showinfo")
        command = ['ffmpeg', '-hide_banner', '-nostdin', '-nostats', '-loglevel', 'info', '-copyts', '-start_at_zero']
        if config['live']:
            command += ['-rtsp_transport', 'tcp', '-timeout', '10000000']
        else:
            command += ['-re']  # Replay at source speed, preserving the same latest-frame semantics.
        command += ['-fflags', '+discardcorrupt', '-err_detect', 'explode', '-threads', '2', '-i', config['source'], '-map', '0:v:0', '-an', '-c:v', 'copy',
                    '-f', 'segment', '-segment_time', '1', '-segment_list_type', 'csv',
                    '-segment_list', str(self.ring / 'segments.csv'), '-reset_timestamps', '1',
                    str(self.ring / '%09d.mkv'), '-map', '0:v:0', '-an', '-vf', filters,
                    '-c:v', 'rawvideo', '-threads', '1', '-pix_fmt', 'bgr24', '-fps_mode', 'passthrough',
                    '-f', 'rawvideo', 'pipe:1']
        self.process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.stderr_thread = threading.Thread(target=self._stderr, daemon=True)
        self.reader_thread = threading.Thread(target=self._reader, daemon=True)
        self.stderr_thread.start()
        self.reader_thread.start()

    def _stderr(self):
        for raw in iter(self.process.stderr.readline, b''):
            line = raw.decode(errors='replace').strip()
            if self.source_size is None and 'Stream #0:' in line and 'Video:' in line:
                dimensions = re.search(r'\b(\d{2,5})x(\d{2,5})\b', line)
                if dimensions:
                    self.source_size = tuple(map(int, dimensions.groups()))
            match = re.search(r'\bn:\s*\d+.*?\bpts_time:\s*([-\d.e+]+)', line)
            if match:
                try:
                    self.timestamps.put_nowait(float(match[1]))
                except queue.Full:
                    self.error = 'Timestamp channel overflowed; stopping rather than misaligning evidence'
                    self.process.terminate()
            elif any(word in line.lower() for word in ('error', 'failed', 'invalid', 'timeout', 'could not')):
                line = line.replace(self.config['source'], '[source redacted]')
                line = re.sub(r'(rtsps?://)[^/@\s]+@', r'\1***@', line)
                self.errors.append(line[:500])

    def _reader(self):
        width, height = self.config['analysis_size']
        count = 0
        origin = None
        try:
            while True:
                data = self.process.stdout.read(width * height * 3)
                if not data:
                    break
                if len(data) != width * height * 3:
                    raise RuntimeError('Incomplete video frame')
                try:
                    pts = self.timestamps.get(timeout=3)
                except queue.Empty as error:
                    raise RuntimeError('Decoded frame has no matching video timestamp') from error
                now = time.monotonic()
                if origin is None:
                    origin = (pts, now)
                drift = max(0.0, now - origin[1] - (pts - origin[0]))
                count += 1
                value = Frame(np.frombuffer(data, np.uint8).reshape(height, width, 3), count, pts, now, utc_now(), drift)
                with self.condition:
                    self.latest = value  # One slot. Slow inference never builds a frame queue.
                    self.condition.notify_all()
        except Exception as error:
            if not self.stopping:
                self.error = str(error)
        finally:
            with self.condition:
                self.closed = True
                self.condition.notify_all()

    def read(self, after=0, timeout=12):
        with self.condition:
            ready = self.condition.wait_for(lambda: self.closed or self.latest is not None and self.latest.index > after, timeout)
            if not ready:
                raise TimeoutError('No fresh decoded frame arrived within the source timeout')
            if self.latest is not None and self.latest.index > after:
                return self.latest
            if self.error:
                raise RuntimeError(self.error)
            return None

    def close(self):
        self.stopping = True
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(12)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(3)
        self.reader_thread.join(4)
        self.stderr_thread.join(4)
        if self.process.stdout:
            self.process.stdout.close()
        if self.process.stderr:
            self.process.stderr.close()


class SegmentIndex:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.offset = 0
        self.partial = ''
        self.entries = deque()

    def update(self):
        path = self.directory / 'segments.csv'
        if path.exists():
            with path.open() as source:
                source.seek(self.offset)
                text = self.partial + source.read()
                self.offset = source.tell()
            lines = text.split('\n')
            self.partial = lines.pop()
            for line in lines:
                if not line.strip():
                    continue
                name, start, end = next(csv.reader([line]))
                path = self.directory / Path(name).name
                self.entries.append({'path': path, 'start': float(start), 'end': float(end)})
        return list(self.entries)

    def prune(self, before):
        while self.entries and self.entries[0]['end'] < before:
            self.entries.popleft()['path'].unlink(missing_ok=True)


class Clips:
    def __init__(self, directory, config, traces):
        self.directory = Path(directory)
        self.config = config
        self.traces = traces
        self.index = SegmentIndex(self.directory / 'ring')
        self.pending = []
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        self.errors = []
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, directory, event):
        with self.lock:
            if len(self.pending) >= 16:
                event['clip'] = {'state': 'unavailable', 'reason': 'clip_queue_full'}
                atomic_json(Path(directory) / 'event.json', event)
                return False
            self.pending.append((Path(directory), event))
            return True

    def _run(self):
        while True:
            try:
                entries = self.index.update()
                with self.lock:
                    pending = list(self.pending)
                end = entries[-1]['end'] if entries else 0
                for directory, event in pending:
                    if end >= event['video_pts_s'] + self.config['post_seconds'] or self.stopping.is_set():
                        try:
                            self._save(directory, event, entries)
                        except Exception as error:
                            event['clip'] = {'state': 'error', 'reason': str(error)[:500]}
                            atomic_json(directory / 'event.json', event)
                            self.errors.append(str(error)[:500])
                        with self.lock:
                            self.pending.remove((directory, event))
                with self.lock:
                    pinned = min((e['video_pts_s'] - self.config['pre_seconds'] - 3 for _, e in self.pending), default=end)
                self.index.prune(min(end - self.config['buffer_seconds'], pinned))
                if self.stopping.is_set():
                    return
                self.stopping.wait(.25)
            except Exception as error:
                self.errors.append(str(error)[:500])
                self.stopping.wait(.5)
                if self.stopping.is_set():
                    return

    def _save(self, directory, event, entries):
        requested_start = event['video_pts_s'] - self.config['pre_seconds']
        requested_end = event['video_pts_s'] + self.config['post_seconds']
        start = max(0, requested_start)
        selected = [e for e in entries if e['end'] > start and e['start'] < requested_end and e['path'].is_file()]
        if not selected:
            raise RuntimeError('No completed video segments cover this event')
        # Snapshot traces before encoding so the bounded in-memory history cannot
        # evict an event while an expensive video export is running.
        trace = self.traces(start, requested_end)
        atomic_json(directory / 'tracks.json', trace)
        for n, segment in enumerate(selected):
            os.link(segment['path'], directory / f'.segment_{n:03d}.mkv')
        listing = directory / '.concat.txt'
        listing.write_text(''.join(f"file '.segment_{n:03d}.mkv'\n" for n in range(len(selected))))
        log = directory / 'clip.log'
        event['clip'] = {'state': 'encoding'}
        atomic_json(directory / 'event.json', event)
        with log.open('wb') as output:
            subprocess.run(['ffmpeg', '-hide_banner', '-nostdin', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0',
                            '-i', str(listing), '-an', '-c:v', 'copy', str(directory / 'source.mkv')],
                           check=True, stdout=output, stderr=subprocess.STDOUT, timeout=60)
            actual_start = max(start, selected[0]['start'])
            actual_end = min(requested_end, selected[-1]['end'])
            duration = actual_end - actual_start
            if duration <= 0:
                raise RuntimeError('No video duration is available for this event')
            subprocess.run(['ffmpeg', '-hide_banner', '-nostdin', '-loglevel', 'error', '-y',
                            '-ss', str(max(0, actual_start - selected[0]['start'])), '-i', str(directory / 'source.mkv'),
                            '-t', str(duration), '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '21',
                            '-threads', '2', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(directory / 'clip.mp4')],
                           check=True, stdout=output, stderr=subprocess.STDOUT, timeout=120)
        partial = requested_start < selected[0]['start'] - .1 or selected[-1]['end'] < requested_end - .1
        event['clip'] = {'state': 'truncated' if partial else 'complete', 'file': 'clip.mp4',
                         'original_packets': 'source.mkv', 'requested_pre_s': self.config['pre_seconds'],
                         'requested_post_s': self.config['post_seconds'], 'available_start_pts_s': actual_start,
                         'available_end_pts_s': actual_end, 'event_offset_s': event['video_pts_s'] - actual_start,
                         'duration_s': duration, 'annotated_video': False}
        atomic_json(directory / 'event.json', event)
        listing.unlink(missing_ok=True)
        for path in directory.glob('.segment_*.mkv'):
            path.unlink()

    def close(self):
        self.stopping.set()
        self.thread.join(180)
        if self.thread.is_alive():
            raise RuntimeError('Clip finalization exceeded its shutdown deadline')
