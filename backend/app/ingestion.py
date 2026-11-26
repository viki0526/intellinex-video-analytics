import math
import threading
import time
from contextlib import closing

import cv2


class VideoSource:
    def __init__(self, source):
        self.live = source.lower().startswith(('rtsp://', 'rtsps://'))
        self.capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000,
        ])
        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError('Cannot open video source. Check the path, codec or RTSP connection.')
        reported_fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.fps = reported_fps if math.isfinite(reported_fps) and reported_fps > 0 else 25
        self.frame_index = 0
        self.opened_at = time.monotonic()

    def read(self):
        ok, frame = self.capture.read()
        seconds = time.monotonic() - self.opened_at if self.live else self.frame_index / self.fps
        if ok:
            self.frame_index += 1
        return ok, frame, seconds

    def rewind(self):
        if not self.frame_index or not self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0):
            raise RuntimeError('Recording could not be read or rewound.')
        self.frame_index = 0

    def close(self):
        self.capture.release()


class LiveFrameReader:
    """Drain RTSP continuously and deliver one freshly decoded frame per request."""
    live = True

    def __init__(self, source, stop_event):
        self.frame_index = 0
        self._condition = threading.Condition()
        self._requested = False
        self._pending = None
        self._closed = False
        self._error = None
        self._thread = threading.Thread(target=self._capture, args=(source, stop_event), daemon=True)
        self._thread.start()

    def _capture(self, source, stop_event):
        try:
            with closing(source):
                index = 0
                while not stop_event.is_set() and source.capture.grab():
                    index += 1
                    seconds = time.monotonic() - source.opened_at
                    with self._condition:
                        if self._closed or stop_event.is_set():
                            break
                        if not self._requested:
                            continue
                        # Converting to BGR can copy a full 4K image. Skip that
                        # work on frames that arrive while inference is busy.
                        ok, frame = source.capture.retrieve()
                        if not ok or frame is None:
                            break
                        self._pending = (index, frame, seconds)
                        self._requested = False
                        self._condition.notify()
        except Exception as error:
            self._error = error
        finally:
            with self._condition:
                self._closed = True
                self._condition.notify_all()

    def read(self):
        with self._condition:
            self._requested = True
            self._condition.wait_for(lambda: self._pending is not None or self._closed)
            if self._error is not None:
                raise self._error
            if self._pending is None:
                return False, None, 0.0
            self.frame_index, frame, seconds = self._pending
            self._pending = None
            return True, frame, seconds

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        self._thread.join()


def display_frame(frame, max_width=960):
    height, width = frame.shape[:2]
    if width > max_width:
        return cv2.resize(frame, (max_width, max(1, round(height * max_width / width))))
    return frame


def jpeg_bytes(frame):
    success, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not success:
        raise RuntimeError('Could not encode video frame.')
    return buffer.tobytes()


def preview_jpeg(source):
    video = VideoSource(source)
    try:
        success, frame, _ = video.read()
        if not success:
            raise RuntimeError('The camera opened but returned no readable frame.')
        return jpeg_bytes(display_frame(frame))
    finally:
        video.close()
