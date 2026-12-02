"""Unit-free image-path candidates inside a user-declared ground polygon.

A polygon is a region of interest, not a camera calibration. This module never
reports metres, physical speed, body yaw or a verified time to impact.
"""
from collections import deque
from itertools import combinations
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


IMAGE_DEFAULTS = {
    'horizon_seconds': 2.5, 'confirmation_seconds': .3, 'cooldown_seconds': 10,
    'max_observation_gap_seconds': 1.0, 'minimum_history_seconds': .6,
    'minimum_vehicle_motion_per_second': .035, 'minimum_relative_motion_per_second': .03,
    'maximum_fit_residual_fraction': .12, 'margin_fraction': .08,
    'future_uncertainty_fraction_per_second': .025,
}


class GroundArea:
    def __init__(self, value):
        self.value = value
        try:
            points = np.asarray(value['points'], dtype=float)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError('Draw at least three ground-area vertices') from error
        if (points.ndim != 2 or points.shape[1] != 2 or not 3 <= len(points) <= 64
                or not np.isfinite(points).all() or (points < 0).any() or (points > 1).any()):
            raise ValueError('Ground-area vertices must be 3–64 normalized [x,y] points')
        if len(np.unique(points, axis=0)) != len(points):
            raise ValueError('Ground-area vertices must be distinct')
        for i in range(len(points)):
            a, b = points[i], points[(i + 1) % len(points)]
            if np.linalg.norm(a - b) < .002:
                raise ValueError('Ground-area vertices are too close together')
            for j in range(i + 1, len(points)):
                if j == i + 1 or i == 0 and j == len(points) - 1:
                    continue
                c, d = points[j], points[(j + 1) % len(points)]
                if self.intersects(a, b, c, d):
                    raise ValueError('Ground-area edges cannot cross or touch each other')
        self.points = points.astype(np.float32)
        if cv2.contourArea(self.points) < .0005:
            raise ValueError('Ground area is too small or degenerate')
        self.reference_size = tuple(value['reference_size'])
        if len(self.reference_size) != 2 or any(isinstance(v, bool) or not isinstance(v, int) or v < 64 for v in self.reference_size):
            raise ValueError('Invalid ground-area image dimensions')
        self.id = hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()

    @staticmethod
    def intersects(a, b, c, d):
        def cross(x, y, z):
            u, v = y - x, z - x
            return float(u[0] * v[1] - u[1] * v[0])
        values = [cross(a, b, c), cross(a, b, d), cross(c, d, a), cross(c, d, b)]
        if values[0] * values[1] < 0 and values[2] * values[3] < 0:
            return True
        for t, p, x, y in [(values[0], c, a, b), (values[1], d, a, b),
                            (values[2], a, c, d), (values[3], b, c, d)]:
            if abs(t) < 1e-10 and (p >= np.minimum(x, y) - 1e-10).all() and (p <= np.maximum(x, y) + 1e-10).all():
                return True
        return False

    @classmethod
    def load(cls, path, source_size=None, analysis_size=None):
        path = Path(path)
        if not path.exists():
            return None
        value = json.loads(path.read_text())
        if value.get('coordinate_space') == 'source_normalized':
            from .layout import FrameLayout
            if not source_size:
                raise ValueError('Waiting for source image dimensions')
            layout = FrameLayout(source_size, analysis_size)
            value['source_regions'] = value['regions']
            value['regions'] = [{**r, 'points': layout.to_analysis(r['points'])} for r in value['regions']]
            value['reference_size'] = list(analysis_size)
            value['source_size'] = list(source_size)
        return GroundAreaSet(value) if 'regions' in value else cls(value)

    @property
    def polygons(self):
        return [self.points]

    def contains(self, point, image_size):
        if abs(image_size[0] / image_size[1] - self.reference_size[0] / self.reference_size[1]) > .01:
            raise ValueError('Ground-area image aspect ratio changed. Redraw the area')
        return cv2.pointPolygonTest(self.points, tuple(map(float, point)), False) >= 0

    def qualify(self, detections, image_size):
        selected = []
        for item in detections:
            item['inside_ground_area'] = self.contains(item['ground_anchor'], image_size)
            if item['inside_ground_area']:
                item['ground_region_ids'] = [self.value.get('zone_id', 'ground_area')]
                selected.append(item)
        return selected


class GroundAreaSet:
    def __init__(self, value):
        if not value['regions']:
            raise ValueError('Select at least one collision ground ROI')
        self.value = value
        self.reference_size = value['reference_size']
        self.areas = [GroundArea({**value, 'points': region['points'], 'zone_id': region['id']}) for region in value['regions']]
        self.points = self.areas[0].points
        self.id = hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()

    @property
    def polygons(self):
        return [area.points for area in self.areas]

    def qualify(self, detections, image_size):
        selected = []
        for item in detections:
            item['ground_region_ids'] = [area.value['zone_id'] for area in self.areas if area.contains(item['ground_anchor'], image_size)]
            item['inside_ground_area'] = bool(item['ground_region_ids'])
            if item['inside_ground_area']:
                selected.append(item)
        return selected


def footprint(observation, size):
    width, height = size
    x1, y1, x2, y2 = np.asarray(observation['box']) * [width, height, width, height]
    anchor = np.asarray(observation['ground_anchor']) * [width, height]
    span = float(max(8., x2 - x1))
    if observation['label'] == 'person':
        axes = np.array([max(3., (x2 - x1) * .45), max(2., (x2 - x1) * .18)])
        center = anchor
    else:
        axes = np.array([max(5., (x2 - x1) * .48), max(3., min((y2 - y1) * .18, (x2 - x1) * .35))])
        center = np.array([(x1 + x2) / 2, anchor[1] - axes[1] * .6])
    return anchor, center - anchor, axes, span


class ImageTrack:
    def __init__(self, item):
        self.id, self.label = item['track_id'], item['label']
        self.history = deque(maxlen=30)
        self.ready = False
        self.velocity = np.zeros(2)
        self.residual = 0.

    def update(self, item, seconds, size, settings):
        anchor, self.offset, self.axes, self.span = footprint(item, size)
        if self.history and (seconds <= self.history[-1][0] or seconds - self.history[-1][0] > settings['max_observation_gap_seconds']):
            self.history.clear()
        self.history.append((seconds, anchor))
        while len(self.history) > 2 and seconds - self.history[0][0] > 1.4:
            self.history.popleft()
        self.item = item
        self.position = anchor
        self.ready = len(self.history) >= 4 and seconds - self.history[0][0] >= settings['minimum_history_seconds']
        self.velocity = np.zeros(2)
        if not self.ready:
            return
        times = np.array([t - seconds for t, _ in self.history])
        positions = np.array([p for _, p in self.history])
        matrix = np.column_stack((times, np.ones(len(times))))
        coefficients = np.linalg.lstsq(matrix, positions, rcond=None)[0]
        errors = np.linalg.norm(positions - matrix @ coefficients, axis=1)
        cutoff = max(self.span * .04, float(np.median(errors) * 3), 1.)
        keep = errors <= cutoff
        if keep.sum() >= 4:
            coefficients = np.linalg.lstsq(matrix[keep], positions[keep], rcond=None)[0]
        self.velocity = coefficients[0]
        self.position = coefficients[1]
        self.residual = float(np.sqrt(np.mean(np.sum((positions - matrix @ coefficients) ** 2, axis=1))))
        self.ready = bool(self.residual <= max(2., self.span * settings['maximum_fit_residual_fraction']))

    def json(self):
        return {**self.item, 'image_position_px': self.position.tolist(),
                'image_velocity_pxps': self.velocity.tolist(),
                'motion_object_widths_per_second': float(np.linalg.norm(self.velocity) / self.span),
                'image_footprint_center_px': (self.position + self.offset).tolist(),
                'image_footprint_axes_px': self.axes.tolist(), 'motion_ready': self.ready,
                'fit_residual_px': self.residual, 'body_heading_rad': None,
                'geometry_basis': 'image_plane_ground_proxy'}


class ImageRiskEngine:
    def __init__(self, settings, image_size):
        self.settings, self.size = settings, tuple(image_size)
        self.tracks = {}
        self.last = None

    def reset(self):
        self.tracks.clear()
        self.last = None

    def update(self, observations, seconds):
        if self.last is not None and (seconds <= self.last or seconds - self.last > self.settings['max_observation_gap_seconds']):
            self.reset()
        self.last = seconds
        visible = []
        for item in observations:
            identity = item['track_id']
            track = self.tracks.get(identity)
            if track is None or track.label != item['label']:
                track = self.tracks[identity] = ImageTrack(item)
            track.update(item, seconds, self.size, self.settings)
            visible.append(track)
        self.tracks = {key: t for key, t in self.tracks.items() if seconds - t.history[-1][0] <= self.settings['max_observation_gap_seconds']}
        candidates = []
        for a, b in combinations(visible, 2):
            if not a.ready or not b.ready or a.label == b.label == 'person':
                continue
            result = self.pair(a, b)
            if result:
                candidates.append(result)
        return [t.json() for t in visible], candidates

    def pair(self, a, b):
        cfg = self.settings
        regions = set(a.item.get('ground_region_ids', [])) & set(b.item.get('ground_region_ids', []))
        if 'ground_region_ids' in a.item and 'ground_region_ids' in b.item and not regions:
            return None
        vehicles = [t for t in (a, b) if t.label != 'person']
        if not any(np.linalg.norm(t.velocity) / t.span >= cfg['minimum_vehicle_motion_per_second'] for t in vehicles):
            return None
        p = b.position + b.offset - a.position - a.offset
        v = b.velocity - a.velocity
        pad = max(1., min(a.span, b.span) * cfg['margin_fraction'] + a.residual + b.residual)
        axes = a.axes + b.axes + pad
        q, velocity = p / axes, v / axes
        speed2 = float(velocity @ velocity)
        if speed2 < cfg['minimum_relative_motion_per_second'] ** 2 or float(q @ velocity) >= -.01:
            return None
        closest = float(np.clip(-q @ velocity / speed2, 0, cfg['horizon_seconds']))
        if np.linalg.norm(q) - np.linalg.norm(q + velocity * closest) < .03:
            return None
        entry = None
        for t in np.arange(0, cfg['horizon_seconds'] + .025, .05):
            uncertainty = min(a.span, b.span) * cfg['future_uncertainty_fraction_per_second'] * t
            if np.linalg.norm((p + v * t) / (axes + uncertainty)) <= 1:
                entry = float(t)
                break
        if entry is None:
            return None
        return {'pair': sorted([a.id, b.id]),
                'ground_zone_ids': sorted(regions, key=str),
                'kind': 'vehicle_person' if 'person' in (a.label, b.label) else 'vehicle_vehicle',
                'estimated_image_overlap_s': entry, 'time_to_closest_image_approach_s': closest,
                'geometry': 'image_plane_ground_proxies', 'coordinate_units': 'image_pixels',
                'requires_review': True, 'operational_warning_sent': False,
                'limitations': ['Polygon restricts ground-contact locations; it does not establish 3D depth or distances in metres',
                                'Projected contact footprints and short-term image motion are approximate'],
                'actors': [a.json(), b.json()]}
