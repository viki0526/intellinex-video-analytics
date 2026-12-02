"""Timestamp-based ground motion and review-only swept-path candidates."""
from collections import deque
from dataclasses import dataclass, field
from itertools import combinations
import math

import numpy as np

from .geometry import circle_entry, circle_rectangle_overlap, polygons_overlap, rectangle


@dataclass
class Track:
    id: int
    label: str
    history: deque = field(default_factory=lambda: deque(maxlen=30))
    position: np.ndarray = field(default_factory=lambda: np.zeros(2))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    residual: float = 0
    ready: bool = False
    observation: dict = field(default_factory=dict)

    def update(self, observation, seconds, settings):
        if self.history and (seconds <= self.history[-1][0] or seconds - self.history[-1][0] > settings['max_observation_gap_seconds']):
            self.history.clear()
        self.history.append((seconds, np.asarray(observation['position_m'], dtype=float)))
        while len(self.history) > 2 and seconds - self.history[0][0] > 1.5:
            self.history.popleft()
        self.observation = observation
        self.position = self.history[-1][1]
        self.ready = len(self.history) >= 4 and seconds - self.history[0][0] >= settings['minimum_history_seconds']
        if not self.ready:
            self.velocity = np.zeros(2)
            return
        t = np.array([h[0] - seconds for h in self.history])
        points = np.array([h[1] for h in self.history])
        design = np.column_stack((t, np.ones(len(t))))
        coefficients = np.linalg.lstsq(design, points, rcond=None)[0]
        self.velocity = coefficients[0]
        self.position = coefficients[1]
        self.residual = float(np.sqrt(np.mean(np.sum((points - design @ coefficients) ** 2, axis=1))))
        self.ready = self.residual <= settings['maximum_fit_residual_m']

    def json(self):
        speed = float(np.linalg.norm(self.velocity))
        return {**self.observation, 'track_id': self.id, 'position_m': self.position.tolist(),
                'velocity_mps': self.velocity.tolist(), 'speed_mps': speed,
                'motion_heading_rad': math.atan2(self.velocity[1], self.velocity[0]) if speed > .1 else None,
                'body_heading_rad': self.observation.get('body_heading_rad'),
                'fit_residual_m': self.residual, 'motion_ready': self.ready}


class RiskEngine:
    def __init__(self, settings):
        self.settings = settings
        self.tracks = {}
        self.last_seconds = None

    def reset(self):
        self.tracks.clear()
        self.last_seconds = None

    def update(self, observations, seconds):
        if self.last_seconds is not None and (seconds <= self.last_seconds or seconds - self.last_seconds > self.settings['max_observation_gap_seconds']):
            self.reset()
        self.last_seconds = seconds
        visible = []
        for item in observations:
            identity = item['track_id']
            track = self.tracks.get(identity)
            if track is None or track.label != item['label']:
                track = self.tracks[identity] = Track(identity, item['label'])
            track.update(item, seconds, self.settings)
            visible.append(track)
        self.tracks = {key: t for key, t in self.tracks.items()
                       if seconds - t.history[-1][0] <= self.settings['max_observation_gap_seconds']}
        candidates = []
        for a, b in combinations(visible, 2):
            if a.label == b.label == 'person' or not a.ready or not b.ready:
                continue
            candidate = self.pair(a, b)
            if candidate is not None:
                candidates.append(candidate)
        return [t.json() for t in visible], candidates

    def shape(self, track):
        if track.label == 'person':
            return 'circle', self.settings['person_radius_m']
        dims = track.observation.get('dimensions_m', self.settings['vehicle_dimensions_m'].get(track.label))
        if dims is None:
            return 'circle', 10.0
        if track.observation.get('ground_anchor_kind') == 'ground_center' and track.observation.get('body_heading_rad') is not None:
            return 'rectangle', dims
        # The generic detector supplies an approximate visible ground contact,
        # NOT a vehicle centroid. Its heading is unknown. Full diagonal reach
        # deliberately overbounds the footprint; these candidates need review.
        return 'circle', float(np.linalg.norm(dims))

    def pair(self, a, b):
        cfg = self.settings
        vehicles = [t for t in (a, b) if t.label != 'person']
        rotating = any(self.shape(t)[0] == 'rectangle' and abs(t.observation.get('yaw_rate_radps', 0)) > .05 for t in vehicles)
        if not rotating and not any(np.linalg.norm(t.velocity) >= cfg['minimum_vehicle_speed_mps'] for t in vehicles):
            return None  # Maintenance beside stationary machinery is not a motion conflict.
        p, v = b.position - a.position, b.velocity - a.velocity
        distance, speed2 = float(np.linalg.norm(p)), float(v @ v)
        closing = -float(p @ v) / max(distance, 1e-8)
        if not rotating and (closing < cfg['minimum_closing_speed_mps'] or speed2 < 1e-8):
            return None  # Includes safe separation and people co-moving beside a vehicle.
        horizon = cfg['horizon_seconds']
        t_closest = float(np.clip(-p @ v / speed2, 0, horizon)) if speed2 > 1e-8 else 0.0
        a_shape, a_size = self.shape(a)
        b_shape, b_size = self.shape(b)
        uncertainty = (cfg['margin_m'] + 2 * cfg['position_uncertainty_m'] + a.residual + b.residual
                       + cfg['velocity_uncertainty_mps'] * horizon)
        if a_shape == b_shape == 'circle':
            radius = a_size + b_size + uncertainty
            t_entry = circle_entry(p, v, radius, horizon)
            clearance = float(np.linalg.norm(p + v * t_closest) - radius)
        else:
            t_entry = None
            clearance = None
            for t in np.arange(0, horizon + .05, .1):
                ap, bp = a.position + a.velocity * t, b.position + b.velocity * t
                ah = (a.observation.get('body_heading_rad') or 0) + a.observation.get('yaw_rate_radps', 0) * t
                bh = (b.observation.get('body_heading_rad') or 0) + b.observation.get('yaw_rate_radps', 0) * t
                if a_shape == b_shape == 'rectangle':
                    overlap = polygons_overlap(rectangle(ap, ah, a_size, uncertainty / 2), rectangle(bp, bh, b_size, uncertainty / 2))
                elif a_shape == 'circle':
                    overlap = circle_rectangle_overlap(ap, a_size + uncertainty, bp, bh, b_size)
                else:
                    overlap = circle_rectangle_overlap(bp, b_size + uncertainty, ap, ah, a_size)
                if overlap:
                    t_entry = float(t)
                    break
        if t_entry is None:
            return None
        approximate = any(t.label != 'person' and self.shape(t)[0] != 'rectangle' for t in (a, b))
        return {'pair': sorted([a.id, b.id]),
                'kind': 'vehicle_person' if 'person' in (a.label, b.label) else 'vehicle_vehicle',
                'time_to_envelope_overlap_s': t_entry, 'time_to_closest_approach_s': t_closest,
                'predicted_envelope_clearance_m': clearance, 'closing_speed_mps': closing,
                'geometry': 'approximate_ground_contact_envelopes' if approximate else 'oriented_ground_footprints',
                'requires_review': True, 'operational_warning_sent': False,
                'limitations': ['No full 3D articulation or learned intent prediction'] +
                              (['Vehicle centre and body orientation are not observed; conservative envelope can overflag safe passes'] if approximate else []),
                'actors': [a.json(), b.json()]}


class CandidateGate:
    def __init__(self, settings):
        self.settings = settings
        self.active = {}
        self.sent = {}
        self.last = None

    def update(self, candidates, seconds):
        if self.last is not None and seconds <= self.last:
            self.sent.clear()
        if self.last is not None and (seconds <= self.last or seconds - self.last > self.settings['max_observation_gap_seconds']):
            self.active.clear()
        self.last = seconds
        current, emitted = {}, []
        for candidate in candidates:
            key = tuple(candidate['pair'])
            started = self.active.get(key, seconds)
            current[key] = started
            if seconds - started + 1e-8 >= self.settings['confirmation_seconds'] and seconds - self.sent.get(key, -1e12) >= self.settings['cooldown_seconds']:
                self.sent[key] = seconds
                emitted.append(candidate)
        self.active = current
        self.sent = {k: t for k, t in self.sent.items() if seconds - t <= self.settings['cooldown_seconds'] * 2}
        return emitted
