from dataclasses import dataclass, field
from typing import Protocol


def contains(point, polygon):
    """Ray casting, including polygon edges. All coordinates are normalized."""
    x, y = point
    inside = False
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        ax, ay = a
        bx, by = b
        cross = (x - ax) * (by - ay) - (y - ay) * (bx - ax)
        if abs(cross) < 1e-9 and min(ax, bx) <= x <= max(ax, bx) and min(ay, by) <= y <= max(ay, by):
            return True
        if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
            inside = not inside
    return inside


@dataclass
class Finding:
    kind: str
    track_id: int
    confidence: float
    zone_id: int
    zone_name: str
    evidence: list[dict] = field(default_factory=list, compare=False)


class Rule(Protocol):
    """Future proximity rules consume the same normalized detections and zones."""
    def evaluate(self, detections: list[dict], zones: list) -> list[Finding]: ...


class PPERule:
    items = {
        'hardhat': ('hardhat', 'no-hardhat', 'helmet_status', 0.0, 0.45),
        'safety_vest': ('safety vest', 'no-safety vest', 'vest_status', 0.2, 0.75),
    }

    @staticmethod
    def region(box, top, bottom):
        return [box[0], box[1] + (box[3] - box[1]) * top,
                box[2], box[1] + (box[3] - box[1]) * bottom]

    @staticmethod
    def center(box):
        return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

    def evaluate(self, detections, zones, enabled_types):
        findings = []
        people = [d for d in detections if d['label'] == 'person']
        for person in people:
            person['helmet_status'] = 'uncertain'
            person['vest_status'] = 'uncertain'
            if person['track_id'] is None or person['confidence'] < .5:
                continue
            for kind, (positive_label, missing_label, status_key, top, bottom) in self.items.items():
                if kind not in enabled_types:
                    continue
                target = self.region(person['box'], top, bottom)
                evidence = [d for d in detections if d['label'] in (positive_label, missing_label)
                            and target[0] <= self.center(d['box'])[0] <= target[2]
                            and target[1] <= self.center(d['box'])[1] <= target[3]]
                missing = [d for d in evidence if d['label'] == missing_label and d['confidence'] >= .65]
                present = any(d['label'] == positive_label and d['confidence'] >= .4 for d in evidence)
                ambiguous = any(
                    other is not person and
                    (other_region := self.region(other['box'], top, bottom))[0]
                    <= self.center(d['box'])[0] <= other_region[2]
                    and other_region[1] <= self.center(d['box'])[1] <= other_region[3]
                    for d in missing for other in people
                )
                if present and not missing:
                    person[status_key] = 'detected'
                if not missing or present or ambiguous:
                    continue
                person[status_key] = 'missing'
                for zone in zones:
                    if kind in getattr(zone, 'detection_types', enabled_types) and contains(ground_point(person['box']), zone.points):
                        findings.append(Finding(kind, person['track_id'], max(d['confidence'] for d in missing),
                                                zone.id, zone.name, evidence=missing))
        return findings


def ground_point(box):
    return ((box[0] + box[2]) / 2, box[3])


def objects_in_zones(detections, zones, label):
    for item in detections:
        if item['label'] != label or item['track_id'] is None or item['confidence'] < .5:
            continue
        ground = ground_point(item['box'])
        for zone in zones:
            if contains(ground, zone.points):
                yield item, zone


class ParkingRule:
    """Measure stationary dwell in source time for each vehicle and no-parking zone."""
    dwell_seconds = 10

    def __init__(self, dwell_seconds=10, max_sample_gap=2):
        self.occupancy = {}
        self.dwell_seconds = dwell_seconds
        self.max_sample_gap = max_sample_gap

    def evaluate(self, detections, zones, seconds):
        observed = {}
        findings = []
        for vehicle, zone in objects_in_zones(detections, zones, 'vehicle'):
            key = (vehicle['track_id'], zone.id, tuple(map(tuple, zone.points)))
            box = vehicle['box']
            anchor, started, last_seen = self.occupancy.get(key, (box, seconds, seconds))
            anchor_x, anchor_y = ground_point(anchor)
            current_x, current_y = ground_point(box)
            moved = (abs(current_x - anchor_x) > .2 * (anchor[2] - anchor[0]) or
                     abs(current_y - anchor_y) > .2 * (anchor[3] - anchor[1]))
            if moved or seconds < last_seen or seconds - last_seen > self.max_sample_gap:
                anchor, started = box, seconds
            observed[key] = (anchor, started, seconds)
            if seconds - started >= self.dwell_seconds:
                findings.append(Finding('parking', vehicle['track_id'], vehicle['confidence'],
                                        zone.id, zone.name, evidence=[vehicle]))
        self.occupancy = observed
        return findings


class CameraRules:
    def __init__(self, detection_types, event_settings=None, *, sample_interval=.2):
        self.detection_types = set(detection_types)
        self.settings = event_settings or {}
        # Allow normal capture jitter before treating a missing sample as a break in dwell.
        self.max_sample_gap = max(2.0, 1.5 * sample_interval)
        self.ppe = PPERule()
        self.signature = None
        self.last_seconds = None
        self.reset()

    def reset(self):
        self.parking = ParkingRule(self.settings.get('parking', {}).get('duration_seconds', 10), self.max_sample_gap)
        self.timers = {}
        self.crossings = {}

    def duration(self, kind, default):
        return self.settings.get(kind, {}).get('duration_seconds', default)

    def timed(self, key, active, seconds, duration):
        if not active:
            self.timers.pop(key, None)
            return False
        started = self.timers.setdefault(key, seconds)
        return seconds - started >= duration

    def evaluate(self, detections, zones, seconds):
        signature = tuple((zone.id, tuple(map(tuple, zone.points)), tuple(zone.detection_types),
                           getattr(zone, 'kind', 'roi')) for zone in zones)
        if (signature != self.signature or self.last_seconds is not None
                and (seconds < self.last_seconds or seconds - self.last_seconds > self.max_sample_gap)):
            self.reset()
        self.signature, self.last_seconds = signature, seconds

        def enabled_zones(kind):
            shape_kind = 'tripwire' if kind.startswith('tripwire_') else 'roi'
            return [zone for zone in zones if kind in zone.detection_types
                    and getattr(zone, 'kind', 'roi') == shape_kind]

        findings = []
        if 'intrusion' in self.detection_types:
            for person, zone in objects_in_zones(detections, enabled_zones('intrusion'), 'person'):
                findings.append(Finding('intrusion', person['track_id'], person['confidence'],
                                        zone.id, zone.name, evidence=[person]))
        if 'parking' in self.detection_types:
            findings.extend(self.parking.evaluate(detections, enabled_zones('parking'), seconds))
        ppe_types = self.detection_types & set(PPERule.items)
        if ppe_types:
            ppe_zones = [zone for zone in zones if getattr(zone, 'kind', 'roi') == 'roi'
                         and ppe_types.intersection(zone.detection_types)]
            findings.extend(self.ppe.evaluate(detections, ppe_zones, ppe_types))
        people = [item for item in detections if item['label'] == 'person'
                  and item.get('track_id') is not None and item['confidence'] >= .5]
        for kind in ('overcrowding', 'away_from_post', 'loitering'):
            if kind not in self.detection_types:
                continue
            observed_loiterers = set()
            for zone in enabled_zones(kind):
                occupants = [person for person in people if contains(ground_point(person['box']), zone.points)]
                if kind == 'loitering':
                    for person in occupants:
                        key = (kind, zone.id, person['track_id'])
                        observed_loiterers.add(key)
                        if self.timed(key, True, seconds, self.duration(kind, 30)):
                            findings.append(Finding(kind, person['track_id'], person['confidence'],
                                                    zone.id, zone.name, evidence=[person]))
                else:
                    threshold = self.settings.get(kind, {}).get('threshold', 5)
                    active = len(occupants) >= threshold if kind == 'overcrowding' else not occupants
                    if self.timed((kind, zone.id), active, seconds, self.duration(kind, 5 if kind == 'overcrowding' else 30)):
                        confidence = min((person['confidence'] for person in occupants), default=0)
                        findings.append(Finding(kind, 0, confidence, zone.id, zone.name, evidence=occupants))
            if kind == 'loitering':
                for key in list(self.timers):
                    if key[0] == kind and key not in observed_loiterers:
                        del self.timers[key]
        current_crossings = {}
        for kind, label in (('tripwire_person', 'person'), ('tripwire_vehicle', 'vehicle')):
            if kind not in self.detection_types:
                continue
            objects = [item for item in detections if item['label'] == label
                       and item.get('track_id') is not None and item['confidence'] >= .5]
            for zone in enabled_zones(kind):
                for subject in objects:
                    key = (kind, zone.id, subject['track_id'])
                    inside = contains(ground_point(subject['box']), zone.points)
                    previous, entered = self.crossings.get(key, (None, False))
                    entered = inside and (entered or previous is False)
                    current_crossings[key] = (inside, entered)
                    if entered:
                        findings.append(Finding(kind, subject['track_id'], subject['confidence'],
                                                zone.id, zone.name, evidence=[subject]))
        self.crossings = current_crossings
        return findings


class AlertGate:
    """Confirm three frames. Tripwires rearm on a new entry; other events cool down for 10s."""
    def __init__(self):
        self.state = {}

    def update(self, findings, now):
        active = {(f.kind, f.track_id, f.zone_id): f for f in findings}
        for key in list(self.state):
            if key not in active:
                count, last_seen, sent = self.state[key]
                if key[0].startswith('tripwire_') or now - last_seen >= 10:
                    del self.state[key]
                else:
                    self.state[key] = (0, last_seen, sent)
        emitted = []
        for key, finding in active.items():
            count, last_seen, sent = self.state.get(key, (0, now, False))
            if now - last_seen >= 10:
                count, sent = 0, False
            count += 1
            if count >= 3 and not sent:
                emitted.append(finding)
                sent = True
            self.state[key] = (count, now, sent)
        return emitted
