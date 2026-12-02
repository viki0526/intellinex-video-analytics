from types import SimpleNamespace

from app.rules import AlertGate, CameraRules, Finding, PPERule, contains


def test_polygon():
    polygon = [[.1, .1], [.9, .1], [.9, .9], [.1, .9]]
    assert contains((.5, .5), polygon)
    assert contains((.1, .4), polygon)
    assert not contains((.99, .5), polygon)


def test_zone_and_uncertainty():
    zone = SimpleNamespace(id=1, name='Work area', points=[[0, 0], [1, 0], [1, 1], [0, 1]])
    person = {'label': 'person', 'track_id': 4, 'box': [.2, .2, .6, .8], 'confidence': .9}
    missing = {'label': 'no-hardhat', 'box': [.3, .2, .5, .3], 'confidence': .9}
    rule = PPERule()
    assert not rule.evaluate([person], [zone], {'hardhat'})
    assert person['helmet_status'] == 'uncertain'
    assert not rule.evaluate([person, missing], [], {'hardhat'})
    assert len(rule.evaluate([person, missing], [zone], {'hardhat'})) == 1
    helmet = {**missing, 'label': 'hardhat'}
    assert not rule.evaluate([person, missing, helmet], [zone], {'hardhat'})
    assert not rule.evaluate([{**person, 'confidence': .3}, missing], [zone], {'hardhat'})
    assert not rule.evaluate([person, {**person, 'track_id': 5}, missing], [zone], {'hardhat'})
    zone.points = [[0, 0], [.1, 0], [.1, .1], [0, .1]]
    assert not rule.evaluate([person, missing], [zone], {'hardhat'})


def test_missing_safety_vest_only_fires_in_enabled_roi():
    zone = property_zone(1, ['safety_vest'])
    person = {'label': 'person', 'track_id': 4, 'box': [.2, .2, .6, .8], 'confidence': .9}
    missing = {'label': 'no-safety vest', 'box': [.3, .35, .5, .55], 'confidence': .9}
    present = {**missing, 'label': 'safety vest'}
    rules = CameraRules(['safety_vest'])

    finding = rules.evaluate([person, missing], [zone], 0)
    assert [(item.kind, item.zone_id) for item in finding] == [('safety_vest', 1)]
    assert person['vest_status'] == 'missing'
    assert rules.evaluate([person, missing, present], [zone], .2) == []
    assert rules.evaluate([person, missing], [property_zone(2, [])], .4) == []


def test_crowded_workers_each_receive_their_own_missing_helmet():
    zone = property_zone(1, ['hardhat'])
    people = [
        {'label': 'person', 'track_id': 1, 'box': [.12, .12, .52, .95], 'confidence': .9},
        {'label': 'person', 'track_id': 2, 'box': [.3, .14, .7, .95], 'confidence': .9},
    ]
    heads = [
        {'label': 'no-hardhat', 'box': [.24, .15, .36, .23], 'confidence': .9},
        {'label': 'no-hardhat', 'box': [.44, .16, .56, .25], 'confidence': .9},
    ]
    findings = PPERule().evaluate(people + heads, [zone], {'hardhat'})
    assert [(f.track_id, f.evidence) for f in findings] == [(1, [heads[0]]), (2, [heads[1]])]


def test_weak_overlapping_person_does_not_veto_a_clear_worker():
    zone = property_zone(1, ['hardhat'])
    person = {'label': 'person', 'track_id': 1, 'box': [.2, .2, .6, .8], 'confidence': .9}
    weak = {**person, 'track_id': 2, 'confidence': .3}
    head = {'label': 'no-hardhat', 'box': [.3, .2, .5, .3], 'confidence': .9}
    findings = PPERule().evaluate([person, weak, head], [zone], {'hardhat'})
    assert [f.track_id for f in findings] == [1]
    assert weak['helmet_status'] == 'uncertain'

def test_confirmation_dedup_and_reentry():
    gate = AlertGate()
    f = Finding('hardhat', 1, .9, 1, 'A')
    assert gate.update([f], 0) == []
    assert gate.update([f], .2) == []
    assert gate.update([f], .4) == [f]
    assert gate.update([f], .6) == []
    assert gate.update([], 1) == []
    assert gate.update([f], 2) == []
    gate.update([], 13)
    assert gate.update([f], 14) == []
    assert gate.update([f], 15) == []
    assert gate.update([f], 16) == [f]


def test_confirmation_requires_consecutive_frames():
    gate = AlertGate()
    f = Finding('hardhat', 1, .9, 1, 'A')
    gate.update([f], 0)
    gate.update([f], .2)
    gate.update([], .4)
    assert not gate.update([f], .6)
    assert not gate.update([f], .8)
    assert gate.update([f], 1) == [f]


def property_zone(identifier, detection_types):
    return SimpleNamespace(id=identifier, name='Property zone', detection_types=detection_types,
                           points=[[0, 0], [.85, 0], [.85, 1], [0, 1]])


def test_intrusion_uses_person_ground_point_and_enabled_zone():
    gate = AlertGate()
    rules = CameraRules(['intrusion'])
    restricted = property_zone(1, ['intrusion'])
    parking = property_zone(2, ['parking'])
    person = {'label': 'person', 'track_id': 8, 'confidence': .93, 'box': [.3, .4, .6, .8]}
    vehicle = {**person, 'track_id': 9, 'label': 'vehicle'}
    assert rules.evaluate([vehicle], [restricted], 0) == []
    assert rules.evaluate([person], [parking], 0) == []
    assert rules.evaluate([{**person, 'box': [.84, .4, .99, .8]}], [restricted], 0) == []
    emitted = []
    for tick in range(8):
        emitted += gate.update(rules.evaluate([person], [restricted, parking], tick), tick)
    assert emitted == [Finding('intrusion', 8, .93, 1, 'Property zone')]


def test_stationary_parking_requires_continuous_dwell_and_confirmation():
    gate = AlertGate()
    rules = CameraRules(['intrusion', 'parking'])
    zone = property_zone(2, ['parking'])
    vehicle = {'label': 'vehicle', 'track_id': 4, 'confidence': .92, 'box': [.1, .3, .3, .6]}
    emitted = []
    for second in range(15):
        findings = rules.evaluate([vehicle], [zone], second)
        assert bool(findings) == (second >= 10)
        emitted += gate.update(findings, second)
    assert emitted == [Finding('parking', 4, .92, 2, 'Property zone')]
    assert rules.evaluate([], [zone], 15) == []
    assert rules.evaluate([vehicle], [zone], 16) == []


def test_driving_and_observation_gaps_restart_parking_dwell():
    rules = CameraRules(['parking'])
    zone = property_zone(2, ['parking'])
    vehicle = {'label': 'vehicle', 'track_id': 4, 'confidence': .92, 'box': [.1, .3, .2, .5]}
    for second in range(13):
        moving = {**vehicle, 'box': [.1 + second * .03, .3, .2 + second * .03, .5]}
        assert rules.evaluate([moving], [zone], second) == []
    for second in range(13, 20):
        assert rules.evaluate([moving], [zone], second) == []
    assert rules.evaluate([moving], [zone], 31) == []
    for second in range(32, 41):
        assert rules.evaluate([moving], [zone], second) == []
    assert len(rules.evaluate([moving], [zone], 41)) == 1


def test_live_dwell_and_confirmation_span_five_second_samples_and_reset_on_a_gap():
    kinds = ['parking', 'loitering']
    zone = property_zone(2, kinds)
    rules = CameraRules(kinds, {'loitering': {'duration_seconds': 10}}, sample_interval=5)
    gate = AlertGate()
    person = {'label': 'person', 'track_id': 1, 'confidence': .9, 'box': [.2, .2, .4, .7]}
    vehicle = {**person, 'label': 'vehicle', 'track_id': 2}
    for seconds in (0, 5.1, 10.2, 15.3, 20.4):
        findings = rules.evaluate([person, vehicle], [zone], seconds)
        assert {f.kind for f in findings} == (set(kinds) if seconds >= 10 else set())
        confirmed = gate.update(findings, seconds)
        assert {f.kind for f in confirmed} == (set(kinds) if seconds == 20.4 else set())
    assert rules.evaluate([person, vehicle], [zone], 31) == []


def test_hardhat_runs_only_in_enabled_area():
    rules = CameraRules(['intrusion', 'hardhat'])
    restricted = property_zone(1, ['intrusion'])
    work = property_zone(2, ['hardhat'])
    person = {'label': 'person', 'track_id': 1, 'confidence': .9, 'box': [.2, .2, .6, .8]}
    head = {'label': 'no-hardhat', 'box': [.3, .2, .5, .3], 'confidence': .9}
    findings = rules.evaluate([person, head], [restricted, work], 0)
    assert [(item.kind, item.zone_id) for item in findings] == [('intrusion', 1), ('hardhat', 2)]
    assert rules.evaluate([person, {**head, 'label': 'hardhat'}], [work], 0) == []


def test_tripwire_requires_observed_entry_and_reconfirms_after_exit():
    zone = property_zone(3, ['tripwire_person', 'tripwire_vehicle'])
    zone.kind = 'tripwire'
    rules = CameraRules(zone.detection_types)
    inside = {'label': 'person', 'track_id': 11, 'confidence': .9, 'box': [.3, .2, .5, .8]}
    outside = {**inside, 'box': [.9, .2, 1, .8]}
    assert rules.evaluate([inside], [zone], 0) == []
    assert rules.evaluate([inside], [zone], .2) == []
    assert rules.evaluate([outside], [zone], .4) == []
    gate = AlertGate()
    assert not gate.update(rules.evaluate([inside], [zone], .6), .6)
    assert not gate.update(rules.evaluate([inside], [zone], .8), .8)
    assert gate.update(rules.evaluate([inside], [zone], 1), 1)[0].kind == 'tripwire_person'
    assert not gate.update(rules.evaluate([inside], [zone], 1.2), 1.2)
    assert not gate.update(rules.evaluate([outside], [zone], 1.4), 1.4)
    assert not gate.update(rules.evaluate([inside], [zone], 1.6), 1.6)
    assert not gate.update(rules.evaluate([inside], [zone], 1.8), 1.8)
    assert gate.update(rules.evaluate([inside], [zone], 2), 2)[0].kind == 'tripwire_person'
    assert rules.evaluate([], [zone], 2.2) == []
    assert rules.evaluate([inside], [zone], 2.4) == []
    assert rules.evaluate([{**outside, 'label': 'vehicle'}], [zone], 2.6) == []
    assert rules.evaluate([{**inside, 'label': 'vehicle'}], [zone], 2.8)[0].kind == 'tripwire_vehicle'


def test_crowd_and_absence_require_continuous_duration_and_reset():
    zone = property_zone(1, ['overcrowding', 'away_from_post'])
    settings = {'overcrowding': {'threshold': 2, 'duration_seconds': 1},
                'away_from_post': {'duration_seconds': 1}}
    rules = CameraRules(zone.detection_types, settings)
    people = [{'label': 'person', 'track_id': identity, 'confidence': .9, 'box': [.3, .2, .5, .8]}
              for identity in (1, 2)]
    assert rules.evaluate(people, [zone], 0) == []
    assert rules.evaluate(people, [zone], .5) == []
    assert rules.evaluate(people[:1], [zone], 1) == []
    assert rules.evaluate(people, [zone], 1.5) == []
    crowd = rules.evaluate(people, [zone], 2.5)
    assert len(crowd) == 1 and crowd[0].kind == 'overcrowding' and crowd[0].track_id == 0
    assert crowd[0].evidence == people
    assert rules.evaluate([], [zone], 3) == []
    absence = rules.evaluate([], [zone], 4)[0]
    assert absence.kind == 'away_from_post'
    assert absence.evidence == []
    assert rules.evaluate(people[:1], [zone], 4.2) == []
    assert rules.evaluate([], [zone], 4.4) == []
    assert rules.evaluate([], [zone], 8) == []


def test_loitering_resets_when_person_leaves_or_polygon_changes():
    zone = property_zone(2, ['loitering'])
    rules = CameraRules(['loitering'], {'loitering': {'duration_seconds': 1}})
    person = {'label': 'person', 'track_id': 1, 'confidence': .9, 'box': [.3, .2, .5, .8]}
    assert rules.evaluate([person], [zone], 0) == []
    assert rules.evaluate([], [zone], .5) == []
    assert rules.evaluate([person], [zone], 1) == []
    assert rules.evaluate([person], [zone], 2)[0].kind == 'loitering'
    zone.points[1][0] = .8
    assert rules.evaluate([person], [zone], 2.2) == []
    assert rules.evaluate([person], [zone], .1) == []
