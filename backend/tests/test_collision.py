import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from collision.config import DEFAULTS
from collision.geometry import Calibration, circle_entry, rectangle
from collision.risk import CandidateGate, RiskEngine


@pytest.fixture
def settings():
    value = copy.deepcopy(DEFAULTS['risk'])
    value.update(position_uncertainty_m=.01, velocity_uncertainty_mps=.01, margin_m=.05)
    return value


def observation(identity, label, position, velocity=(0,0), heading=0, activity='unknown'):
    return {'track_id': identity, 'label': label, 'position_m': list(position),
            'ground_anchor_kind': 'ground_center', 'body_heading_rad': heading if label != 'person' else None,
            'dimensions_m': [2,1] if label != 'person' else None, 'activity': activity, 'velocity': velocity}


def sequence(engine, actors, seconds=1):
    result = None
    for t in np.arange(0, seconds + .05, .1):
        values = [{**a, 'position_m': (np.array(a['position_m']) + np.array(a['velocity']) * t).tolist()} for a in actors]
        result = engine.update(values, float(t))
    return result


def test_calibration_projects_measured_metres_and_never_extrapolates():
    c = Calibration({'image_points': [[.1,.1],[.9,.1],[.9,.9],[.1,.9]],
                     'world_points_m': [[0,0],[20,0],[20,10],[0,10]], 'reference_size': [960,540]})
    assert c.project([.5,.5], [960,540]) == pytest.approx([10,5])
    assert c.project([.01,.5], [960,540]) is None
    with pytest.raises(ValueError, match='aspect'):
        c.project([.5,.5], [640,480])
    assert 'not an independent' in c.validation_note


def test_collinear_calibration_cannot_enable_metric_risk():
    with pytest.raises(ValueError, match='collinear'):
        Calibration({'image_points': [[0,0],[.2,.2],[.5,.5],[1,1]],
                     'world_points_m': [[0,0],[1,0],[1,1],[0,1]], 'reference_size': [960,540]})


def test_calibration_rejects_extrapolated_coverage_and_folded_point_correspondences():
    with pytest.raises(ValueError, match='contained'):
        Calibration({'image_points': [[.2,.2],[.8,.2],[.8,.8],[.2,.8]],
                     'world_points_m': [[0,0],[1,0],[1,1],[0,1]], 'reference_size': [960,540],
                     'coverage_polygon': [[0,0],[1,0],[1,1],[0,1]]})
    with pytest.raises(ValueError, match='horizon'):
        Calibration({'image_points': [[0,0],[1,0],[1,1],[0,1]],
                     'world_points_m': [[0,0],[1,0],[0,1],[1,1]], 'reference_size': [960,540]})


def test_vehicle_person_and_vehicle_vehicle_conflicts_are_predicted_before_contact(settings):
    for label in ('person','car'):
        _, risks = sequence(RiskEngine(settings), [observation(1,'car',[0,0],[2,0]), observation(2,label,[8,0])])
        assert len(risks) == 1
        assert 0 < risks[0]['time_to_envelope_overlap_s'] < 4
        assert risks[0]['kind'] == ('vehicle_person' if label == 'person' else 'vehicle_vehicle')


def test_stationary_maintenance_and_parallel_co_movement_do_not_trigger(settings):
    _, stationary = sequence(RiskEngine(settings), [observation(1,'car',[0,0]), observation(2,'person',[.5,0],activity='maintenance')])
    assert stationary == []
    _, parallel = sequence(RiskEngine(settings), [observation(1,'car',[0,0],[2,0]), observation(2,'person',[.5,0],[2,0])])
    assert parallel == []


def test_safe_banksman_does_not_trigger_but_role_never_hides_a_conflict(settings):
    _, safe = sequence(RiskEngine(settings), [observation(1,'car',[0,0],[2,0]), observation(2,'person',[6,4],activity='banksman')])
    assert safe == []
    _, danger = sequence(RiskEngine(settings), [observation(1,'car',[0,0],[2,0]), observation(2,'person',[6,0],activity='banksman')])
    assert len(danger) == 1


def test_paths_crossing_at_different_times_are_not_a_collision(settings):
    _, risks = sequence(RiskEngine(settings), [observation(1,'car',[0,0],[3,0]), observation(2,'car',[6,-10],[0,3],heading=math.pi/2)])
    assert risks == []


def test_reversing_direction_is_independent_of_body_orientation(settings):
    tracks, risks = sequence(RiskEngine(settings), [observation(1,'car',[8,0],[-2,0],heading=0), observation(2,'person',[1,0])])
    assert len(risks) == 1
    assert tracks[0]['body_heading_rad'] == 0
    assert abs(tracks[0]['motion_heading_rad']) == pytest.approx(math.pi)


def test_explicit_rotating_footprint_can_conflict_without_center_translation(settings):
    vehicle = observation(1,'car',[0,0])
    vehicle.update(dimensions_m=[4,1],yaw_rate_radps=.5)
    _, risks=sequence(RiskEngine(settings),[vehicle,observation(2,'person',[0,1.8])])
    assert risks and risks[0]['geometry']=='oriented_ground_footprints'


def test_unobserved_yaw_is_marked_approximate_and_never_fabricated(settings):
    car = observation(1,'car',[0,0],[2,0],heading=None)
    car['ground_anchor_kind'] = 'approximate_visible_contact'
    tracks, risks = sequence(RiskEngine(settings), [car, observation(2,'person',[7,0])])
    assert tracks[0]['body_heading_rad'] is None
    assert risks[0]['geometry'] == 'approximate_ground_contact_envelopes'
    assert risks[0]['operational_warning_sent'] is False


def test_stale_gap_and_time_rewind_discard_motion_history(settings):
    engine = RiskEngine(settings)
    sequence(engine,[observation(1,'car',[0,0],[2,0]),observation(2,'person',[6,0])])
    tracks, risks = engine.update([observation(1,'car',[10,0])],10)
    assert risks == [] and tracks[0]['motion_ready'] is False
    tracks, risks = engine.update([observation(1,'car',[0,0])],0)
    assert risks == [] and tracks[0]['motion_ready'] is False


def test_gate_requires_continuity_deduplicates_and_recovers_after_rewind(settings):
    gate = CandidateGate(settings);candidate={'pair':[1,2]}
    assert gate.update([candidate],0)==[]
    assert gate.update([candidate],.1)==[]
    assert gate.update([candidate],.2)==[candidate]
    assert gate.update([candidate],.3)==[]
    assert gate.update([candidate],0)==[]
    assert gate.update([candidate],.2)==[candidate]


def test_time_to_collision_is_not_distance_divided_by_speed_of_one_actor():
    assert circle_entry([10,0],[-2,0],2,5)==pytest.approx(4)
    assert circle_entry([10,0],[2,0],2,5) is None
    assert circle_entry([10,10],[-2,0],2,10) is None
