import copy
import json

import numpy as np
import pytest

from collision.image_risk import GroundArea, IMAGE_DEFAULTS, ImageRiskEngine


def area(points=None):
    return GroundArea({'points': points or [[.1,.1],[.9,.1],[.9,.9],[.1,.9]], 'reference_size':[1000,600]})


def actor(identity, label, x, y, velocity=(0,0), width=None, height=None, activity='unknown'):
    width = width or (80 if label != 'person' else 20)
    height = height or 80
    return {'track_id': identity, 'label': label, 'confidence': .9,
            'ground_anchor':[x/1000,y/600], 'box':[(x-width/2)/1000,(y-height)/600,(x+width/2)/1000,y/600],
            'activity':activity, 'fixture_velocity':velocity}


def sequence(actors, size=(1000,600)):
    engine=ImageRiskEngine(copy.deepcopy(IMAGE_DEFAULTS),size)
    out=None
    for t in np.arange(0,1.05,.1):
        items=[]
        for a in actors:
            x,y=np.array(a['fixture_velocity'])*t / [1000,600]
            items.append({**a,'ground_anchor':[a['ground_anchor'][0]+x,a['ground_anchor'][1]+y],
                          'box':(np.array(a['box'])+[x,y,x,y]).tolist()})
        out=engine.update(items,float(t))
    return out


def test_polygon_needs_no_measurements_and_supports_concave_ground_regions():
    polygon=area([[.1,.1],[.9,.1],[.9,.9],[.5,.9],[.5,.5],[.1,.5]])
    assert polygon.contains([.7,.7],[1000,600])
    assert not polygon.contains([.3,.7],[1000,600])
    assert polygon.contains([.1,.1],[1000,600])
    assert not hasattr(polygon,'matrix')
    with pytest.raises(ValueError,match='aspect'):polygon.contains([.5,.5],[100,100])


@pytest.mark.parametrize('points', [
    [[.1,.1],[.9,.9],[.9,.1],[.1,.9]],
    [[.1,.1],[.9,.1],[.1,.1]],
    [[.1,.1],[.2,.2],[.3,.3]],
    [[.1,.1],[1.1,.1],[.9,.9]],
    [[.1,.1],[float('nan'),.1],[.9,.9]],
])
def test_invalid_or_self_intersecting_polygons_cannot_enable_scoring(points):
    with pytest.raises(ValueError):area(points)


def test_membership_uses_feet_not_body_box_intersection():
    polygon=area([[.1,.1],[.9,.1],[.9,.5],[.1,.5]])
    outside=actor(1,'person',500,420,height=300)
    inside=actor(2,'person',500,270,height=200)
    selected=polygon.qualify([outside,inside],[1000,600])
    assert [a['track_id'] for a in selected]==[2]
    assert outside['inside_ground_area'] is False


@pytest.mark.parametrize('other',['person','car'])
def test_unit_free_approach_predicts_vehicle_person_and_vehicle_vehicle(other):
    tracks,candidates=sequence([actor(1,'car',100,300,(50,0)),actor(2,other,300,300)])
    assert len(candidates)==1
    assert 0 < candidates[0]['estimated_image_overlap_s'] <= 2.5
    assert candidates[0]['coordinate_units']=='image_pixels'
    assert 'position_m' not in tracks[0] and 'speed_mps' not in tracks[0]
    assert candidates[0]['geometry']=='image_plane_ground_proxies'
    json.dumps({'tracks':tracks,'candidates':candidates},allow_nan=False)


def test_objects_in_separate_ground_rois_are_not_compared():
    a = {**actor(1,'car',100,300,(50,0)), 'ground_region_ids': [1]}
    b = {**actor(2,'person',300,300), 'ground_region_ids': [2]}
    assert sequence([a,b])[1] == []
    b['ground_region_ids'] = [1,2]
    assert len(sequence([a,b])[1]) == 1


def test_stationary_maintenance_and_comoving_people_are_not_proximity_alarms():
    _, stationary=sequence([actor(1,'car',100,300),actor(2,'person',110,300,activity='maintenance')])
    assert stationary==[]
    _, moving=sequence([actor(1,'car',100,300,(50,0)),actor(2,'person',110,300,(50,0))])
    assert moving==[]


def test_safe_side_banksman_is_not_flagged_and_role_does_not_exempt_real_conflict():
    _,safe=sequence([actor(1,'car',100,300,(50,0)),actor(2,'person',250,390,activity='banksman')])
    assert safe==[]
    _,conflict=sequence([actor(1,'car',100,300,(50,0)),actor(2,'person',250,300,activity='banksman')])
    assert len(conflict)==1


def test_overlapping_image_bodies_with_separated_ground_contacts_are_not_a_conflict():
    _,conflict=sequence([actor(1,'car',100,300,(50,0),height=220),actor(2,'person',250,420,height=300)])
    assert conflict==[]


def test_predictions_are_invariant_to_analysis_image_resizing():
    actors=[actor(1,'car',100,300,(50,0)),actor(2,'person',300,300)]
    _,a=sequence(actors,(1000,600));_,b=sequence(actors,(2000,1200))
    assert a[0]['estimated_image_overlap_s']==pytest.approx(b[0]['estimated_image_overlap_s'],abs=.05)


def test_crossing_paths_need_overlap_at_the_same_time():
    a=actor(1,'car',100,300,(100,0),width=20,height=20)
    _,safe=sequence([a,actor(2,'car',300,50,(0,100),width=20,height=20)])
    assert safe==[]
    _,conflict=sequence([a,actor(2,'car',300,100,(0,100),width=20,height=20)])
    assert len(conflict)==1
