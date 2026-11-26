from sqlalchemy import select

from .db import DATA, Camera, Zone


def rectangle(left, top, right, bottom):
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def register_samples(session):
    demos = [
        ('Courtyard drive', 'courtyard.mp4', 'parking', 'Demo no-parking area',
         rectangle(.82, .04, 1, .22)),
        ('Interior entry', 'entrance.mp4', 'intrusion', 'Demo restricted area',
         rectangle(.32, .50, .80, .99)),
    ]
    for name, filename, kind, zone_name, points in demos:
        source = str(DATA / filename)
        if session.scalar(select(Camera.id).where(Camera.source == source)):
            continue
        if filename == 'courtyard.mp4':
            legacy = session.scalar(select(Camera).where(Camera.name == 'Construction sample',
                                                          Camera.source == str(DATA / 'sample.mp4')))
            if legacy:
                zones = list(session.scalars(select(Zone).where(Zone.camera_id == legacy.id)))
                if (len(zones) == 1 and zones[0].name == 'Sample monitoring area'
                        and zones[0].points == rectangle(.02, .02, .98, .98)
                    and legacy.detection_types in ([], ['hardhat'])
                    and zones[0].detection_types in ([], ['hardhat'])):
                    legacy.name, legacy.source, legacy.detection_types = name, source, [kind]
                    legacy.thumbnail = None
                    zones[0].name, zones[0].points, zones[0].detection_types = zone_name, points, [kind]
                    continue
        camera = Camera(name=name, source=source, detection_types=[kind])
        session.add(camera)
        session.flush()
        session.add(Zone(camera_id=camera.id, name=zone_name, points=points, detection_types=[kind]))
