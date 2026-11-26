import os
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import JSON, DateTime, Float, ForeignKey, LargeBinary, String, create_engine, inspect
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

DATA = Path(__file__).resolve().parents[2] / 'data'
DATA.mkdir(exist_ok=True)
url = os.getenv('DATABASE_URL', f'sqlite:///{DATA / "intellinex.db"}')
engine = create_engine(url, connect_args={'check_same_thread': False} if url.startswith('sqlite') else {})
Session = sessionmaker(engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class Camera(Base):
    __tablename__ = 'cameras'
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    source: Mapped[str] = mapped_column(String(2048))
    detection_types: Mapped[list[str]] = mapped_column(JSON, default=list)
    thumbnail: Mapped[bytes | None] = mapped_column(LargeBinary, deferred=True)
    location: Mapped[str] = mapped_column(String(200), default='')
    remark: Mapped[str] = mapped_column(String(2000), default='')
    event_settings: Mapped[dict] = mapped_column(JSON, default=dict)


class Zone(Base):
    __tablename__ = 'zones'
    id: Mapped[int] = mapped_column(primary_key=True)
    camera_id: Mapped[int] = mapped_column(ForeignKey('cameras.id'), index=True)
    name: Mapped[str] = mapped_column(String(100))
    points: Mapped[list] = mapped_column(JSON)
    detection_types: Mapped[list[str]] = mapped_column(JSON, default=list)
    kind: Mapped[str] = mapped_column(String(20), default='roi')


class Alert(Base):
    __tablename__ = 'alerts'
    id: Mapped[int] = mapped_column(primary_key=True)
    camera_id: Mapped[int] = mapped_column(ForeignKey('cameras.id'), index=True)
    zone_name: Mapped[str] = mapped_column(String(100))
    kind: Mapped[str] = mapped_column(String(80))
    track_id: Mapped[int]
    confidence: Mapped[float] = mapped_column(Float)
    video_seconds: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    snapshot: Mapped[bytes | None] = mapped_column(LargeBinary, deferred=True)
    plain_snapshot: Mapped[bytes | None] = mapped_column(LargeBinary, deferred=True)
    trigger_boxes: Mapped[list[dict]] = mapped_column(JSON, default=list, server_default='[]')
    review_label: Mapped[str | None] = mapped_column(String(7))


def initialize_database(target_engine=engine):
    with target_engine.begin() as connection:
        Base.metadata.create_all(connection)
        binary_type = LargeBinary().compile(dialect=connection.dialect)
        additions = {
            'cameras': {'detection_types': """JSON NOT NULL DEFAULT '[]'""",
                        'thumbnail': binary_type,
                        'location': "VARCHAR(200) NOT NULL DEFAULT ''",
                        'remark': "VARCHAR(2000) NOT NULL DEFAULT ''",
                        'event_settings': "JSON NOT NULL DEFAULT '{}'"},
            'zones': {'detection_types': """JSON NOT NULL DEFAULT '[]'""",
                      'kind': "VARCHAR(20) NOT NULL DEFAULT 'roi'"},
            'alerts': {'snapshot': binary_type,
                       'plain_snapshot': binary_type,
                       'trigger_boxes': "JSON NOT NULL DEFAULT '[]'",
                       'review_label': 'VARCHAR(7)'},
        }
        inspector = inspect(connection)
        for table, columns in additions.items():
            existing = {column['name'] for column in inspector.get_columns(table)}
            for column, definition in columns.items():
                if column not in existing:
                    connection.exec_driver_sql(f'ALTER TABLE {table} ADD COLUMN {column} {definition}')
