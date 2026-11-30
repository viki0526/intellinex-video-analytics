"""Use the app's YOLO decoder when running the standalone capture and review tools."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.yolo import YoloDetector as Detector, canonical_label

__all__ = ['Detector', 'canonical_label']
