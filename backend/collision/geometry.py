"""Measured flat-ground projection. Never infer body yaw from a motion vector."""
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np


class Calibration:
    def __init__(self, value):
        self.value = value
        image = np.asarray(value['image_points'], dtype=float)
        world = np.asarray(value['world_points_m'], dtype=float)
        if (image.ndim != 2 or image.shape[1] != 2 or image.shape != world.shape or len(image) < 4
                or not np.isfinite(image).all() or not np.isfinite(world).all()
                or (image < 0).any() or (image > 1).any()):
            raise ValueError('Supply at least four corresponding normalized image points and measured ground points in metres')
        self.reference_size = tuple(value['reference_size'])
        if len(self.reference_size) != 2 or any(not isinstance(x, int) or isinstance(x, bool) or x < 64 for x in self.reference_size):
            raise ValueError('reference_size needs the actual reference image width and height')
        self.intrinsics = value.get('intrinsics')
        image_fit = self.undistort(image)
        if np.linalg.matrix_rank(np.column_stack((image_fit, np.ones(len(image))))) < 3:
            raise ValueError('Ground points cannot be collinear')
        if cv2.contourArea(cv2.convexHull(world.astype(np.float32))) < 1e-3:
            raise ValueError('Measured ground points must enclose a physical area')
        self.matrix, _ = cv2.findHomography(image_fit, world, 0)
        if self.matrix is None or not np.isfinite(self.matrix).all() or np.linalg.cond(self.matrix) > 1e10:
            raise ValueError('Calibration is degenerate. Spread ground points over the monitored area')
        self.coverage = np.asarray(value.get('coverage_polygon', cv2.convexHull(image.astype(np.float32)).reshape(-1, 2)), dtype=np.float32)
        if self.coverage.ndim != 2 or self.coverage.shape[1] != 2 or len(self.coverage) < 3 or not np.isfinite(self.coverage).all() or (self.coverage < 0).any() or (self.coverage > 1).any() or cv2.contourArea(self.coverage) < 1e-5:
            raise ValueError('Calibration coverage must be a nondegenerate normalized polygon')
        hull = cv2.convexHull(image.astype(np.float32))
        if not cv2.isContourConvex(self.coverage) or any(cv2.pointPolygonTest(hull, tuple(map(float, point)), False) < -1e-6 for point in self.coverage):
            raise ValueError('Coverage must be convex and contained in the surveyed ground-point hull')
        denominators = np.column_stack((self.coverage, np.ones(len(self.coverage)))) @ self.matrix[2]
        if np.any(np.abs(denominators) < 1e-8) or np.min(denominators) < 0 < np.max(denominators):
            raise ValueError('Calibration projects a horizon through the surveyed area. Check point correspondences')
        predicted = cv2.perspectiveTransform(image_fit[None], self.matrix)[0]
        self.fit_error_m = float(np.sqrt(np.mean(np.sum((predicted - world) ** 2, axis=1))))
        if self.fit_error_m > value.get('max_fit_error_m', .25):
            raise ValueError('Ground-point fit error exceeds the calibration tolerance')
        # Four points fit exactly even if their physical measurements are wrong.
        self.validation_note = 'Four-point fit is not an independent accuracy check' if len(image) == 4 else 'Validate distances on independent surveyed points'
        self.id = hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()

    @classmethod
    def load(cls, path):
        path = Path(path)
        return cls(json.loads(path.read_text())) if path.exists() else None

    def undistort(self, points):
        if self.intrinsics is None:
            return np.asarray(points, dtype=float)
        matrix = np.asarray(self.intrinsics['matrix'], dtype=float)
        distortion = np.asarray(self.intrinsics['distortion'], dtype=float)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or matrix[0, 0] <= 0 or matrix[1, 1] <= 0 or not np.isfinite(distortion).all():
            raise ValueError('Invalid camera intrinsics')
        pixels = np.asarray(points, dtype=float) * self.reference_size
        return cv2.undistortPoints(pixels.reshape(-1, 1, 2), matrix, distortion).reshape(-1, 2)

    def project(self, point, image_size):
        if abs(image_size[0] / image_size[1] - self.reference_size[0] / self.reference_size[1]) > .01:
            raise ValueError('Reference and analysis image aspect ratios differ. Recalibrate')
        if cv2.pointPolygonTest(self.coverage, tuple(map(float, point)), False) < 0:
            return None  # Do not extrapolate outside the surveyed ground patch.
        p = self.undistort([point])[0]
        homogeneous = self.matrix @ np.array([*p, 1.0])
        if abs(homogeneous[2]) < 1e-8:
            return None
        result = homogeneous[:2] / homogeneous[2]
        return result if np.isfinite(result).all() else None


def circle_entry(relative_position, relative_velocity, radius, horizon):
    p, v = np.asarray(relative_position), np.asarray(relative_velocity)
    c = float(p @ p) - radius ** 2
    if c <= 0:
        return 0.0
    a, b = float(v @ v), 2 * float(p @ v)
    discriminant = b * b - 4 * a * c
    if a < 1e-10 or discriminant < 0:
        return None
    t = (-b - math.sqrt(discriminant)) / (2 * a)
    return t if 0 <= t <= horizon else None


def rectangle(center, heading, dimensions, margin=0):
    length, width = np.asarray(dimensions) / 2 + margin
    local = np.array([[-length, -width], [length, -width], [length, width], [-length, width]])
    c, s = math.cos(heading), math.sin(heading)
    return local @ np.array([[c, s], [-s, c]]) + center


def polygons_overlap(a, b):
    for polygon in (a, b):
        for edge in np.roll(polygon, -1, axis=0) - polygon:
            axis = np.array([-edge[1], edge[0]])
            pa, pb = a @ axis, b @ axis
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True


def circle_rectangle_overlap(center, radius, box_center, heading, dimensions):
    c, s = math.cos(heading), math.sin(heading)
    local = (center - box_center) @ np.array([[c, -s], [s, c]])
    closest = np.clip(local, -np.asarray(dimensions) / 2, np.asarray(dimensions) / 2)
    return float(np.linalg.norm(local - closest)) <= radius
