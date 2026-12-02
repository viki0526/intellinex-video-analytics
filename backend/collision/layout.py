"""Map source-normalized app ROIs to the letterboxed analysis frame."""
import numpy as np


class FrameLayout:
    def __init__(self, source_size, analysis_size):
        self.source_size = tuple(source_size)
        self.analysis_size = tuple(analysis_size)
        scale = min(analysis_size[0] / source_size[0], analysis_size[1] / source_size[1])
        self.width = min(analysis_size[0], round(source_size[0] * scale))
        self.height = min(analysis_size[1], round(source_size[1] * scale))
        self.left = (analysis_size[0] - self.width) // 2
        self.top = (analysis_size[1] - self.height) // 2

    def to_analysis(self, points):
        return ((np.asarray(points) * [self.width, self.height] + [self.left, self.top]) / self.analysis_size).tolist()

    def to_source(self, points):
        return np.clip((np.asarray(points) * self.analysis_size - [self.left, self.top]) / [self.width, self.height], 0, 1).tolist()

    def crop(self, frame):
        return frame[self.top:self.top + self.height, self.left:self.left + self.width]
