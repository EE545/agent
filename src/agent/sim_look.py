"""Simulated look(): a recorded sign photo chosen by where the car is.

The sim has no camera, so CarWorld calls this instead of the car's Capture
service. Keys match FakeWorld's: a station name, or (station, approach) for a
sign that only faces one approach. A car stopped between stations sees no sign.
"""


class SimPhotos(object):
    def __init__(self, signs, default_photo):
        """signs: {station or (station, approach): image path or canned read}"""
        self.signs = dict(signs)
        self.default_photo = default_photo

    def __call__(self, at, approach, at_station):
        if not at_station:
            return self.default_photo
        return self.signs.get((at, approach),
                              self.signs.get(at, self.default_photo))
