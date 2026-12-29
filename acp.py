"""Additive alignment with split conformal calibration."""

import numpy as np


def fit_acp(frozen, correction, x_fit, y_fit, x_cal, y_cal, alpha=0.1):
    """Fit a residual learner, then calibrate it. The frozen callable returns a 1D vector."""
    if not 0 < alpha < 1 or len(y_cal) == 0:
        raise ValueError("Use 0 < alpha < 1 and a nonempty calibration set.")
    correction.fit(x_fit, y_fit - frozen(x_fit))

    def center(x):
        return frozen(x) + correction.predict(x)

    scores = np.abs(y_cal - center(x_cal))
    rank = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    radius = np.inf if rank > len(scores) else np.partition(scores, rank - 1)[rank - 1]

    def interval(x):
        mid = center(x)
        return mid - radius, mid + radius

    return interval
