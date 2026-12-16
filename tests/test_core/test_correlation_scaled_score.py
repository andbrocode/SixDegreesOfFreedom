"""The CCmax search score uses the same cutoff as a correlation."""
import math

import numpy as np

from sixdegrees.sixdegrees import correlation_scaled_score


def test_scaled_score_equals_the_correlation_when_the_motion_is_transverse():
    assert correlation_scaled_score(0.82, 1.0) == 0.82
    assert correlation_scaled_score(-0.82, 0.95) == -0.82


def test_scaled_score_follows_the_transverse_fraction_when_that_is_smaller():
    # The product 0.9 * 0.4 = 0.36 is not a correlation cutoff.
    # The scaled magnitude is 0.4, so cc_threshold = 0.7 rejects it
    # for the same reason it would reject a correlation of 0.4.
    assert correlation_scaled_score(0.9, 0.4) == 0.4
    assert correlation_scaled_score(-0.9, 0.4) == -0.4


def test_scaled_score_is_unchanged_by_a_fraction_above_one():
    assert correlation_scaled_score(0.6, 1.4) == 0.6


def test_scaled_score_is_nan_when_an_input_is_not_finite():
    assert math.isnan(correlation_scaled_score(np.nan, 0.5))
    assert math.isnan(correlation_scaled_score(0.5, np.inf))
