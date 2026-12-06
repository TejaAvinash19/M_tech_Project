import numpy as np

from rppg.skin import average_rgb_frames, skin_mask


def test_skin_mask_accepts_valid_8_bit_pixel():
    pixel = np.array([150, 100, 30])
    assert bool(skin_mask(pixel)[()])


def test_skin_mask_rejects_strict_threshold_boundaries():
    assert not bool(skin_mask(np.array([95, 100, 30]))[()])
    assert not bool(skin_mask(np.array([150, 40, 30]))[()])
    assert not bool(skin_mask(np.array([150, 100, 20]))[()])
    assert not bool(skin_mask(np.array([150, 135, 30]))[()])
    assert not bool(skin_mask(np.array([120, 105, 105]))[()])
    assert not bool(skin_mask(np.array([100, 120, 30]))[()])
    assert not bool(skin_mask(np.array([120, 90, 130]))[()])


def test_12_bit_thresholds_are_scaled():
    assert bool(skin_mask(np.array([150 * 16, 100 * 16, 30 * 16]), 12)[()])
    boundary_pixels = (
        [95, 100, 30],
        [150, 40, 30],
        [150, 100, 20],
        [120, 105, 105],
        [150, 135, 30],
        [100, 120, 30],
        [120, 90, 130],
    )
    for pixel in boundary_pixels:
        assert not bool(skin_mask(np.array(pixel) * 16, 12)[()])


def test_rgb_frame_averaging_tracks_empty_skin_frames():
    frames = np.array(
        [
            [
                [[150, 100, 30], [160, 120, 40]],
                [[30, 20, 10], [150, 100, 30]],
            ],
            [
                [[30, 20, 10], [30, 20, 10]],
                [[30, 20, 10], [30, 20, 10]],
            ],
        ],
        dtype=np.uint8,
    )

    traces, valid = average_rgb_frames(frames)

    np.testing.assert_allclose(traces[0], [153.333333, 106.666667, 33.333333])
    assert np.isnan(traces[1]).all()
    np.testing.assert_array_equal(valid, [True, False])
