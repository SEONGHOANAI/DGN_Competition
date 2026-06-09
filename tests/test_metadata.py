from deep_gen.metadata import deterministic_frame_times, emotion_at_time


def test_deterministic_frame_times_midpoint() -> None:
    assert deterministic_frame_times(10.0, 14.0, 1) == [12.0]
    assert deterministic_frame_times(10.0, 14.0, 3) == [11.0, 12.0, 13.0]


def test_segmented_emotion_resolution() -> None:
    labels = [
        {"emotion": "neutral", "start_sec": 0.0, "end_sec": 0.5},
        {"emotion": "happy", "start_sec": 0.6, "end_sec": 2.0},
    ]

    assert emotion_at_time(labels, 0.25) == "neutral"
    assert emotion_at_time(labels, 1.0) == "happy"
    assert emotion_at_time("sadness", 1.0) == "sadness"

