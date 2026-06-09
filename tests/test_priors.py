import numpy as np

from deep_gen.priors import rare_class_confidence, sample_condition


def test_rare_class_confidence() -> None:
    assert rare_class_confidence(0, 20.0) == 0.0
    assert rare_class_confidence(20, 20.0) == 0.5


def test_condition_sampling_is_deterministic() -> None:
    priors = {
        "p_action": {"talk": 1.0},
        "p_appearance_given_action": {"talk": {"male": 1.0}},
        "p_emotion_given_action_appearance": {"talk|male": {"neutral": 1.0}},
        "p_emotion": {"neutral": 1.0},
        "p_bbox_given_action": {"talk": {"x1_y1_medium": 1.0}},
        "p_bbox_bucket": {"x1_y1_medium": 1.0},
        "bbox_stats": {
            "x1_y1_medium": {
                "mean": [0.5, 0.4, 0.56, 0.8, 0.3, 0.7],
                "std": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "count": 10,
            }
        },
    }

    first = sample_condition(priors, np.random.default_rng(123))
    second = sample_condition(priors, np.random.default_rng(123))

    assert first == second
    assert first["action"] == "talk"
    assert first["emotion"] == "neutral"

