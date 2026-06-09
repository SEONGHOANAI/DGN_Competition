import json

from deep_gen.generate import _merge_rank_manifests, _sample_conditions_for_indices
from deep_gen.utils import write_jsonl


def _toy_priors() -> dict:
    return {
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


def test_sample_conditions_for_indices_matches_global_sequence() -> None:
    full = _sample_conditions_for_indices(
        _toy_priors(),
        seed=42,
        num_images=4,
        indices={0, 1, 2, 3},
    )
    sharded = _sample_conditions_for_indices(
        _toy_priors(),
        seed=42,
        num_images=4,
        indices={1, 3},
    )

    assert sharded[1] == full[1]
    assert sharded[3] == full[3]
    assert set(sharded) == {1, 3}


def test_merge_rank_manifests_sorts_by_global_index(tmp_path) -> None:
    write_jsonl(tmp_path / "manifest_rank0.jsonl", [{"index": 2}, {"index": 0}])
    write_jsonl(tmp_path / "manifest_rank1.jsonl", [{"index": 3}, {"index": 1}])

    count = _merge_rank_manifests(tmp_path, world_size=2)

    assert count == 4
    with (tmp_path / "manifest.jsonl").open("r", encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    assert [row["index"] for row in rows] == [0, 1, 2, 3]
