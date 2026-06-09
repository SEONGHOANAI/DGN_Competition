import pytest

from deep_gen.condition_encoder import ConditionEncoderSpec, make_condition_encoder


def test_condition_encoder_shape() -> None:
    torch = pytest.importorskip("torch")
    spec = ConditionEncoderSpec(
        num_actions=2,
        num_appearances=3,
        num_emotions=2,
        num_bbox_buckets=4,
        num_prototypes=5,
        cross_attention_dim=16,
        num_condition_tokens=2,
        hidden_dim=8,
    )
    encoder = make_condition_encoder(spec)
    output = encoder(torch.zeros((3, spec.input_dim)))

    assert tuple(output.shape) == (3, 2, 16)

