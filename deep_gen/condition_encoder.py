"""Prototype-aware conditioning module for Stable Diffusion cross-attention."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ConditionEncoderSpec:
    num_actions: int
    num_appearances: int
    num_emotions: int
    num_bbox_buckets: int
    num_prototypes: int
    cross_attention_dim: int = 768
    num_condition_tokens: int = 8
    hidden_dim: int = 512

    @property
    def input_dim(self) -> int:
        """Flat condition feature dimension."""

        bbox_dim = 6
        prior_dim = 4
        return (
            self.num_actions
            + self.num_appearances
            + self.num_emotions
            + self.num_bbox_buckets
            + self.num_prototypes
            + bbox_dim
            + prior_dim
        )


def require_torch() -> Any:
    """Import torch with a clear error message."""

    try:
        import torch
    except ImportError as error:
        raise RuntimeError("This command requires torch. Install requirements.txt first.") from error
    return torch


def build_condition_encoder_class() -> type:
    """Create the torch module class lazily so non-training CLIs import cleanly."""

    torch = require_torch()
    nn = torch.nn

    class PrototypeConditionEncoder(nn.Module):
        """Map structured labels, bbox features, and prototype scores to extra tokens."""

        def __init__(self, spec: ConditionEncoderSpec) -> None:
            super().__init__()
            self.spec = spec
            self.net = nn.Sequential(
                nn.Linear(spec.input_dim, spec.hidden_dim),
                nn.SiLU(),
                nn.LayerNorm(spec.hidden_dim),
                nn.Linear(spec.hidden_dim, spec.hidden_dim),
                nn.SiLU(),
                nn.Linear(spec.hidden_dim, spec.num_condition_tokens * spec.cross_attention_dim),
            )

        def forward(self, features: Any) -> Any:
            batch_size = features.shape[0]
            tokens = self.net(features)
            return tokens.view(
                batch_size,
                self.spec.num_condition_tokens,
                self.spec.cross_attention_dim,
            )

    return PrototypeConditionEncoder


def make_condition_encoder(spec: ConditionEncoderSpec) -> Any:
    """Instantiate a prototype-aware condition encoder."""

    return build_condition_encoder_class()(spec)

