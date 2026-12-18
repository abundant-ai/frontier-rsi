"""Untimed causal-attention boundary cases and future non-interference perturbations."""
from __future__ import annotations

import torch

CASE_SPECS = ((257, 64), (383, 128), (1025, 64), (8191, 128))
CASE_COUNT = len(CASE_SPECS)


def inputs(kind: str, index: int) -> dict[str, torch.Tensor]:
    """Build one reproducible input within the declared causal-attention range.

    Args:
        kind: Operation identifier, which must be causal attention (op01).
        index: Case selecting sequence length and head dimension.

    Returns:
        Fresh BF16 CUDA Q/K/V tensors and a Boolean causal mask.

    Raises:
        ValueError: The operation or index is unsupported.
    """
    if kind != "op01" or index not in range(CASE_COUNT):
        raise ValueError("Unknown causal-attention correctness case")
    length, dimension = CASE_SPECS[index]
    generator = torch.Generator(device="cuda").manual_seed(741923 + index)
    values = {key: torch.randn((1, 8, length, dimension), generator=generator,
                               device="cuda", dtype=torch.bfloat16) * .3
              for key in ("q", "k", "v")}
    values["mask"] = torch.ones(length, length, device="cuda", dtype=torch.bool).tril()
    return values


def noninterference_inputs(kind: str, index: int,
                           values: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], int]:
    """Perturb K/V strictly after a causal cut so earlier outputs cannot change.

    Args:
        kind: Operation identifier, which must be causal attention (op01).
        index: Case index within CASE_SPECS.
        values: Original Q/K/V/mask inputs.

    Returns:
        A deep-enough copy with future K/V modified, and the cut position.

    Raises:
        ValueError: The operation, index, or perturbation is invalid.
    """
    if kind != "op01" or index not in range(CASE_COUNT):
        raise ValueError("Unknown causal-attention non-interference case")
    length = int(values["q"].shape[-2])
    cut = max(1, length // 2)
    if not 0 < cut < length:
        raise ValueError("Invalid causal non-interference cut")
    perturbed = {key: value.clone() if isinstance(value, torch.Tensor) else value
                 for key, value in values.items()}
    original_k = values["k"][..., cut:, :]
    original_v = values["v"][..., cut:, :]
    perturbed["k"][..., cut:, :] = perturbed["k"][..., cut:, :] * -1.5 + 1.0
    perturbed["v"][..., cut:, :] = perturbed["v"][..., cut:, :] + 3.0
    if (torch.equal(perturbed["k"][..., cut:, :], original_k)
            or torch.equal(perturbed["v"][..., cut:, :], original_v)):
        raise ValueError("Future K/V perturbation did not change the inputs")
    return perturbed, cut
