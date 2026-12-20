"""Every exported objective is pinned at the minimizer named beside it."""

from __future__ import annotations

import pytest

from opt_arena.functions import OBJECTIVES, PINNED_MINIMA


def test_pinned_table_covers_every_exported_objective() -> None:
    assert set(PINNED_MINIMA) == set(OBJECTIVES)


@pytest.mark.parametrize("name", sorted(PINNED_MINIMA))
def test_pinned_point_is_a_minimizer(name: str) -> None:
    x_star, f_star = PINNED_MINIMA[name]
    objective = OBJECTIVES[name]
    assert objective.x_star == x_star
    assert objective.f_star == f_star
    assert len(x_star) == objective.dim
    assert objective.f(x_star) == pytest.approx(f_star)
    assert objective.grad(x_star) == pytest.approx([0.0] * objective.dim)
