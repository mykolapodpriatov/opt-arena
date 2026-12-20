"""Shape and singularity checks for the tiny linear-algebra helpers."""

from __future__ import annotations

import pytest

from opt_arena.linalg import (
    add,
    dot,
    identity,
    matmul,
    matvec,
    norm,
    scale,
    solve_spd,
    sub,
    transpose,
)


def test_add_and_sub_reject_a_length_mismatch() -> None:
    with pytest.raises(ValueError):
        add([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        sub([1.0, 2.0], [1.0])


def test_dot_scale_and_norm() -> None:
    assert dot([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]) == 32.0
    assert scale([1.0, -2.0], 3.0) == [3.0, -6.0]
    assert norm([3.0, 4.0]) == pytest.approx(5.0)
    assert norm([0.0, 0.0]) == 0.0


def test_identity_matvec_and_matmul() -> None:
    eye = identity(3)
    vector = [2.0, -1.0, 4.0]
    assert matvec(eye, vector) == vector

    left = [[1.0, 2.0], [3.0, 4.0]]
    assert transpose(left) == [[1.0, 3.0], [2.0, 4.0]]
    assert matmul(left, identity(2)) == left
    assert matmul(identity(2), left) == left


def test_solve_spd_diagonal_system() -> None:
    solution = solve_spd([[2.0, 0.0], [0.0, 4.0]], [2.0, 8.0])
    assert solution == pytest.approx([1.0, 2.0])


def test_solve_spd_swaps_a_zero_pivot() -> None:
    solution = solve_spd([[0.0, 2.0], [3.0, 0.0]], [4.0, 6.0])
    assert solution == pytest.approx([2.0, 2.0])


def test_solve_spd_rejects_a_singular_matrix() -> None:
    with pytest.raises(ZeroDivisionError, match="singular"):
        solve_spd([[0.0, 0.0], [0.0, 0.0]], [1.0, 1.0])


def test_dot_rejects_a_length_mismatch() -> None:
    with pytest.raises(ValueError):
        dot([1.0, 2.0], [1.0])
