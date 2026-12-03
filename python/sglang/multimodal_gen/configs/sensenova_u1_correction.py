# SPDX-License-Identifier: Apache-2.0
"""Request bounds for native SenseNova self-correction."""

MAX_SELF_CORRECTION_IMAGES = 3


def correction_image_limit(enabled: bool, rounds: int) -> int:
    if type(enabled) is not bool:
        raise ValueError("self_correction must be a boolean")
    if type(rounds) is not int or not 0 <= rounds < MAX_SELF_CORRECTION_IMAGES:
        raise ValueError(
            "max_correction_rounds must be 0, 1, or 2 (at most 3 generated images)"
        )
    return rounds + 1
