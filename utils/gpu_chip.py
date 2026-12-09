#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the "Software"),
# to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.
#

from dataclasses import dataclass


GPU_ARCHES = [
    "unknown", "kepler", "maxwell", "pascal", "volta", "turing", "ampere", "ada",
    "hopper", "blackwell", "rubin",
]

_REGISTER_CHIP_ALIASES = {
    "gb110": "gb100",
    "gb112": "gb102",
    "gb203": "gb202",
    "gb205": "gb202",
    "gb206": "gb202",
    "gb207": "gb202",
}


class ChipFamily:
    """Classify a GPU from its arch and chip fields."""

    arch: str
    chip: str

    @property
    def register_chip(self) -> str:
        """The chip whose generated register package this chip uses."""
        chip = self.chip
        return _REGISTER_CHIP_ALIASES.get(chip, chip)

    def _family_is_or_later(self, family: str) -> bool:
        return GPU_ARCHES.index(self.arch) >= GPU_ARCHES.index(family)

    @property
    def is_maxwell_plus(self) -> bool:
        return self._family_is_or_later("maxwell")

    @property
    def is_pascal(self) -> bool:
        return self.arch == "pascal"

    @property
    def is_pascal_plus(self) -> bool:
        return self._family_is_or_later("pascal")

    @property
    def is_pascal_100(self) -> bool:
        return self.is_pascal and self.chip == "gp100"

    @property
    def is_pascal_10x(self) -> bool:
        return self.is_pascal and not self.is_pascal_100

    @property
    def is_pascal_10x_plus(self) -> bool:
        return self.is_pascal_plus and not self.is_pascal_100

    @property
    def is_volta(self) -> bool:
        return self.arch == "volta"

    @property
    def is_volta_plus(self) -> bool:
        return self._family_is_or_later("volta")

    @property
    def is_turing(self) -> bool:
        return self.arch == "turing"

    @property
    def is_turing_plus(self) -> bool:
        return self._family_is_or_later("turing")

    @property
    def is_ampere(self) -> bool:
        return self.arch == "ampere"

    @property
    def is_ampere_plus(self) -> bool:
        return self._family_is_or_later("ampere")

    @property
    def is_ampere_100(self) -> bool:
        return self.is_ampere and self.chip == "ga100"

    @property
    def is_ampere_10x(self) -> bool:
        return self.is_ampere and not self.is_ampere_100

    @property
    def is_ampere_10x_plus(self) -> bool:
        return self.is_ampere_plus and not self.is_ampere_100

    @property
    def is_ada(self) -> bool:
        return self.arch == "ada"

    @property
    def is_ada_plus(self) -> bool:
        return self._family_is_or_later("ada")

    @property
    def is_hopper(self) -> bool:
        return self.arch == "hopper"

    @property
    def is_hopper_plus(self) -> bool:
        return self._family_is_or_later("hopper")

    @property
    def is_blackwell(self) -> bool:
        return self.arch == "blackwell"

    @property
    def is_blackwell_plus(self) -> bool:
        return self._family_is_or_later("blackwell")

    @property
    def is_blackwell_1xx(self) -> bool:
        return self.is_blackwell and self.chip.startswith("gb1")

    @property
    def is_blackwell_2xx(self) -> bool:
        return self.is_blackwell and self.chip.startswith("gb2")

    @property
    def is_blackwell_2xx_plus(self) -> bool:
        return self.is_rubin_plus or self.is_blackwell_2xx

    @property
    def is_gb20x(self) -> bool:
        return self.is_blackwell and self.chip.startswith("gb20")

    @property
    def is_rubin(self) -> bool:
        return self.arch == "rubin"

    @property
    def is_rubin_plus(self) -> bool:
        return self._family_is_or_later("rubin")

    @property
    def is_rubin_1xx(self) -> bool:
        return self.is_rubin and self.chip.startswith("gr1")




@dataclass(frozen=True)
class ChipIdentity(ChipFamily):
    """Chip identity for callers without a live GPU or register config."""

    chip: str
    arch: str = "unknown"
