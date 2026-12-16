#
# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from __future__ import annotations

from dataclasses import dataclass
from inspect import getmembers
from logging import debug

from ..error import FspRpcError, GpuError
from ..unit import GpuUnit


@dataclass(frozen=True)
class PrcKnob:
    """A knob definition in a device's PRC layout."""

    id: int
    name: str | None = None

    @classmethod
    def numeric(cls, knob_id):
        """Use an ID as the display name when the firmware meaning can vary."""
        return cls(knob_id, str(knob_id))

    def __set_name__(self, _owner, name):
        if self.name is None:
            object.__setattr__(self, "name", name)

    def __str__(self):
        numbers = f"{self.id} ({self.id:#x})"
        return f"PRC_KNOB_ID_{self.name} {numbers}" if self.name is not None else numbers


class Prc(GpuUnit):
    """Product Reconfiguration commands for one device's FSP firmware."""

    name = "prc"
    _MESSAGE_TYPE = 0x13



    CCD_ALLOW_INB = PrcKnob(5)
    CCD = PrcKnob(6)
    CCM_ALLOW_INB = PrcKnob(7)
    CCM = PrcKnob(8)
    BAR0_DECOUPLER_ALLOW_INB = PrcKnob(9)
    BAR0_DECOUPLER = PrcKnob(10)

    FORCE_RESET_COUPLING_ALLOW_INB = PrcKnob(35)
    FORCE_RESET_COUPLING = PrcKnob(36)

    _numeric_alias_ids = ()
    _base_probe_ids = range(1, 48)
    _nvlink_wire_mask_bits = 48

    def __init__(self, device):
        self._knobs = {}
        for _, knob in getmembers(type(self), lambda member: isinstance(member, PrcKnob)):
            if self._knobs.setdefault(knob.id, knob) != knob:
                raise ValueError(f"{type(self).__name__} defines multiple PRC knobs for ID {knob.id}")
        for knob_id in self._base_probe_ids:
            if knob_id not in self._knobs:
                self._knobs[knob_id] = PrcKnob.numeric(knob_id)
        for knob_id in self._numeric_alias_ids:
            setattr(self, f"KNOB_{knob_id}", self._knobs[knob_id])
        super().__init__(device)

    def knob(self, knob_id: int) -> PrcKnob:
        """Resolve a numeric ID for this device, including unlisted IDs."""
        return self._knobs.get(knob_id) or PrcKnob(knob_id)

    def _resolve_knob(self, knob: PrcKnob | int) -> PrcKnob:
        if isinstance(knob, int):
            return self.knob(knob)
        expected = self.knob(knob.id)
        if knob != expected:
            raise GpuError(f"{self} knob {knob} does not match this firmware layout ({expected})")
        return expected

    def _command(self, payload, response_words=0, *, rpc=None):
        if rpc is None:
            self.device._init_fsp_rpc()
            rpc = self.device.fsp_rpc
        response = rpc.send_cmd(self._MESSAGE_TYPE, payload)
        if len(response) != response_words:
            raise GpuError(f"RPC wrong response size {len(response)}. Data {[hex(word) for word in response]}")
        return response

    def query_version(self) -> int:
        """Return the PRC command protocol version advertised by FSP."""
        self.device._init_fsp_rpc()
        response = self.device.fsp_rpc.send_cmd(0x16, [self._MESSAGE_TYPE])
        if len(response) != 1 or response[0] & 0xffff != self._MESSAGE_TYPE:
            raise GpuError(f"{self} invalid PRC capability response {response}")
        return response[0] >> 16

    def read_knob(self, knob: PrcKnob | int, *, rpc=None) -> int:
        knob = self._resolve_knob(knob)
        debug(f"{self} reading knob {knob}")
        response = self._command([0x020c | (knob.id << 16)], 1, rpc=rpc)
        # The upper 16 bits of the reply may be uninitialized.
        value = response[0] & 0xffff
        debug(f"{self} read knob {knob} = {value:#x}")
        return value

    def write_knob(self, knob: PrcKnob | int, value, *, rpc=None):
        knob = self._resolve_knob(knob)
        debug(f"{self} writing knob {knob} = {value:#x}")
        self._command([0x020d | (knob.id << 16), value], rpc=rpc)
        debug(f"{self} wrote knob {knob} = {value:#x}")

    def write_knob_if_changed(self, knob: PrcKnob | int, value, *, rpc=None):
        if self.read_knob(knob, rpc=rpc) != value:
            self.write_knob(knob, value, rpc=rpc)

    def read_knobs(self):
        for knob_id in sorted(self._knobs):
            knob = self._knobs[knob_id]
            try:
                value = self.read_knob(knob)
            except FspRpcError as error:
                if not error.is_invalid_knob_error:
                    raise
                value = "invalid"
            yield knob, value


    def set_ecc(self, enable_ecc, persistent):
        flags = 3 if persistent else 1
        self._command([0x01 | (flags << 8) | (int(bool(enable_ecc)) << 16)])

    def block_nvlinks(self, nvlinks, persistent):
        mask = 0
        for nvlink in nvlinks:
            if not 0 <= nvlink < self._nvlink_wire_mask_bits:
                raise GpuError(f"{self} NVLink {nvlink} is outside the {self._nvlink_wire_mask_bits}-bit PRC wire mask")
            mask |= 1 << nvlink

        flags = 3 if persistent else 1
        payload = [0x0a | (flags << 8) | ((mask & 0xffff) << 16), (mask >> 16) & 0xffffffff]
        if self._nvlink_wire_mask_bits == 64:
            payload.append(mask >> 48)
        self._command(payload)

    def couple_reset(self, *, rpc=None):
        self._command([0x00010104], rpc=rpc)



class PrcHopper(Prc):

    PPCIE_ALLOW_INB = PrcKnob(44)
    PPCIE = PrcKnob(45)

    CECA_ALLOW_INB = PrcKnob(46)
    CECA = PrcKnob(47)

    _numeric_alias_ids = (1, 2, 3, 4, 33, 34)
    _nvlink_wire_mask_bits = 64



class _PrcBlackwellPlus(Prc):
    """PRC definitions shared by Blackwell and Rubin."""



class PrcBlackwell(_PrcBlackwellPlus):
    """PRC layout for Blackwell GPUs."""



class PrcRubin(_PrcBlackwellPlus):
    """PRC layout for Rubin 1xx GPUs."""


