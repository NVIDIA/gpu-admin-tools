#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from gpu.unit import DEBUG_DUMP_CAPABILITY, GpuUnitAutoBase


class GpuTopAuto(GpuUnitAutoBase):
    name = "top"
    order = 0  # Initialize first - other units may depend on device info

    @classmethod
    def create_instance(cls, device):
        if not device.is_gpu() or not device.is_hopper_plus:
            return None

        if device.is_rubin_plus:
            from gpu.units.top_rubin import GpuTopRubin
            return GpuTopRubin(device)

        from gpu.units.top import GpuTopHopper
        return GpuTopHopper(device)


class NvlinkAuto(GpuUnitAutoBase):
    name = "nvlink"

    @classmethod
    def create_instance(cls, device):
        if device.is_nvswitch():
            if device.is_laguna_plus:
                from gpu.units.nvlink_hopper import LagunaNvlink
                return LagunaNvlink(device)
            return None

        if not device.has_nvlink:
            return None

        if device.is_rubin_plus:
            from gpu.units.nvlink_rubin import RubinNvlink
            return RubinNvlink(device)

        if device.is_blackwell_plus:
            from gpu.units.nvlink_blackwell import BlackwellNvlink
            return BlackwellNvlink(device)

        if device.is_hopper_plus:
            from gpu.units.nvlink_hopper import HopperNvlink
            return HopperNvlink(device)

        from gpu.units.nvlink_ampere import AmpereNvlink
        return AmpereNvlink(device)


class GpuC2CAuto(GpuUnitAutoBase):
    name = "c2c"

    @classmethod
    def create_instance(cls, device):
        if not device.is_gpu():
            return None

        if not device.has_c2c:
            return None

        if device.is_blackwell_plus:
            from gpu.units.c2c import GpuC2CBlackwell
            return GpuC2CBlackwell(device)

        from gpu.units.c2c import GpuC2C
        return GpuC2C(device)


class PrcAuto(GpuUnitAutoBase):
    name = "prc"
    autoload = False

    @classmethod
    def create_instance(cls, device):
        if not device.has_fsp:
            return None

        from gpu.units.prc import PrcBlackwell, PrcHopper, PrcRubin

        if device.is_nvswitch():
            return PrcHopper(device) if device.is_laguna_plus else None
        if device.is_hopper:
            return PrcHopper(device)
        if device.is_blackwell:
            return PrcBlackwell(device)
        if device.is_rubin_1xx:
            return PrcRubin(device)
        return None






class HubmmuAuto(GpuUnitAutoBase):
    name = "hubmmu"
    autoload = False
    capabilities = frozenset({DEBUG_DUMP_CAPABILITY})

    @classmethod
    def create_instance(cls, device):
        if not device.is_gpu() or not device.is_blackwell_plus:
            return None
        from gpu.units.hub import Hubmmu
        return Hubmmu(device)


class HshubmmuAuto(GpuUnitAutoBase):
    name = "hshubmmu"
    autoload = False
    capabilities = frozenset({DEBUG_DUMP_CAPABILITY})

    @classmethod
    def create_instance(cls, device):
        if not device.is_gpu() or not device.is_hopper_plus:
            return None
        if device.is_blackwell_plus:
            from gpu.units.hub import HshubmmuBlackwell
            return HshubmmuBlackwell(device)
        if device.is_hopper:
            from gpu.units.hub import Hshubmmu
            return Hshubmmu(device)
        return None


class FbhubAuto(GpuUnitAutoBase):
    name = "fbhub"
    autoload = False
    capabilities = frozenset({DEBUG_DUMP_CAPABILITY})

    @classmethod
    def create_instance(cls, device):
        if not device.is_gpu() or not device.is_blackwell_plus:
            return None
        from gpu.units.hub import Fbhub
        return Fbhub(device)


class XalAuto(GpuUnitAutoBase):
    name = "xal"
    autoload = False
    capabilities = frozenset({DEBUG_DUMP_CAPABILITY})

    @classmethod
    def create_instance(cls, device):
        if not device.is_gpu() or not device.is_hopper_plus:
            return None
        from gpu.units.bus import Xal
        return Xal(device)


class XplAuto(GpuUnitAutoBase):
    name = "xpl"
    autoload = False
    capabilities = frozenset({DEBUG_DUMP_CAPABILITY})

    @classmethod
    def create_instance(cls, device):
        if not device.is_gpu() or not device.is_hopper_plus:
            return None
        from gpu.units.bus import Xpl
        return Xpl(device)


class XtlAuto(GpuUnitAutoBase):
    name = "xtl"
    autoload = False
    capabilities = frozenset({DEBUG_DUMP_CAPABILITY})

    @classmethod
    def create_instance(cls, device):
        if not device.is_gpu() or not device.is_hopper_plus:
            return None
        if device.is_rubin_plus:
            return None
        from gpu.units.bus import Xtl
        return Xtl(device)


class PxucAuto(GpuUnitAutoBase):
    name = "pxuc"
    autoload = False
    capabilities = frozenset({DEBUG_DUMP_CAPABILITY})

    @classmethod
    def create_instance(cls, device):
        if not device.is_gpu():
            return None
        if device.is_blackwell and not device.is_blackwell_2xx:
            from gpu.units.bus import Pxuc
            return Pxuc(device)
        if device.is_rubin_plus:
            from gpu.units.bus import Pxuc
            return Pxuc(device)
        return None


class HshubAuto(GpuUnitAutoBase):
    name = "hshub"
    autoload = False
    capabilities = frozenset({DEBUG_DUMP_CAPABILITY})

    @classmethod
    def create_instance(cls, device):
        if not device.is_gpu() or not device.is_hopper_plus:
            return None
        from gpu.units.hub import Hshub
        return Hshub(device)


class FbpaAuto(GpuUnitAutoBase):
    name = "fbpa"
    autoload = False
    capabilities = frozenset({DEBUG_DUMP_CAPABILITY})

    @classmethod
    def create_instance(cls, device):
        if not device.is_gpu() or not device.is_hopper_plus:
            return None
        from gpu.units.mem import Fbpa
        return Fbpa(device)


class LtcAuto(GpuUnitAutoBase):
    name = "ltc"
    autoload = False
    capabilities = frozenset({DEBUG_DUMP_CAPABILITY})

    @classmethod
    def create_instance(cls, device):
        if not device.is_gpu() or not device.is_hopper_plus:
            return None
        from gpu.units.mem import Ltc
        return Ltc(device)


class LrccAuto(GpuUnitAutoBase):
    name = "lrcc"
    autoload = False
    capabilities = frozenset({DEBUG_DUMP_CAPABILITY})

    @classmethod
    def create_instance(cls, device):
        if not device.is_gpu() or not device.is_blackwell_plus or getattr(device, "is_blackwell_2xx", False):
            return None
        from gpu.units.mem import Lrcc
        return Lrcc(device)


class SysltcAuto(GpuUnitAutoBase):
    name = "sysltc"
    autoload = False
    capabilities = frozenset({DEBUG_DUMP_CAPABILITY})

    @classmethod
    def create_instance(cls, device):
        if not device.is_gpu() or not device.is_blackwell_plus:
            return None
        from gpu.units.mem import Sysltc
        return Sysltc(device)


class MiscDebugAuto(GpuUnitAutoBase):
    name = "misc"

    @classmethod
    def create_instance(cls, device):
        if not device.is_gpu():
            return None
        from gpu.units.misc_debug import MiscDebug
        return MiscDebug(device)
