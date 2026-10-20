#
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from gpu.regs.core import RegisterMetadata, FieldMetadata, ValueMetadata, ArrayMetadata, DeviceMetadata


# Device definitions
NV_D_KLQTBBNT = DeviceMetadata(
    name='NV_D_KLQTBBNT',
    start_address=0x8a0000,
    end_address=0x8a1fff
)

# Register definitions
NV_R_SRJKOMXE = RegisterMetadata(
    name='NV_R_SRJKOMXE',
    address=0x1dc0,
    zero_based=True,
    debug_dump={'tags': ['error'], 'interesting': {'rule': 'nonzero', 'reason': 'error status nonzero'}}
)

NV_R_SRJKOMXE_STATUS = FieldMetadata(
    name='NV_R_SRJKOMXE_STATUS',
    msb=31,
    lsb=0,
    register=NV_R_SRJKOMXE
)

NV_R_SRJKOMXE_STATUS_V_GQHYEKHS = ValueMetadata(
    name='NV_R_SRJKOMXE_STATUS_V_GQHYEKHS',
    value=0,
    field=NV_R_SRJKOMXE_STATUS
)

NV_R_LZKUGHBU = RegisterMetadata(
    name='NV_R_LZKUGHBU',
    address=0x1c0,
    zero_based=True,
    debug_dump={'exclude': True}
)

NV_R_LZKUGHBU_F_IZITGCWX = FieldMetadata(
    name='NV_R_LZKUGHBU_F_IZITGCWX',
    msb=0,
    lsb=0,
    register=NV_R_LZKUGHBU
)

NV_R_LZKUGHBU_F_IZITGCWX_V_IVKRAQLH = ValueMetadata(
    name='NV_R_LZKUGHBU_F_IZITGCWX_V_IVKRAQLH',
    value=0,
    field=NV_R_LZKUGHBU_F_IZITGCWX
)
NV_R_LZKUGHBU_F_IZITGCWX_V_VXBKREQR = ValueMetadata(
    name='NV_R_LZKUGHBU_F_IZITGCWX_V_VXBKREQR',
    value=1,
    field=NV_R_LZKUGHBU_F_IZITGCWX
)

NV_R_LZKUGHBU_F_TREIRZDR = FieldMetadata(
    name='NV_R_LZKUGHBU_F_TREIRZDR',
    msb=1,
    lsb=1,
    register=NV_R_LZKUGHBU
)

NV_R_LZKUGHBU_F_TREIRZDR_DISABLE = ValueMetadata(
    name='NV_R_LZKUGHBU_F_TREIRZDR_DISABLE',
    value=0,
    field=NV_R_LZKUGHBU_F_TREIRZDR
)
NV_R_LZKUGHBU_F_TREIRZDR_ENABLE = ValueMetadata(
    name='NV_R_LZKUGHBU_F_TREIRZDR_ENABLE',
    value=1,
    field=NV_R_LZKUGHBU_F_TREIRZDR
)

NV_R_MOXFWRLO = RegisterMetadata(
    name='NV_R_MOXFWRLO',
    address=0x1c4,
    zero_based=True
)

NV_R_MOXFWRLO_STATUS = FieldMetadata(
    name='NV_R_MOXFWRLO_STATUS',
    msb=0,
    lsb=0,
    register=NV_R_MOXFWRLO
)

NV_R_MOXFWRLO_STATUS_V_MMNTLTXI = ValueMetadata(
    name='NV_R_MOXFWRLO_STATUS_V_MMNTLTXI',
    value=0,
    field=NV_R_MOXFWRLO_STATUS
)
NV_R_MOXFWRLO_STATUS_V_PIUJQBKV = ValueMetadata(
    name='NV_R_MOXFWRLO_STATUS_V_PIUJQBKV',
    value=1,
    field=NV_R_MOXFWRLO_STATUS
)

