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


# Register definitions
NV_R_UYBNEVKL = RegisterMetadata(
    name='NV_R_UYBNEVKL',
    address=0x650,
    zero_based=True
)

NV_R_UYBNEVKL_F_IFZVKHGF = FieldMetadata(
    name='NV_R_UYBNEVKL_F_IFZVKHGF',
    msb=17,
    lsb=17,
    register=NV_R_UYBNEVKL
)

NV_R_UYBNEVKL_F_IFZVKHGF_V_VQJRHWYI = ValueMetadata(
    name='NV_R_UYBNEVKL_F_IFZVKHGF_V_VQJRHWYI',
    value=0,
    field=NV_R_UYBNEVKL_F_IFZVKHGF
)
NV_R_UYBNEVKL_F_IFZVKHGF_V_SSUYLARF = ValueMetadata(
    name='NV_R_UYBNEVKL_F_IFZVKHGF_V_SSUYLARF',
    value=1,
    field=NV_R_UYBNEVKL_F_IFZVKHGF
)

NV_R_UYBNEVKL_F_GKQDMAQU = FieldMetadata(
    name='NV_R_UYBNEVKL_F_GKQDMAQU',
    msb=7,
    lsb=7,
    register=NV_R_UYBNEVKL
)

NV_R_UYBNEVKL_F_GKQDMAQU_V_VQJRHWYI = ValueMetadata(
    name='NV_R_UYBNEVKL_F_GKQDMAQU_V_VQJRHWYI',
    value=0,
    field=NV_R_UYBNEVKL_F_GKQDMAQU
)
NV_R_UYBNEVKL_F_GKQDMAQU_V_SSUYLARF = ValueMetadata(
    name='NV_R_UYBNEVKL_F_GKQDMAQU_V_SSUYLARF',
    value=1,
    field=NV_R_UYBNEVKL_F_GKQDMAQU
)

NV_R_UYBNEVKL_F_TOVNUCSY = FieldMetadata(
    name='NV_R_UYBNEVKL_F_TOVNUCSY',
    msb=20,
    lsb=20,
    register=NV_R_UYBNEVKL
)

NV_R_UYBNEVKL_F_TOVNUCSY_V_VQJRHWYI = ValueMetadata(
    name='NV_R_UYBNEVKL_F_TOVNUCSY_V_VQJRHWYI',
    value=0,
    field=NV_R_UYBNEVKL_F_TOVNUCSY
)
NV_R_UYBNEVKL_F_TOVNUCSY_V_SSUYLARF = ValueMetadata(
    name='NV_R_UYBNEVKL_F_TOVNUCSY_V_SSUYLARF',
    value=1,
    field=NV_R_UYBNEVKL_F_TOVNUCSY
)

NV_R_UYBNEVKL_F_OUTDBOWA = FieldMetadata(
    name='NV_R_UYBNEVKL_F_OUTDBOWA',
    msb=31,
    lsb=31,
    register=NV_R_UYBNEVKL
)

NV_R_UYBNEVKL_F_OUTDBOWA_V_GQHYEKHS = ValueMetadata(
    name='NV_R_UYBNEVKL_F_OUTDBOWA_V_GQHYEKHS',
    value=0,
    field=NV_R_UYBNEVKL_F_OUTDBOWA
)
NV_R_UYBNEVKL_F_OUTDBOWA_V_UNOFKDZH = ValueMetadata(
    name='NV_R_UYBNEVKL_F_OUTDBOWA_V_UNOFKDZH',
    value=1,
    field=NV_R_UYBNEVKL_F_OUTDBOWA
)

NV_R_UYBNEVKL_F_CVWJKXTC = FieldMetadata(
    name='NV_R_UYBNEVKL_F_CVWJKXTC',
    msb=6,
    lsb=6,
    register=NV_R_UYBNEVKL
)

NV_R_UYBNEVKL_F_CVWJKXTC_V_VQJRHWYI = ValueMetadata(
    name='NV_R_UYBNEVKL_F_CVWJKXTC_V_VQJRHWYI',
    value=0,
    field=NV_R_UYBNEVKL_F_CVWJKXTC
)
NV_R_UYBNEVKL_F_CVWJKXTC_V_SSUYLARF = ValueMetadata(
    name='NV_R_UYBNEVKL_F_CVWJKXTC_V_SSUYLARF',
    value=1,
    field=NV_R_UYBNEVKL_F_CVWJKXTC
)

NV_R_UYBNEVKL_F_XYTFAUPO = FieldMetadata(
    name='NV_R_UYBNEVKL_F_XYTFAUPO',
    msb=19,
    lsb=19,
    register=NV_R_UYBNEVKL
)

NV_R_UYBNEVKL_F_XYTFAUPO_V_VQJRHWYI = ValueMetadata(
    name='NV_R_UYBNEVKL_F_XYTFAUPO_V_VQJRHWYI',
    value=0,
    field=NV_R_UYBNEVKL_F_XYTFAUPO
)
NV_R_UYBNEVKL_F_XYTFAUPO_V_SSUYLARF = ValueMetadata(
    name='NV_R_UYBNEVKL_F_XYTFAUPO_V_SSUYLARF',
    value=1,
    field=NV_R_UYBNEVKL_F_XYTFAUPO
)

NV_R_UYBNEVKL_F_NEEWDRYT = FieldMetadata(
    name='NV_R_UYBNEVKL_F_NEEWDRYT',
    msb=16,
    lsb=16,
    register=NV_R_UYBNEVKL
)

NV_R_UYBNEVKL_F_NEEWDRYT_V_VQJRHWYI = ValueMetadata(
    name='NV_R_UYBNEVKL_F_NEEWDRYT_V_VQJRHWYI',
    value=0,
    field=NV_R_UYBNEVKL_F_NEEWDRYT
)
NV_R_UYBNEVKL_F_NEEWDRYT_V_SSUYLARF = ValueMetadata(
    name='NV_R_UYBNEVKL_F_NEEWDRYT_V_SSUYLARF',
    value=1,
    field=NV_R_UYBNEVKL_F_NEEWDRYT
)

NV_R_UYBNEVKL_F_KUKZBFVJ = FieldMetadata(
    name='NV_R_UYBNEVKL_F_KUKZBFVJ',
    msb=0,
    lsb=0,
    register=NV_R_UYBNEVKL
)

NV_R_UYBNEVKL_F_KUKZBFVJ_V_UCLSCNAS = ValueMetadata(
    name='NV_R_UYBNEVKL_F_KUKZBFVJ_V_UCLSCNAS',
    value=0,
    field=NV_R_UYBNEVKL_F_KUKZBFVJ
)
NV_R_UYBNEVKL_F_KUKZBFVJ_V_YAZAERKV = ValueMetadata(
    name='NV_R_UYBNEVKL_F_KUKZBFVJ_V_YAZAERKV',
    value=1,
    field=NV_R_UYBNEVKL_F_KUKZBFVJ
)

NV_R_UYBNEVKL_F_DHEHXMWR = FieldMetadata(
    name='NV_R_UYBNEVKL_F_DHEHXMWR',
    msb=22,
    lsb=22,
    register=NV_R_UYBNEVKL
)

NV_R_UYBNEVKL_F_DHEHXMWR_V_VQJRHWYI = ValueMetadata(
    name='NV_R_UYBNEVKL_F_DHEHXMWR_V_VQJRHWYI',
    value=0,
    field=NV_R_UYBNEVKL_F_DHEHXMWR
)
NV_R_UYBNEVKL_F_DHEHXMWR_V_SSUYLARF = ValueMetadata(
    name='NV_R_UYBNEVKL_F_DHEHXMWR_V_SSUYLARF',
    value=1,
    field=NV_R_UYBNEVKL_F_DHEHXMWR
)

NV_R_UYBNEVKL_F_GDEARITV = FieldMetadata(
    name='NV_R_UYBNEVKL_F_GDEARITV',
    msb=21,
    lsb=21,
    register=NV_R_UYBNEVKL
)

NV_R_UYBNEVKL_F_GDEARITV_V_VQJRHWYI = ValueMetadata(
    name='NV_R_UYBNEVKL_F_GDEARITV_V_VQJRHWYI',
    value=0,
    field=NV_R_UYBNEVKL_F_GDEARITV
)
NV_R_UYBNEVKL_F_GDEARITV_V_SSUYLARF = ValueMetadata(
    name='NV_R_UYBNEVKL_F_GDEARITV_V_SSUYLARF',
    value=1,
    field=NV_R_UYBNEVKL_F_GDEARITV
)

NV_R_UYBNEVKL_F_HBEDDRSU = FieldMetadata(
    name='NV_R_UYBNEVKL_F_HBEDDRSU',
    msb=4,
    lsb=4,
    register=NV_R_UYBNEVKL
)

NV_R_UYBNEVKL_F_HBEDDRSU_V_OJPIKZVD = ValueMetadata(
    name='NV_R_UYBNEVKL_F_HBEDDRSU_V_OJPIKZVD',
    value=1,
    field=NV_R_UYBNEVKL_F_HBEDDRSU
)
NV_R_UYBNEVKL_F_HBEDDRSU_V_IBPFBCRD = ValueMetadata(
    name='NV_R_UYBNEVKL_F_HBEDDRSU_V_IBPFBCRD',
    value=0,
    field=NV_R_UYBNEVKL_F_HBEDDRSU
)

NV_R_UYBNEVKL_F_UGQHNBJM = FieldMetadata(
    name='NV_R_UYBNEVKL_F_UGQHNBJM',
    msb=30,
    lsb=30,
    register=NV_R_UYBNEVKL
)

NV_R_UYBNEVKL_F_UGQHNBJM_V_GQHYEKHS = ValueMetadata(
    name='NV_R_UYBNEVKL_F_UGQHNBJM_V_GQHYEKHS',
    value=0,
    field=NV_R_UYBNEVKL_F_UGQHNBJM
)
NV_R_UYBNEVKL_F_UGQHNBJM_V_UNOFKDZH = ValueMetadata(
    name='NV_R_UYBNEVKL_F_UGQHNBJM_V_UNOFKDZH',
    value=1,
    field=NV_R_UYBNEVKL_F_UGQHNBJM
)

NV_R_UYBNEVKL_F_FMARSRZB = FieldMetadata(
    name='NV_R_UYBNEVKL_F_FMARSRZB',
    msb=18,
    lsb=18,
    register=NV_R_UYBNEVKL
)

NV_R_UYBNEVKL_F_FMARSRZB_V_VQJRHWYI = ValueMetadata(
    name='NV_R_UYBNEVKL_F_FMARSRZB_V_VQJRHWYI',
    value=0,
    field=NV_R_UYBNEVKL_F_FMARSRZB
)
NV_R_UYBNEVKL_F_FMARSRZB_V_SSUYLARF = ValueMetadata(
    name='NV_R_UYBNEVKL_F_FMARSRZB_V_SSUYLARF',
    value=1,
    field=NV_R_UYBNEVKL_F_FMARSRZB
)

NV_R_OHTUIHAF = RegisterMetadata(
    name='NV_R_OHTUIHAF',
    address=0x658,
    zero_based=True
)

NV_R_OHTUIHAF_F_AAIVZOGP = FieldMetadata(
    name='NV_R_OHTUIHAF_F_AAIVZOGP',
    msb=0,
    lsb=0,
    register=NV_R_OHTUIHAF
)

NV_R_OHTUIHAF_F_AAIVZOGP_V_BLTEUOMW = ValueMetadata(
    name='NV_R_OHTUIHAF_F_AAIVZOGP_V_BLTEUOMW',
    value=0,
    field=NV_R_OHTUIHAF_F_AAIVZOGP
)
NV_R_OHTUIHAF_F_AAIVZOGP_V_POKLYDDO = ValueMetadata(
    name='NV_R_OHTUIHAF_F_AAIVZOGP_V_POKLYDDO',
    value=1,
    field=NV_R_OHTUIHAF_F_AAIVZOGP
)

NV_R_OHTUIHAF_F_SCZGVWRB = FieldMetadata(
    name='NV_R_OHTUIHAF_F_SCZGVWRB',
    msb=1,
    lsb=1,
    register=NV_R_OHTUIHAF
)

NV_R_OHTUIHAF_F_SCZGVWRB_V_WYKEPOMU = ValueMetadata(
    name='NV_R_OHTUIHAF_F_SCZGVWRB_V_WYKEPOMU',
    value=0,
    field=NV_R_OHTUIHAF_F_SCZGVWRB
)
NV_R_OHTUIHAF_F_SCZGVWRB_V_PMBXFXYE = ValueMetadata(
    name='NV_R_OHTUIHAF_F_SCZGVWRB_V_PMBXFXYE',
    value=1,
    field=NV_R_OHTUIHAF_F_SCZGVWRB
)

NV_R_OHTUIHAF_F_BLLKKBON = FieldMetadata(
    name='NV_R_OHTUIHAF_F_BLLKKBON',
    msb=3,
    lsb=3,
    register=NV_R_OHTUIHAF
)

NV_R_OHTUIHAF_F_BLLKKBON_V_PPEVTNUE = ValueMetadata(
    name='NV_R_OHTUIHAF_F_BLLKKBON_V_PPEVTNUE',
    value=0,
    field=NV_R_OHTUIHAF_F_BLLKKBON
)
NV_R_OHTUIHAF_F_BLLKKBON_V_AMVJQZNV = ValueMetadata(
    name='NV_R_OHTUIHAF_F_BLLKKBON_V_AMVJQZNV',
    value=1,
    field=NV_R_OHTUIHAF_F_BLLKKBON
)

NV_R_OHTUIHAF_F_UGQHNBJM = FieldMetadata(
    name='NV_R_OHTUIHAF_F_UGQHNBJM',
    msb=2,
    lsb=2,
    register=NV_R_OHTUIHAF
)

NV_R_OHTUIHAF_F_UGQHNBJM_V_MMNTLTXI = ValueMetadata(
    name='NV_R_OHTUIHAF_F_UGQHNBJM_V_MMNTLTXI',
    value=1,
    field=NV_R_OHTUIHAF_F_UGQHNBJM
)
NV_R_OHTUIHAF_F_UGQHNBJM_V_VBSOVUIR = ValueMetadata(
    name='NV_R_OHTUIHAF_F_UGQHNBJM_V_VBSOVUIR',
    value=0,
    field=NV_R_OHTUIHAF_F_UGQHNBJM
)

NV_R_BIVIGHSR = RegisterMetadata(
    name='NV_R_BIVIGHSR',
    address=0x2650,
    zero_based=True
)

NV_R_BIVIGHSR_F_IFZVKHGF = FieldMetadata(
    name='NV_R_BIVIGHSR_F_IFZVKHGF',
    msb=17,
    lsb=17,
    register=NV_R_BIVIGHSR
)

NV_R_BIVIGHSR_F_IFZVKHGF_V_VQJRHWYI = ValueMetadata(
    name='NV_R_BIVIGHSR_F_IFZVKHGF_V_VQJRHWYI',
    value=0,
    field=NV_R_BIVIGHSR_F_IFZVKHGF
)
NV_R_BIVIGHSR_F_IFZVKHGF_V_SSUYLARF = ValueMetadata(
    name='NV_R_BIVIGHSR_F_IFZVKHGF_V_SSUYLARF',
    value=1,
    field=NV_R_BIVIGHSR_F_IFZVKHGF
)

NV_R_BIVIGHSR_F_GKQDMAQU = FieldMetadata(
    name='NV_R_BIVIGHSR_F_GKQDMAQU',
    msb=7,
    lsb=7,
    register=NV_R_BIVIGHSR
)

NV_R_BIVIGHSR_F_GKQDMAQU_V_VQJRHWYI = ValueMetadata(
    name='NV_R_BIVIGHSR_F_GKQDMAQU_V_VQJRHWYI',
    value=0,
    field=NV_R_BIVIGHSR_F_GKQDMAQU
)
NV_R_BIVIGHSR_F_GKQDMAQU_V_SSUYLARF = ValueMetadata(
    name='NV_R_BIVIGHSR_F_GKQDMAQU_V_SSUYLARF',
    value=1,
    field=NV_R_BIVIGHSR_F_GKQDMAQU
)

NV_R_BIVIGHSR_F_TOVNUCSY = FieldMetadata(
    name='NV_R_BIVIGHSR_F_TOVNUCSY',
    msb=20,
    lsb=20,
    register=NV_R_BIVIGHSR
)

NV_R_BIVIGHSR_F_TOVNUCSY_V_VQJRHWYI = ValueMetadata(
    name='NV_R_BIVIGHSR_F_TOVNUCSY_V_VQJRHWYI',
    value=0,
    field=NV_R_BIVIGHSR_F_TOVNUCSY
)
NV_R_BIVIGHSR_F_TOVNUCSY_V_SSUYLARF = ValueMetadata(
    name='NV_R_BIVIGHSR_F_TOVNUCSY_V_SSUYLARF',
    value=1,
    field=NV_R_BIVIGHSR_F_TOVNUCSY
)

NV_R_BIVIGHSR_F_OUTDBOWA = FieldMetadata(
    name='NV_R_BIVIGHSR_F_OUTDBOWA',
    msb=31,
    lsb=31,
    register=NV_R_BIVIGHSR
)

NV_R_BIVIGHSR_F_OUTDBOWA_V_GQHYEKHS = ValueMetadata(
    name='NV_R_BIVIGHSR_F_OUTDBOWA_V_GQHYEKHS',
    value=0,
    field=NV_R_BIVIGHSR_F_OUTDBOWA
)
NV_R_BIVIGHSR_F_OUTDBOWA_V_UNOFKDZH = ValueMetadata(
    name='NV_R_BIVIGHSR_F_OUTDBOWA_V_UNOFKDZH',
    value=1,
    field=NV_R_BIVIGHSR_F_OUTDBOWA
)

NV_R_BIVIGHSR_F_CVWJKXTC = FieldMetadata(
    name='NV_R_BIVIGHSR_F_CVWJKXTC',
    msb=6,
    lsb=6,
    register=NV_R_BIVIGHSR
)

NV_R_BIVIGHSR_F_CVWJKXTC_V_VQJRHWYI = ValueMetadata(
    name='NV_R_BIVIGHSR_F_CVWJKXTC_V_VQJRHWYI',
    value=0,
    field=NV_R_BIVIGHSR_F_CVWJKXTC
)
NV_R_BIVIGHSR_F_CVWJKXTC_V_SSUYLARF = ValueMetadata(
    name='NV_R_BIVIGHSR_F_CVWJKXTC_V_SSUYLARF',
    value=1,
    field=NV_R_BIVIGHSR_F_CVWJKXTC
)

NV_R_BIVIGHSR_F_XYTFAUPO = FieldMetadata(
    name='NV_R_BIVIGHSR_F_XYTFAUPO',
    msb=19,
    lsb=19,
    register=NV_R_BIVIGHSR
)

NV_R_BIVIGHSR_F_XYTFAUPO_V_VQJRHWYI = ValueMetadata(
    name='NV_R_BIVIGHSR_F_XYTFAUPO_V_VQJRHWYI',
    value=0,
    field=NV_R_BIVIGHSR_F_XYTFAUPO
)
NV_R_BIVIGHSR_F_XYTFAUPO_V_SSUYLARF = ValueMetadata(
    name='NV_R_BIVIGHSR_F_XYTFAUPO_V_SSUYLARF',
    value=1,
    field=NV_R_BIVIGHSR_F_XYTFAUPO
)

NV_R_BIVIGHSR_F_NEEWDRYT = FieldMetadata(
    name='NV_R_BIVIGHSR_F_NEEWDRYT',
    msb=16,
    lsb=16,
    register=NV_R_BIVIGHSR
)

NV_R_BIVIGHSR_F_NEEWDRYT_V_VQJRHWYI = ValueMetadata(
    name='NV_R_BIVIGHSR_F_NEEWDRYT_V_VQJRHWYI',
    value=0,
    field=NV_R_BIVIGHSR_F_NEEWDRYT
)
NV_R_BIVIGHSR_F_NEEWDRYT_V_SSUYLARF = ValueMetadata(
    name='NV_R_BIVIGHSR_F_NEEWDRYT_V_SSUYLARF',
    value=1,
    field=NV_R_BIVIGHSR_F_NEEWDRYT
)

NV_R_BIVIGHSR_F_KUKZBFVJ = FieldMetadata(
    name='NV_R_BIVIGHSR_F_KUKZBFVJ',
    msb=0,
    lsb=0,
    register=NV_R_BIVIGHSR
)

NV_R_BIVIGHSR_F_KUKZBFVJ_V_UCLSCNAS = ValueMetadata(
    name='NV_R_BIVIGHSR_F_KUKZBFVJ_V_UCLSCNAS',
    value=0,
    field=NV_R_BIVIGHSR_F_KUKZBFVJ
)
NV_R_BIVIGHSR_F_KUKZBFVJ_V_YAZAERKV = ValueMetadata(
    name='NV_R_BIVIGHSR_F_KUKZBFVJ_V_YAZAERKV',
    value=1,
    field=NV_R_BIVIGHSR_F_KUKZBFVJ
)

NV_R_BIVIGHSR_F_DHEHXMWR = FieldMetadata(
    name='NV_R_BIVIGHSR_F_DHEHXMWR',
    msb=22,
    lsb=22,
    register=NV_R_BIVIGHSR
)

NV_R_BIVIGHSR_F_DHEHXMWR_V_VQJRHWYI = ValueMetadata(
    name='NV_R_BIVIGHSR_F_DHEHXMWR_V_VQJRHWYI',
    value=0,
    field=NV_R_BIVIGHSR_F_DHEHXMWR
)
NV_R_BIVIGHSR_F_DHEHXMWR_V_SSUYLARF = ValueMetadata(
    name='NV_R_BIVIGHSR_F_DHEHXMWR_V_SSUYLARF',
    value=1,
    field=NV_R_BIVIGHSR_F_DHEHXMWR
)

NV_R_BIVIGHSR_F_GDEARITV = FieldMetadata(
    name='NV_R_BIVIGHSR_F_GDEARITV',
    msb=21,
    lsb=21,
    register=NV_R_BIVIGHSR
)

NV_R_BIVIGHSR_F_GDEARITV_V_VQJRHWYI = ValueMetadata(
    name='NV_R_BIVIGHSR_F_GDEARITV_V_VQJRHWYI',
    value=0,
    field=NV_R_BIVIGHSR_F_GDEARITV
)
NV_R_BIVIGHSR_F_GDEARITV_V_SSUYLARF = ValueMetadata(
    name='NV_R_BIVIGHSR_F_GDEARITV_V_SSUYLARF',
    value=1,
    field=NV_R_BIVIGHSR_F_GDEARITV
)

NV_R_BIVIGHSR_F_HBEDDRSU = FieldMetadata(
    name='NV_R_BIVIGHSR_F_HBEDDRSU',
    msb=4,
    lsb=4,
    register=NV_R_BIVIGHSR
)

NV_R_BIVIGHSR_F_HBEDDRSU_V_OJPIKZVD = ValueMetadata(
    name='NV_R_BIVIGHSR_F_HBEDDRSU_V_OJPIKZVD',
    value=1,
    field=NV_R_BIVIGHSR_F_HBEDDRSU
)
NV_R_BIVIGHSR_F_HBEDDRSU_V_IBPFBCRD = ValueMetadata(
    name='NV_R_BIVIGHSR_F_HBEDDRSU_V_IBPFBCRD',
    value=0,
    field=NV_R_BIVIGHSR_F_HBEDDRSU
)

NV_R_BIVIGHSR_F_UGQHNBJM = FieldMetadata(
    name='NV_R_BIVIGHSR_F_UGQHNBJM',
    msb=30,
    lsb=30,
    register=NV_R_BIVIGHSR
)

NV_R_BIVIGHSR_F_UGQHNBJM_V_GQHYEKHS = ValueMetadata(
    name='NV_R_BIVIGHSR_F_UGQHNBJM_V_GQHYEKHS',
    value=0,
    field=NV_R_BIVIGHSR_F_UGQHNBJM
)
NV_R_BIVIGHSR_F_UGQHNBJM_V_UNOFKDZH = ValueMetadata(
    name='NV_R_BIVIGHSR_F_UGQHNBJM_V_UNOFKDZH',
    value=1,
    field=NV_R_BIVIGHSR_F_UGQHNBJM
)

NV_R_BIVIGHSR_F_FMARSRZB = FieldMetadata(
    name='NV_R_BIVIGHSR_F_FMARSRZB',
    msb=18,
    lsb=18,
    register=NV_R_BIVIGHSR
)

NV_R_BIVIGHSR_F_FMARSRZB_V_VQJRHWYI = ValueMetadata(
    name='NV_R_BIVIGHSR_F_FMARSRZB_V_VQJRHWYI',
    value=0,
    field=NV_R_BIVIGHSR_F_FMARSRZB
)
NV_R_BIVIGHSR_F_FMARSRZB_V_SSUYLARF = ValueMetadata(
    name='NV_R_BIVIGHSR_F_FMARSRZB_V_SSUYLARF',
    value=1,
    field=NV_R_BIVIGHSR_F_FMARSRZB
)

NV_R_CTYEBPXO = RegisterMetadata(
    name='NV_R_CTYEBPXO',
    address=0x2658,
    zero_based=True
)

NV_R_CTYEBPXO_F_AAIVZOGP = FieldMetadata(
    name='NV_R_CTYEBPXO_F_AAIVZOGP',
    msb=0,
    lsb=0,
    register=NV_R_CTYEBPXO
)

NV_R_CTYEBPXO_F_AAIVZOGP_V_BLTEUOMW = ValueMetadata(
    name='NV_R_CTYEBPXO_F_AAIVZOGP_V_BLTEUOMW',
    value=0,
    field=NV_R_CTYEBPXO_F_AAIVZOGP
)
NV_R_CTYEBPXO_F_AAIVZOGP_V_POKLYDDO = ValueMetadata(
    name='NV_R_CTYEBPXO_F_AAIVZOGP_V_POKLYDDO',
    value=1,
    field=NV_R_CTYEBPXO_F_AAIVZOGP
)

NV_R_CTYEBPXO_F_SCZGVWRB = FieldMetadata(
    name='NV_R_CTYEBPXO_F_SCZGVWRB',
    msb=1,
    lsb=1,
    register=NV_R_CTYEBPXO
)

NV_R_CTYEBPXO_F_SCZGVWRB_V_WYKEPOMU = ValueMetadata(
    name='NV_R_CTYEBPXO_F_SCZGVWRB_V_WYKEPOMU',
    value=0,
    field=NV_R_CTYEBPXO_F_SCZGVWRB
)
NV_R_CTYEBPXO_F_SCZGVWRB_V_PMBXFXYE = ValueMetadata(
    name='NV_R_CTYEBPXO_F_SCZGVWRB_V_PMBXFXYE',
    value=1,
    field=NV_R_CTYEBPXO_F_SCZGVWRB
)

NV_R_CTYEBPXO_F_BLLKKBON = FieldMetadata(
    name='NV_R_CTYEBPXO_F_BLLKKBON',
    msb=3,
    lsb=3,
    register=NV_R_CTYEBPXO
)

NV_R_CTYEBPXO_F_BLLKKBON_V_PPEVTNUE = ValueMetadata(
    name='NV_R_CTYEBPXO_F_BLLKKBON_V_PPEVTNUE',
    value=0,
    field=NV_R_CTYEBPXO_F_BLLKKBON
)
NV_R_CTYEBPXO_F_BLLKKBON_V_AMVJQZNV = ValueMetadata(
    name='NV_R_CTYEBPXO_F_BLLKKBON_V_AMVJQZNV',
    value=1,
    field=NV_R_CTYEBPXO_F_BLLKKBON
)

NV_R_CTYEBPXO_F_UGQHNBJM = FieldMetadata(
    name='NV_R_CTYEBPXO_F_UGQHNBJM',
    msb=2,
    lsb=2,
    register=NV_R_CTYEBPXO
)

NV_R_CTYEBPXO_F_UGQHNBJM_V_MMNTLTXI = ValueMetadata(
    name='NV_R_CTYEBPXO_F_UGQHNBJM_V_MMNTLTXI',
    value=1,
    field=NV_R_CTYEBPXO_F_UGQHNBJM
)
NV_R_CTYEBPXO_F_UGQHNBJM_V_VBSOVUIR = ValueMetadata(
    name='NV_R_CTYEBPXO_F_UGQHNBJM_V_VBSOVUIR',
    value=0,
    field=NV_R_CTYEBPXO_F_UGQHNBJM
)

