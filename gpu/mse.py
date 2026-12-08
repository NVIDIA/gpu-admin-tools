#
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import atexit
import secrets
import time
from logging import getLogger

from utils import NiceStruct

from .error import GpuError, GpuRpcTimeout
from .mnoc import GpuMnoc

_logger = getLogger(__name__)

class MseHeader(NiceStruct):
    _fields_ = [
            ("version", "I", 8),
            ("status", "I", 6),
            ("rsvd0", "I", 2),
            ("ssid", "I", 8),
            ("dsid", "I", 8),

            ("ctxid", "I", 16),
            ("cmd_opcode", "I", 12),
            ("cmd_class", "I", 4),

            ("credit", "I", 11),
            ("credit_priority", "I", 2),
            ("credit_reset", "I", 1),
            ("rsvd1", "I", 2),

            ("flags_type", "I", 1),

            ("flags_final", "I", 1),
            ("flags_reset", "I", 1),
            ("flags_rsvd", "I", 3),
            ("priority", "I", 2),
            ("endpoint_specific", "I", 8),

            ("rsvd3", "I", 32),
        ]

    def __init__(self):
        super().__init__()

    @property
    def is_response(self):
        return self.flags_type == 1

class GetPlatformInfoRsp(NiceStruct):
    _fields_ = [
        ("ibGuid", "16s"),
        ("rackGuid", "16s"),
        ("chassisPhysicalSlotNumber", "B"),
        ("computeSlotIndex", "B"),
        ("nodeIndex", "B"),
        ("peerType", "B"),
        ("moduleId", "B"),
        ("rsvd", "35s"),
    ]

class MseRpc:
    def __init__(self, device):
        self.device = device

        self.context_id = secrets.randbelow(0xffff) + 1

        self.mnoc = GpuMnoc(device, "MSE MNOC", 0x2c00000 + 0x1e00, 1)

        self._drain_pending()
        self._negotiate()

        atexit.register(self.exit)

    def __str__(self):
        return f"{self.device} MSE"

    def remove_atexit_cleanup(self):
        atexit.unregister(self.exit)

    def exit(self):
        self.goodbye()

    def _drain_pending(self):
        deadline = time.monotonic() + 1.0
        for count in range(65):
            if not self.mnoc.is_message_ready():
                return
            if count == 64:
                raise GpuRpcTimeout(f"{self} too many pending MSE messages before HELLO")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise GpuRpcTimeout(f"{self} timeout draining pending messages before HELLO")
            data = self.mnoc.receive_data(timeout=remaining)
            _logger.warning(f"{self} draining pending MSE message before HELLO: "
                    f"header={[hex(d) for d in data[:4]]} dwords={len(data)}")

    def send_cmd(self, cmd_class, cmd_opcode, cmd_data, reset=False):
        mse_header = MseHeader()
        mse_header.ctxid = self.context_id
        self.context_id = (self.context_id % 0xffff) + 1
        mse_header.cmd_class = cmd_class
        mse_header.cmd_opcode = cmd_opcode
        mse_header.credit = 8
        mse_header.flags_reset = 1 if reset else 0

        mse_header.ssid = 9
        mse_header.dsid = 4

        data_to_send = mse_header.to_int_array() + cmd_data

        self.mnoc.send_data(data_to_send)

        _logger.debug(f"{self} TX header {[hex(d) for d in data_to_send[:4]]} payload_dwords={len(cmd_data)}")
        return self.process_incoming(mse_header)

    def process_incoming(self, expected_header):
        deadline = time.monotonic() + 1.0
        expected = (expected_header.version, expected_header.ssid, expected_header.dsid,
                    expected_header.ctxid, expected_header.cmd_class, expected_header.cmd_opcode)
        for _ in range(64):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise GpuRpcTimeout(f"{self} timeout waiting for response {expected}")
            resp_data = self.mnoc.receive_data(timeout=remaining)
            if len(resp_data) < 4:
                raise GpuError(f"{self} short MSE header: {len(resp_data)} dwords; expected response {expected}")
            mse_header = MseHeader()
            mse_header.from_int_array(resp_data[:4])
            observed = (mse_header.version, mse_header.ssid, mse_header.dsid,
                        mse_header.ctxid, mse_header.cmd_class, mse_header.cmd_opcode)
            _logger.debug(f"{self} RX expected={expected} header {[hex(d) for d in resp_data[:4]]} "
                  f"payload_dwords={len(resp_data) - 4}")
            if not mse_header.is_response or observed != expected:
                _logger.warning(f"{self} discarding unexpected MSE message: expected={expected} "
                        f"received={observed} response={mse_header.is_response} "
                        f"status={mse_header.status:#x} payload_dwords={len(resp_data) - 4}")
                continue
            if mse_header.status != 0:
                raise GpuError(f"{self} MSE response {expected} failed: status={mse_header.status:#x}")
            return resp_data[4:]
        raise GpuRpcTimeout(f"{self} too many unexpected MSE messages waiting for response {expected}")

    def _negotiate(self):
        resp = self.send_cmd(1, 0, [0, 0], reset=True)
        if len(resp) != 2 or (resp[0] & 0xff) != 0:
            try:
                self.goodbye()
            except Exception as err:
                _logger.warning(f"{self} failed to close NvWatch session after invalid HELLO reply: {err}")
            raise GpuError(f"{self} invalid version negotiation response: {len(resp)} dwords, "
                           f"chosen_version={(resp[0] & 0xff) if resp else None}")

    def portlist_status(self):
        LINKS_PER_GROUP = 18
        num_links = self.device.nvlink_unit.num_nvlinks
        num_groups = (num_links + LINKS_PER_GROUP - 1) // LINKS_PER_GROUP
        all_link_states = []

        for group in range(num_groups):
            group_start = group * LINKS_PER_GROUP
            group_size = min(LINKS_PER_GROUP, num_links - group_start)
            local_mask = (1 << group_size) - 1
            link_mask = local_mask | (group << LINKS_PER_GROUP)
            resp = self.send_cmd(2, 2, [link_mask])
            minimum_dwords = 1 + (group_size + 1) // 2
            if not minimum_dwords <= len(resp) <= 10:
                raise GpuError(f"{self} invalid portlist response length: {len(resp)} dwords "
                               f"for mask {link_mask:#x}; expected {minimum_dwords}..10")
            _logger.debug(f"{self} PORTLIST request_mask={link_mask:#x} response_mask={resp[0]:#x} "
                  f"state_words={[hex(d) for d in resp[1:]]}")
            if resp[0] != link_mask:
                raise GpuError(f"{self} portlist response mask {resp[0]:#x} does not match request {link_mask:#x}")

            group_states = [s for dword in resp[1:] for s in (dword & 0xffff, (dword >> 16) & 0xffff)]
            all_link_states.extend(group_states[:group_size])


        link_state_map = {
            1: "down",
            2: "up",
            4: "sleep",
            5: "down_lock",
            6: "polling",
            7: "training",
            8: "training_failure",
            9: "training_failure_locked",
           10: "physical_up",
        }

        port_status_map = {
            1: "disabled",
            2: "enabled",
            3: "inoperable",
        }

        nice_link_states = []
        for s in all_link_states:
            status = s >> 8
            status_name = port_status_map.get(status, f"unknown_status_{status:#x}")
            if status_name == "enabled":
                state = s & 0xff
                nice_link_states.append(link_state_map.get(state, f"unknown_state_{state:#x}"))
            else:
                nice_link_states.append(status_name)

        return nice_link_states

    def goodbye(self):
        resp = self.send_cmd(2, 11, [])
        if resp:
            raise GpuError(f"{self} invalid goodbye response: expected empty payload, got {len(resp)} dwords")

    def get_platform_info(self):
        platform_info_raw = self.send_cmd(2, 0x30, [])
        platform_info = GetPlatformInfoRsp()
        platform_info.from_int_array(platform_info_raw)
        return platform_info

