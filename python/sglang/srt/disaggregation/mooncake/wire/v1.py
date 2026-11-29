"""Mooncake's Trans Version 1: the body each message type carries, and the
REGISTER export, which travels as its own blob frame.
"""

from __future__ import annotations

from typing import List

import msgspec

from sglang.srt.disaggregation.common.header import MsgType
from sglang.srt.disaggregation.common.messages import (
    AbortAck,
    AbortNotification,
    AuxData,
    Bootstrap,
    ChunkReadyV1,
    KvStatus,
    Register,
    StagingReqV1,
    StagingRspV1,
    Transfer,
    WatermarkV1,
    WireError,
)

TRANS_VERSION = 1

BODIES = {
    (MsgType.REGISTER, TRANS_VERSION): Register,
    (MsgType.TRANSFER, TRANS_VERSION): Transfer,
    (MsgType.KV_STATUS, TRANS_VERSION): KvStatus,
    (MsgType.ABORT, TRANS_VERSION): AbortNotification,
    (MsgType.ABORT_ACK, TRANS_VERSION): AbortAck,
    (MsgType.CHUNK_READY, TRANS_VERSION): ChunkReadyV1,
    (MsgType.STAGING_REQ, TRANS_VERSION): StagingReqV1,
    (MsgType.STAGING_RSP, TRANS_VERSION): StagingRspV1,
    (MsgType.WATERMARK, TRANS_VERSION): WatermarkV1,
    (MsgType.AUX_DATA, TRANS_VERSION): AuxData,
    (MsgType.BOOTSTRAP, TRANS_VERSION): Bootstrap,
}


class MooncakeExport(
    msgspec.Struct,
    array_like=True,
    forbid_unknown_fields=True,
    omit_defaults=True,
    frozen=True,
):
    """A decode rank's Mooncake buffers, opaque to the shared protocol."""

    session_id: str
    kv_ptrs: List[int]
    aux_ptrs: List[int]
    state_data_ptrs: List[List[int]] = []
    staging_base_ptr: int = 0


_export_encoder = msgspec.msgpack.Encoder()
_export_decoder = msgspec.msgpack.Decoder(MooncakeExport)


def encode_export(export: MooncakeExport) -> bytes:
    return _export_encoder.encode(export)


def decode_export(buf: bytes) -> MooncakeExport:
    # One export layout so far: Trans Version 1's, which a legacy REGISTER is
    # also repacked into.
    try:
        return _export_decoder.decode(buf)
    except msgspec.DecodeError as e:
        raise WireError(f"REGISTER export does not decode: {e}") from e
