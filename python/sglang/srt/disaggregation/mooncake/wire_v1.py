"""Mooncake's Trans Version 1: the transport-private part of a v1 message.

A REGISTER carries this export as its own blob frame; the shared message
bodies come from ``common.messages``.
"""

from __future__ import annotations

from typing import List

import msgspec

from sglang.srt.disaggregation.common.messages import WireError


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
