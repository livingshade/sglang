"""PD control-plane wire format: version negotiation and the v1 codec.

Each prefill rank advertises on ``PUT /route`` its transfer backend and, as two
parallel lists, the header layout versions (the header's ``Ver``) it speaks and
the inclusive ``[min, max]`` transport payload versions (``Trans Version``) it
speaks under each. Decode reads them from ``GET /route`` and picks the highest
common ``Ver`` whose transport ranges overlap, then the highest common
``Trans Version`` within it, before sending any ZMQ message. ``Ver`` 0 is each
backend's legacy headerless frame format, and only ``Trans Version`` 0 goes with it.

A v1 message is frame 0 = 8-byte header || MessagePack body, then one ZMQ frame
per blob the body references. Legacy frame 0 never starts with byte 0xFF.
"""

from __future__ import annotations

import enum
import struct
from typing import Dict, List, Optional, Sequence, Tuple, Type

import msgspec
import numpy as np

from sglang.srt.disaggregation.common.messages import (
    AbortAck,
    AbortNotification,
    AuxData,
    Bootstrap,
    ChunkReadyV1,
    Inbound,
    KvStatus,
    Register,
    StagingReqV1,
    StagingRspV1,
    Transfer,
    WatermarkV1,
    WireError,
    WireVersion,
)

VersionRange = Tuple[int, int]
# Header Ver -> inclusive (min, max) Trans Version spoken under it.
SupportedVersions = Dict[int, VersionRange]

# Also what a prefill that predates negotiation speaks.
LEGACY_VERSIONS: SupportedVersions = {0: (0, 0)}


def encode_route_versions(
    versions: SupportedVersions,
) -> Tuple[List[int], List[List[int]]]:
    """The ``(wire_versions, transport_versions)`` lists sent on ``/route``."""
    wire_versions = sorted(versions)
    return wire_versions, [list(versions[ver]) for ver in wire_versions]


def decode_route_versions(
    wire_versions: Optional[List[int]], transport_versions: Optional[List[List[int]]]
) -> Optional[SupportedVersions]:
    """None when the prefill predates negotiation and sent neither list."""
    if wire_versions is None:
        return None
    return {
        int(ver): (int(lowest), int(highest))
        for ver, (lowest, highest) in zip(
            wire_versions, transport_versions, strict=True
        )
    }


def negotiate_versions(
    *, local: SupportedVersions, remote: Optional[SupportedVersions]
) -> Tuple[int, int]:
    """The ``(Ver, Trans Version)`` pair to speak with the remote."""
    if remote is None:
        remote = LEGACY_VERSIONS
    for ver in sorted(local.keys() & remote.keys(), reverse=True):
        lowest = max(local[ver][0], remote[ver][0])
        highest = min(local[ver][1], remote[ver][1])
        if lowest <= highest:
            return ver, highest
    raise RuntimeError(
        f"No common PD wire version: prefill speaks {remote}, decode speaks "
        f"{local} (header Ver -> Trans Version range). Upgrade the older server."
    )


def cap_versions(
    versions: SupportedVersions, max_ver: Optional[int]
) -> SupportedVersions:
    """Drop the header Vers above ``max_ver`` (None keeps them all)."""
    if max_ver is None:
        return versions
    capped = {ver: span for ver, span in versions.items() if ver <= max_ver}
    if not capped:
        raise ValueError(
            f"SGLANG_DISAGGREGATION_MAX_WIRE_VERSION={max_ver} leaves no PD wire "
            f"version of {versions}"
        )
    return capped


# ======== v1 header ========

WIRE_MARKER = 0xFF
# Marker, Ver, Trans, Trans Version, Msg Type, Reserved; big-endian.
_HEADER = struct.Struct(">BHBHBB")
HEADER_SIZE = _HEADER.size


class TransportId(enum.IntEnum):
    FAKE = 0
    MOONCAKE = 1
    NIXL = 2
    MORI = 3
    ASCEND = 4


class MsgType(enum.IntEnum):
    # 0x01-0x7F shared; 0x80-0xFE transport-private.
    REGISTER = 0x01
    TRANSFER = 0x02
    KV_STATUS = 0x03
    ABORT = 0x04
    ABORT_ACK = 0x05
    CHUNK_READY = 0x06
    STAGING_REQ = 0x07
    STAGING_RSP = 0x08
    WATERMARK = 0x09
    AUX_DATA = 0x0A
    BOOTSTRAP = 0x0B


SHARED_BODIES: Dict[MsgType, Type[msgspec.Struct]] = {
    MsgType.REGISTER: Register,
    MsgType.TRANSFER: Transfer,
    MsgType.KV_STATUS: KvStatus,
    MsgType.ABORT: AbortNotification,
    MsgType.ABORT_ACK: AbortAck,
    MsgType.CHUNK_READY: ChunkReadyV1,
    MsgType.STAGING_REQ: StagingReqV1,
    MsgType.STAGING_RSP: StagingRspV1,
    MsgType.WATERMARK: WatermarkV1,
    MsgType.AUX_DATA: AuxData,
    MsgType.BOOTSTRAP: Bootstrap,
}


def is_v1(frame0: bytes) -> bool:
    return len(frame0) > 0 and frame0[0] == WIRE_MARKER


def peek_msg_type(frame0: bytes) -> Optional[int]:
    """A v1 message's type, read without validating or decoding it."""
    return frame0[6] if len(frame0) >= HEADER_SIZE else None


def _encode_numpy_int(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    raise NotImplementedError(f"Cannot encode {type(obj)} in a PD control message")


class WireCodec:
    """Encodes and decodes one transport's v1 messages."""

    _encoder = msgspec.msgpack.Encoder(enc_hook=_encode_numpy_int)

    def __init__(
        self,
        *,
        transport: TransportId,
        versions: SupportedVersions,
        bodies: Dict[Tuple[MsgType, int], Type[msgspec.Struct]],
    ):
        self.transport = transport
        self.versions = versions
        self._decoders = {
            key: msgspec.msgpack.Decoder(body) for key, body in bodies.items()
        }
        # Keyed by Trans Version too, so a body is only sent in a version that
        # defines it.
        self._msg_types = {
            (body, trans_ver): msg_type
            for (msg_type, trans_ver), body in bodies.items()
        }

    def accepts(self, version: WireVersion) -> bool:
        # Ver 0 is legacy, which never carries a header.
        span = self.versions.get(version.ver) if version.ver > 0 else None
        return span is not None and span[0] <= version.trans_ver <= span[1]

    def encode(
        self,
        body: msgspec.Struct,
        *,
        version: WireVersion,
        blobs: Sequence[bytes] = (),
    ) -> List[bytes]:
        msg_type = self._msg_types.get((type(body), version.trans_ver))
        if msg_type is None:
            raise ValueError(
                f"{type(body).__name__} is not a message of Trans Version "
                f"{version.trans_ver}"
            )
        frame0 = bytearray(
            _HEADER.pack(
                WIRE_MARKER,
                version.ver,
                self.transport,
                version.trans_ver,
                msg_type,
                0,
            )
        )
        self._encoder.encode_into(body, frame0, HEADER_SIZE)
        return [bytes(frame0), *blobs]

    def decode(self, frames: Sequence[bytes]) -> Inbound:
        """Raises WireError or msgspec.DecodeError on a message to drop."""
        frame0 = frames[0]
        if len(frame0) < HEADER_SIZE:
            raise WireError(f"header of {len(frame0)} bytes")
        _, ver, transport, trans_ver, msg_type, reserved = _HEADER.unpack_from(frame0)
        if reserved != 0:
            raise WireError(f"reserved header byte {reserved}")
        if transport != self.transport:
            raise WireError(
                f"transport {transport}, expected {self.transport.name.lower()}"
            )
        version = WireVersion(ver=ver, trans_ver=trans_ver)
        if not self.accepts(version):
            raise WireError(f"unsupported version {version}, speaks {self.versions}")
        decoder = self._decoders.get((msg_type, trans_ver))
        if decoder is None:
            raise WireError(f"unknown message type {msg_type:#x} at {version}")
        body = decoder.decode(memoryview(frame0)[HEADER_SIZE:])
        return Inbound(version=version, body=body, blobs=frames[1:])


def shared_bodies(trans_ver: int) -> Dict[Tuple[MsgType, int], Type[msgspec.Struct]]:
    return {(msg_type, trans_ver): body for msg_type, body in SHARED_BODIES.items()}
