"""PD control-plane messages shared by every transfer backend.

Each struct is what a backend's legacy parser produces and, except for the
staging messages, also the body of a v1 message. The staging messages' legacy
structs carry the prefill's transport key for the decode rank; their ``*V1``
bodies name the decode rank by address instead, like every other v1 message.
Bodies are ``array_like`` (fields go on the wire by position) and
receivers reject unknown trailing fields, so changing a body's fields needs a
new Trans Version. Large index arrays travel as separate ZMQ frames referenced
by ``BlobRef``.
"""

from __future__ import annotations

import logging
from typing import List, NamedTuple, Optional, Sequence

import msgspec
import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)

ABORT_TAG = b"ABORT"
ABORT_ACK_TAG = b"ABORT_ACK"
BOOTSTRAP_TAG = b"BOOTSTRAP"
CHUNK_READY_TAG = b"CHUNK_READY"
STAGING_REQ_TAG = b"STAGING_REQ"
STAGING_RSP_TAG = b"STAGING_RSP"
WATERMARK_TAG = b"WATERMARK"

# 0-based index into the message's ZMQ frames[1:].
BlobRef = int


class WireVersion(NamedTuple):
    """A (header Ver, Trans Version) pair; (0, 0) is a backend's legacy format."""

    ver: int
    trans_ver: int


LEGACY_WIRE = WireVersion(ver=0, trans_ver=0)


class WireError(ValueError):
    """A received message this rank must drop."""


class Inbound(NamedTuple):
    """A received message: its body, and the frames its BlobRefs index."""

    version: WireVersion
    body: msgspec.Struct
    blobs: Sequence[bytes] = ()

    def blob(self, ref: BlobRef) -> bytes:
        if not 0 <= ref < len(self.blobs):
            raise WireError(f"blob {ref} of {len(self.blobs)}")
        return self.blobs[ref]

    def int32s(self, ref: BlobRef) -> npt.NDArray[np.int32]:
        buf = self.blob(ref)
        if len(buf) % 4:
            raise WireError(f"int32 blob {ref} has {len(buf)} bytes")
        return np.frombuffer(buf, dtype="<i4")


def int32_blob(values) -> bytes:
    return np.ascontiguousarray(values, dtype="<i4").tobytes()


class _Message(
    msgspec.Struct,
    array_like=True,
    forbid_unknown_fields=True,
    omit_defaults=True,
    frozen=True,
):
    pass


class Register(_Message):
    """Decode rank -> prefill rank, once per rank pair before any Transfer."""

    host: str
    port: int
    # Transport-private buffer description, decoded by the header's Trans Version.
    export: BlobRef
    tp_rank: int
    attn_tp_size: int
    # 0 when a pool has no full-token contiguous KV.
    kv_item_len: int
    kv_item_lens: List[int] = []
    # None unless the decode exchanges metadata buffer sizes.
    aux_item_lens: Optional[List[int]] = None
    state_item_lens: List[List[int]] = []
    state_dim_per_tensor: List[List[int]] = []
    kv_layer_ids: List[int] = []
    state_layer_ids: List[List[int]] = []
    dcp_size: int = 1
    dcp_rank: int = 0
    draft_rows_dcp_collapsed: bool = False
    num_draft_entries: Optional[int] = None
    needs_full_draft_kv: bool = True
    staging_total_size: int = 0
    staging_slot_layer_ids: List[int] = []


class Transfer(_Message):
    """Decode rank -> prefill rank, per request: where to write its KV."""

    room: int
    # The sending decode rank; (host, port) is the peer key.
    host: str
    port: int
    required_dst_info_num: int
    is_dummy: bool = False
    # int32 page indices; None on a dummy rank.
    kv_indices: Optional[BlobRef] = None
    aux_index: Optional[int] = None
    # One int32 blob per state component, parallel to the receiver's state_types.
    state_indices: List[BlobRef] = []
    decode_prefix_len: int = 0
    device_kv_indices: Optional[BlobRef] = None


class KvStatus(_Message):
    """Prefill rank -> decode rank: bootstrap readiness or transfer outcome."""

    room: int
    status: int
    prefill_rank: int
    failure_reason: Optional[str] = None


class AbortNotification(_Message):
    """Decode rank -> prefill rank. The return address and generation are absent
    when decode does not wait for an ack."""

    room: int
    decode_ip: Optional[str] = None
    decode_port: Optional[int] = None
    generation: Optional[int] = None

    @classmethod
    def from_zmq_legacy(cls, msg: List[bytes]) -> Optional[AbortNotification]:
        if len(msg) < 2:
            logger.warning("Malformed ABORT message: too few frames (%d)", len(msg))
            return None

        try:
            room = int(msg[1].decode("ascii"))
        except (ValueError, UnicodeDecodeError):
            logger.warning("Malformed ABORT message: invalid room field %r", msg[1])
            return None

        if len(msg) < 4:
            return cls(room=room)

        try:
            decode_ip = msg[2].decode("ascii")
            decode_port = int(msg[3].decode("ascii"))
        except (ValueError, UnicodeDecodeError):
            logger.warning("Malformed ABORT message: invalid return address")
            return cls(room=room)

        generation = None
        if len(msg) >= 5:
            try:
                generation = int(msg[4].decode("ascii"))
            except (ValueError, UnicodeDecodeError):
                logger.warning("Malformed ABORT message: invalid generation")
        return cls(
            room=room,
            decode_ip=decode_ip,
            decode_port=decode_port,
            generation=generation,
        )

    def to_zmq_legacy(self) -> List[bytes]:
        frames = [ABORT_TAG, str(self.room).encode("ascii")]
        if self.decode_ip is not None and self.decode_port is not None:
            frames.extend(
                [
                    self.decode_ip.encode("ascii"),
                    str(self.decode_port).encode("ascii"),
                ]
            )
            if self.generation is not None:
                frames.append(str(self.generation).encode("ascii"))
        return frames

    def deferred_ack_target(self) -> Optional[AckTarget]:
        if self.decode_ip is None or self.decode_port is None:
            return None
        if self.generation is None:
            # Normal for a decode that did not arm (e.g. a prealloc abort before
            # metadata was published): it does not wait for an ACK. An older
            # decode that does wait falls back to its release timeout.
            logger.debug(
                "Generation-less ABORT for room %s; no deferred ACK", self.room
            )
            return None
        return AckTarget(self.decode_ip, self.decode_port, self.generation)


class AbortAck(_Message):
    """Prefill rank -> decode rank: the aborted room's transfer drained."""

    room: int
    prefill_rank: int
    generation: Optional[int] = None

    @classmethod
    def from_zmq_legacy(cls, msg: List[bytes]) -> Optional[AbortAck]:
        if len(msg) < 3:
            logger.warning("Incomplete ABORT_ACK received")
            return None
        try:
            return cls(
                room=int(msg[1].decode("ascii")),
                prefill_rank=int(msg[2].decode("ascii")),
                generation=(int(msg[3].decode("ascii")) if len(msg) >= 4 else None),
            )
        except (ValueError, UnicodeDecodeError):
            logger.warning("Malformed ABORT_ACK received")
            return None

    def to_zmq_legacy(self) -> List[bytes]:
        frames = [
            ABORT_ACK_TAG,
            str(self.room).encode("ascii"),
            str(self.prefill_rank).encode("ascii"),
        ]
        if self.generation is not None:
            frames.append(str(self.generation).encode("ascii"))
        return frames


class AckTarget(NamedTuple):
    ip: str
    port: int
    generation: int


class Bootstrap(_Message):
    """Decode rank -> prefill rank under deferred decode allocation: the
    endpoint to tell when the room's prefill is ready."""

    room: int
    host: str
    port: int

    def to_zmq_legacy(self) -> List[bytes]:
        return [
            BOOTSTRAP_TAG,
            str(self.room).encode("ascii"),
            self.host.encode("ascii"),
            str(self.port).encode("ascii"),
        ]


class AuxData(_Message):
    """Prefill rank -> decode rank: one metadata buffer row sent over TCP."""

    room: int
    buffer_index: int
    aux_index: int
    data: BlobRef


class ChunkReady(_Message):
    """Prefill rank -> decode rank: a staging chunk's RDMA write completed."""

    room: int
    chunk_idx: int
    page_start: int
    num_pages: int
    # The prefill's key for the decode rank, which names the chunk's writer.
    writer_id: str
    prefill_rank: Optional[int] = None

    @classmethod
    def from_zmq_legacy(cls, msg: List[bytes]) -> Optional[ChunkReady]:
        try:
            room, chunk_idx, page_start, num_pages = (
                int(part.decode("ascii")) for part in msg[1:5]
            )
            writer_id = msg[5].decode("ascii")
        except (IndexError, ValueError, UnicodeDecodeError):
            logger.warning("Dropping malformed CHUNK_READY message")
            return None
        return cls(
            room=room,
            chunk_idx=chunk_idx,
            page_start=page_start,
            num_pages=num_pages,
            writer_id=writer_id,
        )

    def to_zmq_legacy(self) -> List[bytes]:
        return [
            CHUNK_READY_TAG,
            str(self.room).encode("ascii"),
            str(self.chunk_idx).encode("ascii"),
            str(self.page_start).encode("ascii"),
            str(self.num_pages).encode("ascii"),
            self.writer_id.encode("ascii"),
            str(self.prefill_rank).encode("ascii"),
        ]


class StagingReq(_Message):
    """Prefill rank -> decode rank: allocate staging for one chunk."""

    room: int
    chunk_idx: int
    num_pages: int
    # The prefill's key for this decode rank, echoed in StagingRsp and Watermark.
    session_id: str
    pp_rank: Optional[int] = None

    @classmethod
    def from_zmq_legacy(cls, msg: List[bytes]) -> StagingReq:
        return cls(
            room=int(msg[1].decode("ascii")),
            chunk_idx=int(msg[2].decode("ascii")),
            num_pages=int(msg[3].decode("ascii")),
            session_id=msg[4].decode("ascii"),
            pp_rank=int(msg[5].decode("ascii")) if len(msg) > 5 else None,
        )

    def to_zmq_legacy(self) -> List[bytes]:
        frames = [
            STAGING_REQ_TAG,
            str(self.room).encode("ascii"),
            str(self.chunk_idx).encode("ascii"),
            str(self.num_pages).encode("ascii"),
            self.session_id.encode("ascii"),
        ]
        if self.pp_rank is not None:
            frames.append(str(self.pp_rank).encode("ascii"))
        return frames


class StagingRsp(_Message):
    """Decode rank -> prefill rank: where the chunk's staging region is."""

    room: int
    chunk_idx: int
    offset: int
    round: int
    end: int
    session_id: str

    @classmethod
    def from_zmq_legacy(cls, msg: List[bytes]) -> StagingRsp:
        return cls(
            room=int(msg[1].decode("ascii")),
            chunk_idx=int(msg[2].decode("ascii")),
            offset=int(msg[3].decode("ascii")),
            round=int(msg[4].decode("ascii")),
            end=int(msg[5].decode("ascii")),
            session_id=msg[6].decode("ascii"),
        )

    def to_zmq_legacy(self) -> List[bytes]:
        return [
            STAGING_RSP_TAG,
            str(self.room).encode("ascii"),
            str(self.chunk_idx).encode("ascii"),
            str(self.offset).encode("ascii"),
            str(self.round).encode("ascii"),
            str(self.end).encode("ascii"),
            self.session_id.encode("ascii"),
        ]


class Watermark(_Message):
    """Decode rank -> prefill rank: how far the staging ring has been freed."""

    round: int
    tail: int
    session_id: str

    @classmethod
    def from_zmq_legacy(cls, msg: List[bytes]) -> Watermark:
        return cls(
            round=int(msg[1].decode("ascii")),
            tail=int(msg[2].decode("ascii")),
            session_id=msg[3].decode("ascii") if len(msg) > 3 else "",
        )

    def to_zmq_legacy(self) -> List[bytes]:
        return [
            WATERMARK_TAG,
            str(self.round).encode("ascii"),
            str(self.tail).encode("ascii"),
            self.session_id.encode("ascii"),
        ]


# ======== v1 staging bodies ========
# A decode rank is named by its REGISTER address; a message to a decode rank
# needs no name at all, since the receiver is the decode rank itself.


class ChunkReadyV1(_Message):
    """v1 body of CHUNK_READY."""

    room: int
    chunk_idx: int
    page_start: int
    num_pages: int
    prefill_rank: Optional[int] = None


class StagingReqV1(_Message):
    """v1 body of STAGING_REQ."""

    room: int
    chunk_idx: int
    num_pages: int
    pp_rank: Optional[int] = None


class StagingRspV1(_Message):
    """v1 body of STAGING_RSP; (host, port) is the sending decode rank."""

    room: int
    chunk_idx: int
    offset: int
    round: int
    end: int
    host: str
    port: int


class WatermarkV1(_Message):
    """v1 body of WATERMARK; (host, port) is the sending decode rank."""

    round: int
    tail: int
    host: str
    port: int
