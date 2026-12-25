"""Single-threaded MPI 3+ for Python 3.12+ on POSIX.

Launch with the MPI installation matching MPI_LIB (optional library path).
Call from the main thread. All ranks must enter wrapper collectives in order.
Collectives first check arguments across ranks. Vector transfers also exchange
block lengths. A missing rank or an unmatched blocking send can still hang the job.

Use disjoint C-contiguous buffers. Except for reductions, transfers preserve
raw bytes only. Agree on shape, dtype and byte order. Read-only inputs other
than bytes are copied. MPI errors may abort the job. MPI-4 large counts are
used when available, otherwise counts and vector offsets must fit a C int.
"""

import atexit
import ctypes
import os
import re
from collections.abc import Buffer
from functools import cache
from itertools import accumulate
from threading import current_thread, main_thread
from typing import Any

from .operator import index

(
    _BARRIER,
    _BCAST,
    _GATHER,
    _SCATTER,
    _ALLGATHER,
    _GATHERV,
    _SCATTERV,
    _ALLGATHERV,
    _REDUCE,
) = range(9)
_OPS = ("sum", "min", "max")
_TYPES = ("i", "q", "f", "d")


def _load_mpi_lib() -> ctypes.CDLL:
    path = os.getenv("MPI_LIB")
    if path:
        return ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
    process = ctypes.CDLL(None)
    if hasattr(process, "MPI_Initialized"):
        return process
    for name in (
        "libmpi.so",
        "libmpi.so.40",
        "libmpi.so.12",
        "libmpich.so.12",
        "libmpi.dylib",
        "libmpi_abi.so.1",
    ):
        try:
            return ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            continue
    raise OSError("Set MPI_LIB to the MPI shared library used by your launcher")


def _check(code: int, function: Any, args: tuple) -> int:
    if code:
        raise RuntimeError(f"{function.__name__} returned MPI error {code}")
    return code


def _flag(function: Any) -> bool:
    value = ctypes.c_int()
    function(ctypes.byref(value))
    return bool(value.value)


class _MPI:
    def __init__(self) -> None:
        lib = self.lib = _load_mpi_lib()

        def bind(name: str, *types: type) -> Any:
            fn = getattr(lib, "MPI_" + name)
            fn.argtypes = types
            fn.restype = ctypes.c_int
            fn.errcheck = _check
            return fn

        bind("Initialized", ctypes.POINTER(ctypes.c_int))
        bind("Finalized", ctypes.POINTER(ctypes.c_int))
        bind("Init", ctypes.c_void_p, ctypes.c_void_p)
        bind("Finalize")
        bind("Is_thread_main", ctypes.POINTER(ctypes.c_int))
        self.active()
        major, minor = ctypes.c_int(), ctypes.c_int()
        if hasattr(lib, "MPI_Abi_get_version"):
            bind(
                "Abi_get_version",
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
            )(ctypes.byref(major), ctypes.byref(minor))

        # Handles in _TYPES and _OPS order, from each implementation's mpi.h.
        if major.value == 1:
            handle = ctypes.c_void_p
            self.world, self.byte, tag_key = 0x101, 0x247, 501
            self.types = (0x209, 0x20B, 0x210, 0x214)
            self.ops = (0x21, 0x22, 0x23)
        elif major.value > 1:
            raise RuntimeError(f"Unsupported MPI ABI version {major.value}")
        elif hasattr(lib, "ompi_mpi_comm_world"):

            def symbol(name: str) -> int:
                return ctypes.addressof(ctypes.c_char.in_dll(lib, "ompi_mpi_" + name))

            handle = ctypes.c_void_p
            self.world, self.byte, tag_key = symbol("comm_world"), symbol("byte"), 0
            self.types = tuple(map(symbol, ("int", "long_long_int", "float", "double")))
            self.ops = tuple(symbol("op_" + op) for op in _OPS)
        else:
            # Reject unknown ABIs before passing any implementation-specific handle.
            version = ctypes.create_string_buffer(8192)
            length = ctypes.c_int()
            bind("Get_library_version", ctypes.c_void_p, ctypes.POINTER(ctypes.c_int))(
                version, ctypes.byref(length)
            )
            if not version.value.startswith(
                (b"MPICH", b"Intel(R) MPI", b"MVAPICH", b"Cray MPICH")
            ):
                raise RuntimeError("Unrecognized MPI ABI. Check MPI_LIB.")
            handle = ctypes.c_int
            self.world, self.byte, tag_key = 0x44000000, 0x4C00010D, 0x64400001
            self.types = (0x4C000405, 0x4C000809, 0x4C00040A, 0x4C00080B)
            self.ops = (0x58000003, 0x58000002, 0x58000001)

        bind("Comm_rank", handle, ctypes.POINTER(ctypes.c_int))
        bind("Comm_size", handle, ctypes.POINTER(ctypes.c_int))
        bind(
            "Comm_get_attr",
            handle,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
        )
        bind("Barrier", handle)
        bind("Abort", handle, ctypes.c_int)
        self.exchange = bind(
            "Allgather",
            ctypes.c_void_p,
            ctypes.c_int,
            handle,
            ctypes.c_void_p,
            ctypes.c_int,
            handle,
            handle,
        )
        suffix = "_c" if hasattr(lib, "MPI_Send_c") else ""
        count = self.count = ctypes.c_int64 if suffix else ctypes.c_int
        self.offset = ctypes.c_ssize_t if suffix else ctypes.c_int
        self.limit = (1 << (8 * ctypes.sizeof(count) - 1)) - 1
        buf = (ctypes.c_void_p, count, handle)
        vector = (
            ctypes.c_void_p,
            ctypes.POINTER(count),
            ctypes.POINTER(self.offset),
            handle,
        )
        self.send = bind("Send" + suffix, *buf, ctypes.c_int, ctypes.c_int, handle)
        self.recv = bind(
            "Recv" + suffix, *buf, ctypes.c_int, ctypes.c_int, handle, ctypes.c_void_p
        )
        self.sendrecv = bind(
            "Sendrecv" + suffix,
            *buf,
            ctypes.c_int,
            ctypes.c_int,
            *buf,
            ctypes.c_int,
            ctypes.c_int,
            handle,
            ctypes.c_void_p,
        )
        self.get_count = bind(
            "Get_count" + suffix, ctypes.c_void_p, handle, ctypes.POINTER(count)
        )
        self.bcast = bind("Bcast" + suffix, *buf, ctypes.c_int, handle)
        self.gather = bind("Gather" + suffix, *buf, *buf, ctypes.c_int, handle)
        self.scatter = bind("Scatter" + suffix, *buf, *buf, ctypes.c_int, handle)
        self.allgather = bind("Allgather" + suffix, *buf, *buf, handle)
        self.gatherv = bind("Gatherv" + suffix, *buf, *vector, ctypes.c_int, handle)
        self.scatterv = bind("Scatterv" + suffix, *vector, *buf, ctypes.c_int, handle)
        self.allgatherv = bind("Allgatherv" + suffix, *buf, *vector, handle)
        self.reduce = bind(
            "Reduce" + suffix, ctypes.c_void_p, *buf, handle, ctypes.c_int, handle
        )
        self.allreduce = bind(
            "Allreduce" + suffix, ctypes.c_void_p, *buf, handle, handle
        )

        if not _flag(lib.MPI_Initialized):
            lib.MPI_Init(None, None)
            atexit.register(self.finalize)
        elif not _flag(lib.MPI_Is_thread_main):
            raise RuntimeError("MPI was initialized on another thread")
        rank, size = ctypes.c_int(), ctypes.c_int()
        lib.MPI_Comm_rank(self.world, ctypes.byref(rank))
        lib.MPI_Comm_size(self.world, ctypes.byref(size))
        self.rank, self.size = rank.value, size.value
        launched = os.getenv("OMPI_COMM_WORLD_SIZE") or os.getenv("PMI_SIZE")
        if launched and int(launched) != self.size:
            raise RuntimeError(f"MPI sees {self.size} ranks, launcher {launched}")
        bound, present = ctypes.POINTER(ctypes.c_int)(), ctypes.c_int()
        lib.MPI_Comm_get_attr(
            self.world, tag_key, ctypes.byref(bound), ctypes.byref(present)
        )
        if not present.value or not bound:
            raise RuntimeError("MPI_TAG_UB unavailable")
        self.tag_ub = bound.contents.value

    def active(self) -> None:
        if _flag(self.lib.MPI_Finalized):
            raise RuntimeError("MPI has already been finalized")

    def finalize(self) -> None:
        if not _flag(self.lib.MPI_Finalized):
            self.lib.MPI_Finalize()

    def peer(self, peer: int, tag: int = 0) -> int:
        peer = index(peer)
        if not 0 <= peer < self.size:
            raise ValueError(f"Rank must be in [0, {self.size})")
        if not 0 <= index(tag) <= self.tag_ub:
            raise ValueError(f"Tag must be in [0, {self.tag_ub}]")
        return peer

    def agree(
        self, kind: int, root: int, n: int, total: int = -1, *, variable: bool = False
    ) -> list[int]:
        """One maximum reduction checks both extrema for each fixed argument."""
        length = 0 if variable else n
        # Encode local failure as a positive rank plus one. All peers participate
        # even if one rejected its buffer before the data transfer.
        failed = self.rank + 1 if kind < 0 else 0
        record = ctypes.c_longlong * 7
        local = record(failed, kind, -kind, root, -root, length, -length)
        result = record()
        self.allreduce(
            local, result, len(local), self.types[1], self.ops[2], self.world
        )
        if result[0]:
            raise ValueError(f"Invalid collective arguments on rank {result[0] - 1}")
        if result[1] != -result[2] or result[3] != -result[4]:
            raise ValueError("Ranks disagree on collective, root, operation or dtype")
        if result[5] != -result[6]:
            raise ValueError("Ranks supplied different block sizes")
        if not variable:
            return []

        pair = ctypes.c_longlong * 2
        records = (pair * self.size)()
        self.exchange(
            pair(n, total), 2, self.types[1], records, 2, self.types[1], self.world
        )
        counts = [entry[0] for entry in records]
        expected = sum(counts)
        for rank, (_, capacity) in enumerate(records):
            if capacity >= 0 and capacity != expected:
                raise ValueError(
                    f"Rank {rank} expected {expected} bytes, got {capacity}"
                )
        return counts


@cache
def _runtime() -> _MPI:
    return _MPI()


def _mpi() -> _MPI:
    if current_thread() is not main_thread():
        raise RuntimeError("Call MPI from the main thread")
    m = _runtime()
    m.active()
    return m


def rank() -> int:
    """Return the zero-based rank in MPI_COMM_WORLD."""
    return _mpi().rank


def size() -> int:
    """Return the number of ranks in MPI_COMM_WORLD."""
    return _mpi().size


def partition(n: int, *, contiguous: bool = False) -> range:
    """Distribute indices cyclically or in balanced, contiguous rank order."""
    m = _mpi()
    n = index(n)
    if not contiguous:
        return range(m.rank, n, m.size)
    width, extra = divmod(max(n, 0), m.size)
    start = m.rank * width + min(m.rank, extra)
    return range(start, start + width + (m.rank < extra))


def barrier() -> None:
    """Synchronize ranks without a fixed polling delay."""
    m = _mpi()
    m.agree(_BARRIER, 0, 0)
    m.lib.MPI_Barrier(m.world)


def abort(code: int = 1) -> None:
    m = _mpi()
    code = index(code)
    if ctypes.c_int(code).value != code:
        raise OverflowError("Abort code exceeds C int")
    m.lib.MPI_Abort(m.world, code)


class _Buffer:
    def __init__(self, data: Buffer, writable: bool = False) -> None:
        view = memoryview(data)
        # Strip structured field names before looking for object/pointer codes.
        fmt = re.sub(r":[^:]*:", "", view.format)
        if not view.c_contiguous or re.search(r"[OP&z]|Z(?![fdg])", fmt):
            raise TypeError("Expected C-contiguous, pointer-free data")
        if writable and view.readonly:
            raise TypeError("Output must be writable")
        self.n = view.nbytes
        self.format = view.format
        self.itemsize = view.itemsize
        if not self.n:
            self.ptr = None
        elif view.readonly:
            self.ptr = ctypes.c_char_p(
                data if isinstance(data, bytes) else view.tobytes()
            )
        else:
            self.ptr = ctypes.byref(ctypes.c_char.from_buffer(view))

    def check(self, limit: int) -> None:
        if self.n > limit:
            raise OverflowError(f"MPI byte count exceeds {limit}")

    def disjoint(self, other: "_Buffer") -> None:
        a = ctypes.cast(self.ptr, ctypes.c_void_p).value
        b = ctypes.cast(other.ptr, ctypes.c_void_p).value
        if a and b and a < b + other.n and b < a + self.n:
            raise ValueError("Input and output overlap")


def send(data: Buffer, dest: int, tag: int = 0) -> None:
    """Blocking standard send. Pair with a matching receive."""
    m = _mpi()
    dest = m.peer(dest, tag)
    src = _Buffer(data)
    src.check(m.limit)
    m.send(src.ptr, src.n, m.byte, dest, index(tag), m.world)


def recv(data: Buffer, source: int, tag: int = 0) -> int:
    """Receive into writable storage and return the actual byte count."""
    m = _mpi()
    source = m.peer(source, tag)
    dst = _Buffer(data, True)
    dst.check(m.limit)
    # Aligned storage covers Open MPI, MPICH and standard ABI MPI_Status.
    status, count = (ctypes.c_int64 * 8)(), m.count()
    m.recv(dst.ptr, dst.n, m.byte, source, index(tag), m.world, status)
    m.get_count(status, m.byte, ctypes.byref(count))
    return count.value


def sendrecv(data: Buffer, dest: int, output: Buffer, source: int, tag: int = 0) -> int:
    """Send and receive together using one tag. Return bytes received."""
    m = _mpi()
    dest, source = m.peer(dest, tag), m.peer(source, tag)
    src, dst = _Buffer(data), _Buffer(output, True)
    src.check(m.limit)
    dst.check(m.limit)
    src.disjoint(dst)
    status, count = (ctypes.c_int64 * 8)(), m.count()
    m.sendrecv(
        src.ptr,
        src.n,
        m.byte,
        dest,
        index(tag),
        dst.ptr,
        dst.n,
        m.byte,
        source,
        index(tag),
        m.world,
        status,
    )
    m.get_count(status, m.byte, ctypes.byref(count))
    return count.value


def broadcast(data: Buffer, root: int = 0) -> None:
    """Copy root's bytes to equal-sized buffers on all other ranks."""
    m = _mpi()
    try:
        root = m.peer(root)
        buf = _Buffer(data, m.rank != root)
        buf.check(m.limit)
    except Exception:
        _reject(m)
        raise
    m.agree(_BCAST, root, buf.n)
    m.bcast(buf.ptr, buf.n, m.byte, root, m.world)


def _reject(m: _MPI) -> None:
    """Notify peers while preserving the local validation exception."""
    try:
        m.agree(-1, 0, 0)
    except ValueError:
        pass


def _transfer(kind: int, local: Buffer, aggregate: Buffer | None, root: int) -> None:
    m = _mpi()
    scatter = kind in (_SCATTER, _SCATTERV)
    everywhere = kind in (_ALLGATHER, _ALLGATHERV)
    variable = kind >= _GATHERV
    try:
        root = m.peer(root)
        block = _Buffer(local, scatter)
        block.check(m.limit)
        ptr, total = None, -1
        if everywhere or m.rank == root:
            if aggregate is None:
                raise TypeError("Missing collective buffer")
            full = _Buffer(aggregate, not scatter)
            block.disjoint(full)
            ptr, total = full.ptr, full.n
            if not variable and total != block.n * m.size:
                raise ValueError(f"Expected {block.n * m.size} bytes, got {total}")
    except Exception:
        _reject(m)
        raise
    counts = m.agree(kind, root, block.n, total, variable=variable)
    part = (block.ptr, block.n, m.byte)
    if variable:
        offsets = list(accumulate(counts[:-1], initial=0))
        if offsets[-1] >= 1 << (8 * ctypes.sizeof(m.offset) - 1):
            raise OverflowError("MPI displacement out of range")
        whole = (
            ptr,
            (m.count * m.size)(*counts),
            (m.offset * m.size)(*offsets),
            m.byte,
        )
    else:
        whole = (ptr, block.n, m.byte)
    if scatter:
        fn = m.scatterv if variable else m.scatter
        fn(*whole, *part, root, m.world)
    elif everywhere:
        fn = m.allgatherv if variable else m.allgather
        fn(*part, *whole, m.world)
    else:
        fn = m.gatherv if variable else m.gather
        fn(*part, *whole, root, m.world)


def gather(data: Buffer, output: Buffer | None = None, root: int = 0) -> None:
    """Collect equal blocks in rank order. Only root supplies output."""
    _transfer(_GATHER, data, output, root)


def scatter(data: Buffer | None, output: Buffer, root: int = 0) -> None:
    """Distribute equal blocks from root. Pass None for data elsewhere."""
    _transfer(_SCATTER, output, data, root)


def allgather(data: Buffer, output: Buffer) -> None:
    """Collect equal blocks in rank order on every rank."""
    _transfer(_ALLGATHER, data, output, 0)


def gatherv(data: Buffer, output: Buffer | None = None, root: int = 0) -> None:
    """Concatenate variable-sized inputs in rank order on root."""
    _transfer(_GATHERV, data, output, root)


def scatterv(data: Buffer | None, output: Buffer, root: int = 0) -> None:
    """Split root's data according to each rank's output byte count."""
    _transfer(_SCATTERV, output, data, root)


def allgatherv(data: Buffer, output: Buffer) -> None:
    """Concatenate variable-sized inputs in rank order on every rank."""
    _transfer(_ALLGATHERV, data, output, 0)


def _reduce(
    data: Buffer, output: Buffer | None, op: str, root: int, everywhere: bool
) -> None:
    m = _mpi()
    try:
        root = m.peer(root)
        operation = _OPS.index(op)
        src = _Buffer(data)
        fmt = src.format.removeprefix("@").removeprefix("=")
        if fmt == "l" and src.itemsize == 8:
            fmt = "q"
        if fmt not in _TYPES or src.itemsize != (4 if fmt in ("i", "f") else 8):
            raise TypeError("Expected native int32, int64, float32 or float64")
        dtype = _TYPES.index(fmt)
        n = src.n // src.itemsize
        if n > m.limit:
            raise OverflowError("Reduction count exceeds MPI limit")
        ptr = None
        if everywhere or m.rank == root:
            if output is None:
                raise TypeError("Missing reduction output")
            dst = _Buffer(output, True)
            if (dst.n, dst.format) != (src.n, src.format):
                raise ValueError("Reduction output must match input size and format")
            src.disjoint(dst)
            ptr = dst.ptr
    except Exception:
        _reject(m)
        raise
    kind = _REDUCE + (int(everywhere) * len(_OPS) + operation) * len(_TYPES) + dtype
    m.agree(kind, root, n)
    args = (src.ptr, ptr, n, m.types[dtype], m.ops[operation])
    if everywhere:
        m.allreduce(*args, m.world)
    else:
        m.reduce(*args, root, m.world)


def reduce(
    data: Buffer, output: Buffer | None = None, op: str = "sum", root: int = 0
) -> None:
    """Elementwise sum, min or max on root for native int32/64 or float32/64."""
    _reduce(data, output, op, root, False)


def allreduce(data: Buffer, output: Buffer, op: str = "sum") -> None:
    """Like reduce, with the result written on every rank."""
    _reduce(data, output, op, 0, True)
