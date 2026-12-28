"""Single-threaded MPI 3+ for Python 3.12+ on POSIX.

Launch with the MPI installation matching MPI_LIB (optional library path).
Without MPI_LIB, libraries beside mpiexec, mpirun or mpicc on PATH are tried first.
An uncaught exception aborts the job. As with mpi4py, a failing exit on one
rank can hang it unless the script runs as "python -m xgeo.core.mpi script.py".
Call from the main thread. All ranks must enter wrapper collectives in order.
MPI errors raise Exception, a RuntimeError, as in mpi4py. Collectives first verify that ranks agree on their
arguments. Set MPI_CHECK=0 on all ranks to skip that step. A missing rank or an
unmatched blocking send can still hang the job.

The interface follows mpi4py for the calls defined here, so that
"from xgeo.core import mpi as MPI" replaces "from mpi4py import MPI".

Use disjoint contiguous buffers. Except for reductions, transfers preserve
raw bytes only. Agree on shape, dtype and byte order. Read-only inputs other
than bytes are copied. MPI-4 large counts are used when available, otherwise
counts and vector offsets must fit a C int.
"""

from __future__ import annotations

import atexit
import ctypes
import os
import pickle
import re
import sys
from array import array
from collections.abc import Buffer, Callable, Sequence
from functools import cache, cached_property, lru_cache, reduce
from itertools import accumulate, pairwise
from operator import add, and_, index, mul, or_, xor
from pathlib import Path
from runpy import run_module, run_path
from shutil import which
from threading import get_ident, main_thread
from time import perf_counter
from types import FunctionType
from typing import Any, Final, Literal, cast

# Collective identifiers that ranks compare unless MPI_CHECK=0.
_BARRIER: Final[int] = 0
_BCAST: Final[int] = 1
_GATHER: Final[int] = 2
_SCATTER: Final[int] = 3
_ALLGATHER: Final[int] = 4
_GATHERV: Final[int] = 5
_SCATTERV: Final[int] = 6
_ALLGATHERV: Final[int] = 7
_ALLTOALL: Final[int] = 8
_ALLTOALLV: Final[int] = 9
_REDUCE: Final[int] = 10
_ALLREDUCE: Final[int] = 11
_SCAN: Final[int] = 12
_EXSCAN: Final[int] = 13
_IALLREDUCE: Final[int] = 14
_CHECK: Final[bool] = os.getenv("MPI_CHECK") != "0"
_MAIN: Final[int | None] = main_thread().ident
# Resolved to the library value at call time, which differs between MPI families.
ANY_SOURCE: Final[None] = None
ANY_TAG: Final[None] = None
IN_PLACE: Final[object] = object()
UNDEFINED: Final[int] = -32766
SUCCESS: Final[int] = 0
ERR_BUFFER: Final[int] = 1
ERR_COUNT: Final[int] = 2
ERR_TYPE: Final[int] = 3
ERR_TAG: Final[int] = 4
ERR_COMM: Final[int] = 5
ERR_RANK: Final[int] = 6
# These differ between MPI families and are resolved by __getattr__.
ERR_ROOT: int
ERR_OP: int
ERR_ARG: int
ERR_UNKNOWN: int
ERR_TRUNCATE: int
ERR_OTHER: int
ERR_INTERN: int
_CLASSES: Final[tuple[str, ...]] = (
    "ERR_ROOT",
    "ERR_OP",
    "ERR_ARG",
    "ERR_UNKNOWN",
    "ERR_TRUNCATE",
    "ERR_OTHER",
    "ERR_INTERN",
)
_NULL: Final[int] = -1  # Stands for MPI_COMM_NULL until the library is loaded.
# Status storage for calls whose caller did not ask for one.
_IGNORED: Final[ctypes.Array] = (ctypes.c_int64 * 8)()
# Operation names as in mpi4py, e.g. mpi.SUM.
type Op = Literal[
    "sum",
    "min",
    "max",
    "prod",
    "land",
    "lor",
    "lxor",
    "band",
    "bor",
    "bxor",
    "maxloc",
    "minloc",
]
SUM: Final[Op] = "sum"
MIN: Final[Op] = "min"
MAX: Final[Op] = "max"
PROD: Final[Op] = "prod"
LAND: Final[Op] = "land"
LOR: Final[Op] = "lor"
LXOR: Final[Op] = "lxor"
BAND: Final[Op] = "band"
BOR: Final[Op] = "bor"
BXOR: Final[Op] = "bxor"
MAXLOC: Final[Op] = "maxloc"
MINLOC: Final[Op] = "minloc"
# The order matches the handle tables in _MPI. _agree relies on MAX at index 2.
_OPS: Final[tuple[Op, ...]] = (
    SUM,
    MIN,
    MAX,
    PROD,
    LAND,
    LOR,
    LXOR,
    BAND,
    BOR,
    BXOR,
    MAXLOC,
    MINLOC,
)
# The last two are aligned (value, int32 index) pairs for maxloc and minloc.
_TYPES: Final[tuple[str, ...]] = (
    *("i", "q", "f", "d", "T{fi}", "T{di}"),
    *("b", "B", "h", "H", "I", "Q", "?", "Zf", "Zd"),
)
# Item size in bytes of each entry in _TYPES.
_SIZES: Final[tuple[int, ...]] = (4, 8, 4, 8, 8, 16, 1, 1, 2, 2, 4, 8, 1, 8, 16)
# Formats known to hold no pointers, which skip the slower pattern checks.
_PLAIN: Final[frozenset[str]] = frozenset("bBhHiIlLqQefd?")


def _load_mpi_lib() -> ctypes.CDLL:
    """Try MPI_LIB, then loaded symbols, then libraries on disk."""
    path = os.getenv("MPI_LIB")
    if path:
        return ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
    process = ctypes.CDLL(None)
    if hasattr(process, "MPI_Initialized"):
        return process
    names = (
        "libmpi.so",
        "libmpi.so.40",
        "libmpi.so.12",
        "libmpich.so.12",
        "libmpi.dylib",
        "libmpi_abi.so.1",
    )
    # Follow the loaded MPI module even if it only sets PATH.
    tool = which("mpiexec") or which("mpirun") or which("mpicc")
    dirs = [Path(tool).parents[1] / lib for lib in ("lib", "lib64")] if tool else []
    for name in (*(str(d / n) for d in dirs for n in names), *names):
        try:
            return ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            continue
    raise OSError("Set MPI_LIB to the MPI shared library used by your launcher")


def _flag(function: Callable[..., int]) -> bool:
    """Read a boolean that MPI returns through an int pointer."""
    value = ctypes.c_int()
    function(ctypes.byref(value))
    return bool(value.value)


class Exception(RuntimeError):
    """An MPI error, with the accessors of mpi4py.MPI.Exception."""

    def __init__(self, ierr: int, error_class: int, error_string: str) -> None:
        super().__init__(ierr, error_class, error_string)
        self.error_code, self.error_class = ierr, error_class
        self.error_string = error_string

    def __str__(self) -> str:
        return self.error_string

    def Get_error_code(self) -> int:
        return self.error_code

    def Get_error_class(self) -> int:
        return self.error_class

    def Get_error_string(self) -> str:
        return self.error_string


class _MPI:
    def __init__(self) -> None:
        lib = self.lib = _load_mpi_lib()

        def check(code: int, function: Any, args: tuple[Any, ...]) -> int:
            if code:
                raise self.error(code)
            return code

        def bind(name: str, *types: type) -> Callable[..., int]:
            fn = getattr(lib, "MPI_" + name)
            fn.argtypes = types
            fn.errcheck = check
            return fn

        bind("Initialized", ctypes.POINTER(ctypes.c_int))
        bind("Finalized", ctypes.POINTER(ctypes.c_int))
        bind("Init", ctypes.c_void_p, ctypes.c_void_p)
        bind("Finalize")
        bind("Is_thread_main", ctypes.POINTER(ctypes.c_int))
        if _flag(lib.MPI_Finalized):
            raise RuntimeError("MPI has already been finalized")
        major, minor = ctypes.c_int(), ctypes.c_int()
        if hasattr(lib, "MPI_Abi_get_version"):
            bind(
                "Abi_get_version",
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
            )(ctypes.byref(major), ctypes.byref(minor))

        # Handles in _TYPES and _OPS order, from each implementation's mpi.h.
        # They are pointers or C ints depending on the ABI.
        handle: type[ctypes.c_void_p | ctypes.c_int]
        self.types: tuple[int, ...]
        self.ops: tuple[int, ...]
        if major.value == 1:
            handle = ctypes.c_void_p
            self.world, self.byte, errors = 0x101, 0x247, 0x143
            self.wildcards, self.source = (-1, -2, 1), 0
            self.types = (0x209, 0x20B, 0x210, 0x214, 0x228, 0x229)
            self.ops = (0x21, 0x22, 0x23, 0x24, 0x30, 0x31, 0x32)
            self.ops += (0x28, 0x29, 0x2A, 0x39, 0x38)
            self.types += (0x240, 0x241, 0x248, 0x249, 0x251, 0x259, 0x238)
            self.types += (0x212, 0x216)
            self.null, classes = 0x100, (8, 10, 13, 14, 15, 16, 17)
        elif major.value > 1:
            raise RuntimeError(f"Unsupported MPI ABI version {major.value}")
        elif hasattr(lib, "ompi_mpi_comm_world"):

            def symbol(name: str) -> int:
                return ctypes.addressof(ctypes.c_char.in_dll(lib, "ompi_mpi_" + name))

            handle = ctypes.c_void_p
            self.world, self.byte = symbol("comm_world"), symbol("byte")
            errors = symbol("errors_return")
            self.wildcards, self.source = (-1, -1, 1), 0
            names: tuple[str, ...] = ("int", "long_long_int", "float", "double")
            names += ("float_int",)
            names += ("double_int", "int8_t", "uint8_t", "int16_t", "uint16_t")
            names += ("uint32_t", "uint64_t", "c_bool", "c_float_complex")
            self.types = tuple(map(symbol, (*names, "c_double_complex")))
            self.null, classes = symbol("comm_null"), (8, 10, 13, 14, 15, 16, 17)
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
            self.world, self.byte, errors = 0x44000000, 0x4C00010D, 0x54000001
            self.wildcards, self.source = (-2, -1, -1), 2
            self.types = (0x4C000405, 0x4C000809, 0x4C00040A, 0x4C00080B)
            self.types += (0x8C000000, 0x8C000001, 0x4C000137, 0x4C00013B)
            self.types += (0x4C000238, 0x4C00023C, 0x4C00043D, 0x4C00083E)
            self.types += (0x4C00013F, 0x4C000840, 0x4C001041)
            self.null, classes = 0x04000000, (7, 9, 12, 13, 14, 15, 16)
            codes = (3, 2, 1, 4, 5, 7, 9, 6, 8, 10, 12, 11)
            self.ops = tuple(0x58000000 + code for code in codes)

        self.handle = handle
        self.classes = dict(zip(_CLASSES, classes, strict=True))
        integers = ctypes.POINTER(ctypes.c_int)
        request = ctypes.POINTER(handle)
        bind("Comm_rank", handle, integers)
        bind("Comm_size", handle, integers)
        bind("Abort", handle, ctypes.c_int)
        self.barrier = bind("Barrier", handle)
        self.split = bind("Comm_split", handle, ctypes.c_int, ctypes.c_int, request)
        self.free = bind("Comm_free", request)
        self.wait = bind("Wait", request, ctypes.c_void_p)
        self.test = bind("Test", request, integers, ctypes.c_void_p)
        self.probe = bind("Probe", ctypes.c_int, ctypes.c_int, handle, ctypes.c_void_p)
        self.iprobe = bind(
            "Iprobe", ctypes.c_int, ctypes.c_int, handle, integers, ctypes.c_void_p
        )
        self.dup = bind("Comm_dup", handle, request)
        # MPI-4 "_c" functions take 64-bit counts and MPI_Aint displacements.
        suffix = "_c" if hasattr(lib, "MPI_Send_c") else ""
        count = self.count = ctypes.c_int64 if suffix else ctypes.c_int
        self.offset = ctypes.c_ssize_t if suffix else ctypes.c_int
        self.limit = (1 << (8 * ctypes.sizeof(count) - 1)) - 1
        # Argument types of (buffer, count, datatype) and of its vector form.
        buf = (ctypes.c_void_p, count, handle)
        vector = (
            ctypes.c_void_p,
            ctypes.POINTER(count),
            ctypes.POINTER(self.offset),
            handle,
        )
        peer = (ctypes.c_int, ctypes.c_int, handle)
        status = ctypes.c_void_p
        reduction = (ctypes.c_void_p, *buf, handle)

        def large(name: str, *types: type) -> Callable[..., int]:
            return bind(name + suffix, *types)

        self.send = large("Send", *buf, *peer)
        self.recv = large("Recv", *buf, *peer, status)
        self.isend = large("Isend", *buf, *peer, request)
        self.irecv = large("Irecv", *buf, *peer, request)
        self.sendrecv = large(
            "Sendrecv", *buf, ctypes.c_int, ctypes.c_int, *buf, *peer, status
        )
        self.get_count = large("Get_count", status, handle, ctypes.POINTER(count))
        self.bcast = large("Bcast", *buf, ctypes.c_int, handle)
        self.gather = large("Gather", *buf, *buf, ctypes.c_int, handle)
        self.scatter = large("Scatter", *buf, *buf, ctypes.c_int, handle)
        self.allgather = large("Allgather", *buf, *buf, handle)
        self.alltoall = large("Alltoall", *buf, *buf, handle)
        self.gatherv = large("Gatherv", *buf, *vector, ctypes.c_int, handle)
        self.scatterv = large("Scatterv", *vector, *buf, ctypes.c_int, handle)
        self.allgatherv = large("Allgatherv", *buf, *vector, handle)
        self.alltoallv = large("Alltoallv", *vector, *vector, handle)
        self.reduce = large("Reduce", *reduction, ctypes.c_int, handle)
        self.allreduce = large("Allreduce", *reduction, handle)
        self.iallreduce = large("Iallreduce", *reduction, handle, request)
        self.scan = large("Scan", *reduction, handle)
        self.exscan = large("Exscan", *reduction, handle)

        if not _flag(lib.MPI_Initialized):
            # MPICH's shared-memory collectives spin when ranks outnumber cores.
            if int(os.getenv("MPI_LOCALNRANKS", "1")) > (os.cpu_count() or 1):
                os.environ.setdefault(
                    "MPIR_CVAR_POSIX_NUM_COLLS_THRESHOLD", "1000000000"
                )
            lib.MPI_Init(None, None)
            atexit.register(self.finalize)
        elif not _flag(lib.MPI_Is_thread_main):
            raise RuntimeError("MPI was initialized on another thread")
        # Return error codes, which "check" raises, instead of aborting inside MPI.
        bind("Comm_set_errhandler", handle, handle)(self.world, errors)
        # Holds requests, and so their buffers, until they complete.
        self.pending: set[Request] = set()
        self.status: str | int | None = None  # Exit status of a script run by main.
        size = ctypes.c_int()
        lib.MPI_Comm_size(self.world, ctypes.byref(size))
        # A library that does not match the launcher starts every process alone.
        launched = (
            os.getenv("OMPI_COMM_WORLD_SIZE")
            or os.getenv("PMI_SIZE")
            or os.getenv("SLURM_STEP_NUM_TASKS")
        )
        if launched and int(launched) != size.value:
            raise RuntimeError(
                f"MPI sees {size.value} ranks, launcher {launched} (loaded {lib._name})"
            )
        if size.value > 1:
            self.abort_on_error()

    def error(self, code: int) -> Exception:
        kind, length = ctypes.c_int(), ctypes.c_int()
        text = ctypes.create_string_buffer(8192)
        self.lib.MPI_Error_class(code, ctypes.byref(kind))
        self.lib.MPI_Error_string(code, text, ctypes.byref(length))
        return Exception(code, kind.value, text.value.decode())

    def abort_on_error(self) -> None:
        """Abort all ranks on an uncaught exception instead of hanging."""
        hook = sys.excepthook

        def excepthook(*exc: Any) -> None:
            hook(*exc)
            self.stop(130 if issubclass(exc[0], KeyboardInterrupt) else 1)

        sys.excepthook = excepthook

    def stop(self, code: int) -> None:
        sys.stdout.flush()
        sys.stderr.flush()
        if not _flag(self.lib.MPI_Finalized):
            self.lib.MPI_Abort(self.world, code)

    def finalize(self) -> None:
        # Finalize is collective, so a failing rank must abort instead.
        if self.status not in (None, 0):
            self.stop(self.status if isinstance(self.status, int) else 1)
        if not _flag(self.lib.MPI_Finalized):
            self.lib.MPI_Finalize()


_runtime = cache(_MPI)


def _mpi() -> _MPI:
    if get_ident() != _MAIN:
        raise RuntimeError("Call MPI from the main thread")
    return _runtime()


@lru_cache
def _record(values: tuple[int, ...]) -> ctypes.Array:
    """Hash of the arguments and its negative, which is equal on every rank."""
    key = hash(values) >> 1
    return (ctypes.c_int64 * 2)(key, -key)


def _agree(m: _MPI, comm: int, *values: int) -> None:
    """The maxima of x and -x equal the local pair only if all ranks passed x."""
    local = _record(values)
    result = type(local)()
    m.allreduce(local, result, 2, m.types[1], m.ops[2], comm)
    if result[:] != local[:]:
        raise ValueError("Ranks disagree on the collective or its arguments")


def _buffer(data: Any, writable: bool = False) -> tuple[Any, memoryview, int]:
    """Return the MPI argument, memoryview and start address of a buffer."""
    if data is None:
        raise TypeError("message: expecting buffer or list/tuple")
    try:
        view = memoryview(data)
    except ValueError:  # NumPy datetime64 and timedelta64, sent as int64.
        data = data.view("i8")
        view = memoryview(data)
    # Object and pointer items would send addresses, so reject them.
    if view.format not in _PLAIN and re.search(
        r"[OP&z]|Z(?![fdg])", re.sub(r":[^:]*:", "", view.format)
    ):
        raise KeyError(f"cannot map {view.format!r} to MPI datatype")
    if not view.c_contiguous:
        if not view.contiguous:
            raise BufferError("dlpack: buffer is not contiguous")
        view = memoryview(data.T)  # The same Fortran-ordered memory, in C order.
    # ctypes would silently truncate a count beyond the C type.
    if view.nbytes > _runtime().limit:
        raise OverflowError("MPI count out of range")
    if view.readonly and writable:
        raise BufferError("Object is not writable.")
    if view.readonly:
        if type(data) is bytes:
            return data, view, 0
        copy = (ctypes.c_char * view.nbytes).from_buffer_copy(view.tobytes())
        return copy, view, 0
    if not view.nbytes:
        return None, view, 0
    first = ctypes.c_char.from_buffer(view)
    return ctypes.byref(first), view, ctypes.addressof(first)


def _fits_int(*values: int) -> None:
    """ctypes silently truncates ranks and tags beyond a C int."""
    for value in values:
        if value >> 31 not in (0, -1):
            raise OverflowError("value too large to convert to int")


def _apart(part: tuple, full: tuple) -> None:
    (_, view, start), (_, other, begin) = part, full
    if start and begin and start < begin + other.nbytes and begin < start + view.nbytes:
        m = _mpi()
        raise m.error(ERR_BUFFER)


def _block(full: tuple, size: int) -> int:
    """Bytes per rank of a buffer with one block per rank, inferred as in mpi4py."""
    view = full[1]
    entries = view.nbytes // view.itemsize
    if entries % size:
        raise ValueError(
            f"message: cannot infer count, number of entries {entries} is not a multiple of required number of blocks {size}"
        )
    return view.nbytes // size


def _fits(sent: int, room: int) -> None:
    """MPI may not detect a short output in a collective, so check it here."""
    if sent > room:
        m = _mpi()
        raise m.error(m.classes["ERR_TRUNCATE"])


def _vector(
    m: _MPI, spec: Any, size: int, writable: bool = False
) -> tuple[tuple[Any, ...], tuple]:
    """C arguments of [buffer, counts] or [buffer, (counts, displs)], as in mpi4py."""
    data, counts = spec
    counts, displs = counts if isinstance(counts, tuple) else (counts, None)
    part = _buffer(data, writable)
    itemsize = part[1].itemsize
    counts = [index(c) * itemsize for c in counts]
    if displs is not None:
        displs = [index(d) * itemsize for d in displs]
    else:
        displs = list(accumulate(counts[:-1], initial=0))
    for items in (counts, displs):
        if len(items) != size:
            raise ValueError(f"expecting {size} items, got {len(items)}")
    if min(counts) < 0:
        raise m.error(ERR_COUNT)
    if min(displs) < 0:
        raise ValueError("Displacements must not be negative")
    if max(map(add, displs, counts)) > part[1].nbytes:
        raise ValueError("Counts exceed the buffer")
    args = (part[0], (m.count * size)(*counts), (m.offset * size)(*displs), m.byte)
    return args, part


@cache
def _dtype(fmt: str, itemsize: int) -> int:
    """Index into _TYPES of a native buffer format."""
    order = "<" if sys.byteorder == "little" else ">"
    code = re.sub(r":[^:]*:|[x@=]", "", fmt).replace(order, "")
    if code in ("l", "L"):
        code = (
            ("q" if itemsize == 8 else "i")
            if code == "l"
            else ("Q" if itemsize == 8 else "I")
        )
    if code not in _TYPES or itemsize != _SIZES[_TYPES.index(code)]:
        raise KeyError(f"cannot map {fmt!r} to MPI datatype")
    return _TYPES.index(code)


def _dumps(obj: object) -> bytes:
    return pickle.dumps(obj, pickle.HIGHEST_PROTOCOL)


def _split(data: Buffer, sizes: Sequence[int]) -> list[Any]:
    """Unpickle consecutive objects of the given byte sizes."""
    ends = pairwise(accumulate(sizes, initial=0))
    return [pickle.loads(memoryview(data)[a:b]) for a, b in ends]


class Status:
    """Source, tag and byte count of a received message."""

    def __init__(self) -> None:
        self.raw = (ctypes.c_int64 * 8)()

    def _field(self, i: int) -> int:
        return ctypes.c_int.from_buffer(self.raw, 4 * (_mpi().source + i)).value

    def Get_source(self) -> int:
        return self._field(0)

    def Get_tag(self) -> int:
        return self._field(1)

    source = property(Get_source)
    tag = property(Get_tag)

    def Get_count(self) -> int:
        """Received size in bytes."""
        m = _mpi()
        count = m.count()
        m.get_count(self.raw, m.byte, ctypes.byref(count))
        return count.value


class Request:
    """A pending transfer, which keeps its buffers alive until it completes."""

    def __init__(self, m: _MPI, *buffers: Any) -> None:
        self.m, self.buffers, self.handle = m, buffers, m.handle()
        self.ref = ctypes.byref(self.handle)
        m.pending.add(self)
        self.data: Any = None  # Buffer of a pickled object being received.

    def Wait(self, status: Status | None = None) -> Literal[True]:
        try:
            self.m.wait(self.ref, status.raw if status else _IGNORED)
        finally:
            self.m.pending.discard(self)
        return True

    def Test(self, status: Status | None = None) -> bool:
        done = ctypes.c_int()
        raw = status.raw if status else _IGNORED
        self.m.test(self.ref, ctypes.byref(done), raw)
        if done.value:
            self.m.pending.discard(self)
        return bool(done.value)

    def wait(self, status: Status | None = None) -> Any:
        """Like Wait, returning the object received by irecv."""
        self.Wait(status)
        data, self.data = self.data, None
        return None if data is None else pickle.loads(data)

    def test(self, status: Status | None = None) -> tuple[bool, Any]:
        done = self.Test(status)
        return done, self.wait() if done else None

    @staticmethod
    def Waitall(requests: Sequence[Request]) -> Literal[True]:
        for request in requests:
            request.Wait()
        return True

    @staticmethod
    def waitall(requests: Sequence[Request]) -> list[Any]:
        return [request.wait() for request in requests]


class Comm:
    """An MPI communicator. Without a handle it is MPI_COMM_WORLD."""

    def __init__(self, handle: int | None = None) -> None:
        self._given = handle

    @cached_property
    def handle(self) -> int:
        # Looked up on first use, so that importing does not initialize MPI.
        m = _mpi()
        if self._given is None:
            return m.world
        return m.null if self._given == _NULL else self._given

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Comm) and self.handle == other.handle

    def _query(self, name: str) -> int:
        m, value = _mpi(), ctypes.c_int()
        getattr(m.lib, name)(self.handle, ctypes.byref(value))
        return value.value

    @cached_property
    def rank(self) -> int:
        return self._query("MPI_Comm_rank")

    @cached_property
    def size(self) -> int:
        return self._query("MPI_Comm_size")

    def Get_rank(self) -> int:
        return self.rank

    def Get_size(self) -> int:
        return self.size

    def Split(self, color: int = 0, key: int = 0) -> Comm:
        m = _mpi()
        group = m.handle()
        m.split(self.handle, color, key, ctypes.byref(group))
        return Comm(group.value)

    def Dup(self) -> Comm:
        m = _mpi()
        copy = m.handle()
        m.dup(self.handle, ctypes.byref(copy))
        return Comm(copy.value)

    def Free(self) -> None:
        m = _mpi()
        handle = m.handle(self.handle)
        m.free(ctypes.byref(handle))
        self.handle = cast("int", handle.value)  # MPI_COMM_NULL

    def Barrier(self) -> None:
        m = _mpi()
        if _CHECK:
            _agree(m, self.handle, _BARRIER)
        m.barrier(self.handle)

    barrier = Barrier

    def Abort(self, errorcode: int = 0) -> None:
        m = _mpi()
        m.lib.MPI_Abort(self.handle, errorcode)

    def Send(self, buf: Buffer, dest: int, tag: int = 0) -> None:
        m = _mpi()
        ptr, view, _ = _buffer(buf)
        _fits_int(dest, tag)
        m.send(ptr, view.nbytes, m.byte, dest, tag, self.handle)

    def Recv(
        self,
        buf: Buffer,
        source: int | None = ANY_SOURCE,
        tag: int | None = ANY_TAG,
        status: Status | None = None,
    ) -> None:
        m = _mpi()
        ptr, view, _ = _buffer(buf, True)
        source = m.wildcards[0] if source is None else source
        tag = m.wildcards[1] if tag is None else tag
        raw = status.raw if status else _IGNORED
        _fits_int(source, tag)
        m.recv(ptr, view.nbytes, m.byte, source, tag, self.handle, raw)

    def Probe(
        self,
        source: int | None = ANY_SOURCE,
        tag: int | None = ANY_TAG,
        status: Status | None = None,
    ) -> Literal[True]:
        m = _mpi()
        source = m.wildcards[0] if source is None else source
        tag = m.wildcards[1] if tag is None else tag
        _fits_int(source, tag)
        m.probe(source, tag, self.handle, status.raw if status else _IGNORED)
        return True

    def Iprobe(
        self,
        source: int | None = ANY_SOURCE,
        tag: int | None = ANY_TAG,
        status: Status | None = None,
    ) -> bool:
        m, found = _mpi(), ctypes.c_int()
        source = m.wildcards[0] if source is None else source
        tag = m.wildcards[1] if tag is None else tag
        _fits_int(source, tag)
        raw = status.raw if status else _IGNORED
        m.iprobe(source, tag, self.handle, ctypes.byref(found), raw)
        return bool(found.value)

    probe = Probe
    iprobe = Iprobe

    def Isend(self, buf: Buffer, dest: int, tag: int = 0) -> Request:
        m = _mpi()
        ptr, view, _ = _buffer(buf)
        _fits_int(dest, tag)
        request = Request(m, ptr, view)
        m.isend(ptr, view.nbytes, m.byte, dest, tag, self.handle, request.ref)
        return request

    def Irecv(
        self, buf: Buffer, source: int | None = ANY_SOURCE, tag: int | None = ANY_TAG
    ) -> Request:
        m = _mpi()
        ptr, view, _ = _buffer(buf, True)
        source = m.wildcards[0] if source is None else source
        tag = m.wildcards[1] if tag is None else tag
        _fits_int(source, tag)
        request = Request(m, ptr, view)
        m.irecv(ptr, view.nbytes, m.byte, source, tag, self.handle, request.ref)
        return request

    def Sendrecv(
        self,
        sendbuf: Buffer,
        dest: int,
        sendtag: int = 0,
        recvbuf: Buffer | None = None,
        source: int | None = ANY_SOURCE,
        recvtag: int | None = ANY_TAG,
        status: Status | None = None,
    ) -> None:
        m = _mpi()
        src, dst = _buffer(sendbuf), _buffer(recvbuf, True)
        _apart(src, dst)
        source = m.wildcards[0] if source is None else source
        recvtag = m.wildcards[1] if recvtag is None else recvtag
        _fits_int(dest, sendtag, source, recvtag)
        m.sendrecv(
            *(src[0], src[1].nbytes, m.byte, dest, sendtag),
            *(dst[0], dst[1].nbytes, m.byte, source, recvtag),
            self.handle,
            status.raw if status else _IGNORED,
        )

    def Bcast(self, buf: Buffer, root: int = 0) -> None:
        m = _mpi()
        ptr, view, _ = _buffer(buf, self.rank != root)
        if _CHECK:
            _agree(m, self.handle, _BCAST, root, view.nbytes)
        m.bcast(ptr, view.nbytes, m.byte, root, self.handle)

    def Gather(
        self, sendbuf: Buffer, recvbuf: Buffer | None = None, root: int = 0
    ) -> None:
        m = _mpi()
        src, out = _buffer(sendbuf), None
        n = block = src[1].nbytes
        if self.rank == root:
            dst = _buffer(recvbuf, True)
            block = _block(dst, self.size)
            _fits(n, block)
            _apart(src, dst)
            out = dst[0]
        if _CHECK:
            _agree(m, self.handle, _GATHER, root, n)
        m.gather(src[0], n, m.byte, out, block, m.byte, root, self.handle)

    def Scatter(self, sendbuf: Buffer | None, recvbuf: Buffer, root: int = 0) -> None:
        m = _mpi()
        dst, ptr = _buffer(recvbuf, True), None
        n = block = dst[1].nbytes
        if self.rank == root:
            src = _buffer(sendbuf)
            block = _block(src, self.size)
            _fits(block, n)
            _apart(dst, src)
            ptr = src[0]
        if _CHECK:
            _agree(m, self.handle, _SCATTER, root, n)
        m.scatter(ptr, block, m.byte, dst[0], n, m.byte, root, self.handle)

    def Allgather(self, sendbuf: Buffer, recvbuf: Buffer) -> None:
        m = _mpi()
        src, dst = _buffer(sendbuf), _buffer(recvbuf, True)
        n, block = src[1].nbytes, _block(dst, self.size)
        _fits(n, block)
        _apart(src, dst)
        if _CHECK:
            _agree(m, self.handle, _ALLGATHER, n)
        m.allgather(src[0], n, m.byte, dst[0], block, m.byte, self.handle)

    def Alltoall(self, sendbuf: Buffer, recvbuf: Buffer) -> None:
        m = _mpi()
        src, dst = _buffer(sendbuf), _buffer(recvbuf, True)
        n, block = _block(src, self.size), _block(dst, self.size)
        _fits(n, block)
        _apart(src, dst)
        if _CHECK:
            _agree(m, self.handle, _ALLTOALL, n)
        m.alltoall(src[0], n, m.byte, dst[0], block, m.byte, self.handle)

    def Gatherv(
        self, sendbuf: Buffer, recvbuf: Sequence[Any] | None = None, root: int = 0
    ) -> None:
        m = _mpi()
        src, whole = _buffer(sendbuf), (None, None, None, m.byte)
        if self.rank == root:
            whole, dst = _vector(m, recvbuf, self.size, True)
            _apart(src, dst)
        if _CHECK:
            _agree(m, self.handle, _GATHERV, root)
        m.gatherv(src[0], src[1].nbytes, m.byte, *whole, root, self.handle)

    def Scatterv(
        self, sendbuf: Sequence[Any] | None, recvbuf: Buffer, root: int = 0
    ) -> None:
        m = _mpi()
        dst, whole = _buffer(recvbuf, True), (None, None, None, m.byte)
        if self.rank == root:
            whole, src = _vector(m, sendbuf, self.size)
            _apart(dst, src)
        if _CHECK:
            _agree(m, self.handle, _SCATTERV, root)
        m.scatterv(*whole, dst[0], dst[1].nbytes, m.byte, root, self.handle)

    def Allgatherv(self, sendbuf: Buffer, recvbuf: Sequence[Any]) -> None:
        m = _mpi()
        src = _buffer(sendbuf)
        whole, dst = _vector(m, recvbuf, self.size, True)
        _apart(src, dst)
        if _CHECK:
            _agree(m, self.handle, _ALLGATHERV)
        m.allgatherv(src[0], src[1].nbytes, m.byte, *whole, self.handle)

    def Alltoallv(self, sendbuf: Sequence[Any], recvbuf: Sequence[Any]) -> None:
        m = _mpi()
        sent, src = _vector(m, sendbuf, self.size)
        received, dst = _vector(m, recvbuf, self.size, True)
        _apart(src, dst)
        if _CHECK:
            _agree(m, self.handle, _ALLTOALLV)
        m.alltoallv(*sent, *received, self.handle)

    def _reduction(
        self, sendbuf: Any, recvbuf: Buffer | None, op: Op, kind: int, root: int = 0
    ) -> tuple[_MPI, tuple[Any, ...], tuple[Any, ...]]:
        """Runtime, C arguments and buffers to keep alive for a reduction."""
        m = _mpi()
        dst: Any = None
        if kind != _REDUCE or self.rank == root:
            dst = _buffer(recvbuf, True)
        if sendbuf is IN_PLACE:
            ptr, view, src = m.wildcards[2], dst[1], None
        else:
            src = _buffer(sendbuf)
            ptr, view = src[0], src[1]
        dtype, n = _dtype(view.format, view.itemsize), view.nbytes // view.itemsize
        if dst and src:
            out_view = dst[1]
            if (count := out_view.nbytes // out_view.itemsize) != n:
                raise ValueError(
                    f"mismatch in send count {n} and receive count {count}"
                )
            if _dtype(out_view.format, out_view.itemsize) != dtype:
                raise ValueError("mismatch in send and receive MPI datatypes")
            _apart(src, dst)
        if op not in _OPS:
            raise TypeError(f"Argument 'op' has incorrect value {op!r}")
        operation = _OPS.index(op)
        if _CHECK:
            _agree(m, self.handle, kind, root, n, dtype, operation)
        out = dst[0] if dst else None
        args = (ptr, out, n, m.types[dtype], m.ops[operation])
        return m, args, (src, dst)

    def Reduce(
        self,
        sendbuf: Any,
        recvbuf: Buffer | None = None,
        op: Op = SUM,
        root: int = 0,
    ) -> None:
        m, args, _ = self._reduction(sendbuf, recvbuf, op, _REDUCE, root)
        m.reduce(*args, root, self.handle)

    def Allreduce(self, sendbuf: Any, recvbuf: Buffer, op: Op = SUM) -> None:
        m, args, _ = self._reduction(sendbuf, recvbuf, op, _ALLREDUCE)
        m.allreduce(*args, self.handle)

    def Iallreduce(self, sendbuf: Any, recvbuf: Buffer, op: Op = SUM) -> Request:
        m, args, buffers = self._reduction(sendbuf, recvbuf, op, _IALLREDUCE)
        request = Request(m, *buffers)
        m.iallreduce(*args, self.handle, request.ref)
        return request

    def Scan(self, sendbuf: Any, recvbuf: Buffer, op: Op = SUM) -> None:
        m, args, _ = self._reduction(sendbuf, recvbuf, op, _SCAN)
        m.scan(*args, self.handle)

    def Exscan(self, sendbuf: Any, recvbuf: Buffer, op: Op = SUM) -> None:
        m, args, _ = self._reduction(sendbuf, recvbuf, op, _EXSCAN)
        m.exscan(*args, self.handle)

    # Lowercase methods transfer picklable objects. Only use with trusted ranks.

    def send(self, obj: object, dest: int, tag: int = 0) -> None:
        self.Send(_dumps(obj), dest, tag)

    def isend(self, obj: object, dest: int, tag: int = 0) -> Request:
        return self.Isend(_dumps(obj), dest, tag)

    def recv(
        self,
        buf: Buffer | None = None,
        source: int | None = ANY_SOURCE,
        tag: int | None = ANY_TAG,
        status: Status | None = None,
    ) -> Any:
        """Receive one object. The buffer argument of mpi4py is not needed."""
        status = status or Status()
        self.Probe(source, tag, status)
        data = bytearray(status.Get_count())
        self.Recv(data, status.Get_source(), status.Get_tag(), status)
        return pickle.loads(data)

    def irecv(
        self,
        buf: Buffer | None = None,
        source: int | None = ANY_SOURCE,
        tag: int | None = ANY_TAG,
    ) -> Request:
        """As in mpi4py, a message beyond 32 KiB needs a larger "buf"."""
        data = bytearray(32768) if buf is None else buf
        request = self.Irecv(data, source, tag)
        request.data = data
        return request

    def sendrecv(
        self,
        sendobj: object,
        dest: int,
        sendtag: int = 0,
        recvbuf: Buffer | None = None,
        source: int | None = ANY_SOURCE,
        recvtag: int | None = ANY_TAG,
        status: Status | None = None,
    ) -> Any:
        request = self.isend(sendobj, dest, sendtag)
        obj = self.recv(recvbuf, source, recvtag, status)
        request.Wait()
        return obj

    def bcast(self, obj: object, root: int = 0) -> Any:
        data: bytes | bytearray = _dumps(obj) if self.rank == root else b""
        n = array("q", [len(data)])
        self.Bcast(n, root)
        if self.rank != root:
            data = bytearray(n[0])
        self.Bcast(data, root)
        return pickle.loads(data)

    def gather(self, sendobj: object, root: int = 0) -> list[Any] | None:
        data = _dumps(sendobj)
        sizes = array("q", bytes(8 * self.size))
        self.Allgather(array("q", [len(data)]), sizes)
        if self.rank != root:
            self.Gatherv(data, None, root)
            return None
        out = bytearray(sum(sizes))
        self.Gatherv(data, [out, sizes], root)
        return _split(out, sizes)

    def allgather(self, sendobj: object) -> list[Any]:
        data = _dumps(sendobj)
        sizes = array("q", bytes(8 * self.size))
        self.Allgather(array("q", [len(data)]), sizes)
        out = bytearray(sum(sizes))
        self.Allgatherv(data, [out, sizes])
        return _split(out, sizes)

    def scatter(self, sendobj: Sequence[Any] | None, root: int = 0) -> Any:
        parts = (
            [_dumps(o) for o in cast("Sequence[Any]", sendobj)]
            if self.rank == root
            else []
        )
        sizes, n = array("q", map(len, parts)), array("q", [0])
        self.Scatter(sizes, n, root)
        data = bytearray(n[0])
        self.Scatterv([b"".join(parts), sizes] if parts else None, data, root)
        return pickle.loads(data)

    def alltoall(self, sendobj: Sequence[Any]) -> list[Any]:
        parts = [_dumps(o) for o in sendobj]
        sizes = array("q", map(len, parts))
        received = array("q", bytes(8 * self.size))
        self.Alltoall(sizes, received)
        out = bytearray(sum(received))
        self.Alltoallv([b"".join(parts), sizes], [out, received])
        return _split(out, received)

    def reduce(self, sendobj: object, op: Op = SUM, root: int = 0) -> Any:
        """Combine objects on root with sum, min, max or prod."""
        objects = self.gather(sendobj, root)
        return None if objects is None else reduce(_OBJECT_OPS[op], objects)

    def allreduce(self, sendobj: object, op: Op = SUM) -> Any:
        """Like reduce, with the result returned on every rank."""
        return reduce(_OBJECT_OPS[op], self.allgather(sendobj))


_OBJECT_OPS: Final[dict[Op, Callable[[Any, Any], Any]]] = {
    SUM: add,
    MIN: min,
    MAX: max,
    PROD: mul,
    LAND: lambda a, b: bool(a) and bool(b),
    LOR: lambda a, b: bool(a) or bool(b),
    LXOR: lambda a, b: bool(a) != bool(b),
    BAND: and_,
    BOR: or_,
    BXOR: xor,
    MAXLOC: lambda a, b: max(a, b, key=lambda x: (x[0], -x[1])),
    MINLOC: lambda a, b: min(a, b),
}
COMM_WORLD: Final[Comm] = Comm()
COMM_NULL: Final[Comm] = Comm(_NULL)
Wtime: Final[Callable[[], float]] = perf_counter


def partition(n: int, *, contiguous: bool = False, comm: Comm = COMM_WORLD) -> range:
    """Distribute indices cyclically or in balanced, contiguous rank order."""
    if not contiguous:
        return range(comm.rank, n, comm.size)
    width, extra = divmod(max(n, 0), comm.size)
    start = comm.rank * width + min(comm.rank, extra)
    return range(start, start + width + (comm.rank < extra))


def __getattr__(name: str) -> int:
    if name in _CLASSES:
        return _mpi().classes[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main() -> None:
    """Run "script.py", "-m module", "-c code" or "-" and abort all ranks on failure."""
    del sys.argv[0]
    if not sys.argv or (sys.argv[0] in ("-m", "-c") and len(sys.argv) < 2):
        sys.exit(
            "usage: python -m xgeo.core.mpi (script.py | -m module | -c code | -) [arg ...]"
        )
    try:
        if sys.argv[0] == "-m":
            del sys.argv[0]
            run_module(sys.argv[0], run_name="__main__", alter_sys=True)
        elif sys.argv[0] in ("-c", "-"):
            source = sys.argv.pop(1) if sys.argv[0] == "-c" else sys.stdin.read()
            # Calling the code object runs it as a module body.
            FunctionType(
                compile(source, "<string>", "exec"), {"__name__": "__main__"}
            )()
        else:
            sys.path[0] = str(Path(sys.argv[0]).resolve().parent)
            run_path(sys.argv[0], run_name="__main__")
    except SystemExit as exc:
        if _runtime.cache_info().currsize:
            _runtime().status = exc.code
        raise


if __name__ == "__main__":
    # The script imports xgeo.core.mpi, not this __main__ copy.
    from xgeo.core import mpi

    mpi.main()
