"""Run with mpiexec -n 4 python tests/test_mpi.py. Also supports one rank."""

import ctypes
import gc
import threading
from unittest import TestCase

import numpy as np
import xgeo


def test_mpi() -> None:
    case = TestCase()
    comm = xgeo.mpi.COMM_WORLD
    r, p = comm.Get_rank(), comm.Get_size()
    left, right = (r - 1) % p, (r + 1) % p

    def check(name: str, ok: bool) -> None:
        case.assertTrue(ok, f"rank {r}: {name}")

    def with_raises(error: type[Exception], fn: object) -> None:
        with case.assertRaises(error):
            fn()

    check("partition", xgeo.mpi.partition(11) == range(r, 11, p))
    blocks = comm.allgather(list(xgeo.mpi.partition(2 * p + 1, contiguous=True)))
    check(
        "contiguous partition", [i for b in blocks for i in b] == list(range(2 * p + 1))
    )
    comm.Barrier()
    for root in range(p):
        a = np.arange(5.0) if r == root else np.empty(5)
        comm.Bcast(a, root=root)
        check("Bcast", np.array_equal(a, np.arange(5.0)))
        part, out = np.empty(3, int), np.empty(3 * p, int)
        comm.Scatter(np.arange(3 * p) if r == root else None, part, root=root)
        check("Scatter", np.array_equal(part, np.arange(3 * r, 3 * r + 3)))
        comm.Gather(part, out if r == root else None, root=root)
        check("Gather", r != root or np.array_equal(out, np.arange(3 * p)))
        counts = list(range(1, p + 1))
        n = sum(counts)
        part, out = np.empty(r + 1), np.empty(n)
        comm.Scatterv([np.arange(float(n)), counts] if r == root else None, part, root)
        check("Scatterv", part[0] == r * (r + 1) // 2)
        comm.Gatherv(part, [out, counts] if r == root else None, root)
        check("Gatherv", r != root or np.array_equal(out, np.arange(n)))

    out = np.empty(2 * p, np.int32)
    comm.Allgather(np.full(2, r, np.int32), out)
    check("Allgather", np.array_equal(out, np.repeat(np.arange(p), 2)))
    out = np.empty(n)
    comm.Allgatherv(np.full(r + 1, float(r)), [out, counts])
    check("Allgatherv", np.array_equal(out, np.repeat(np.arange(p), counts)))
    out = np.empty(p, int)
    comm.Alltoall(np.arange(p) + 10 * r, out)
    check("Alltoall", np.array_equal(out, 10 * np.arange(p) + r))
    send = list(range(p))
    out = np.empty(r * p)
    comm.Alltoallv([np.full(sum(send), float(r)), send], [out, [r] * p])
    check("Alltoallv", np.array_equal(out, np.repeat(np.arange(p), r)))

    for dtype in (np.int32, np.int64, np.float32, np.float64):
        for op, fn in (
            (xgeo.mpi.SUM, np.sum),
            (xgeo.mpi.MIN, np.min),
            (xgeo.mpi.MAX, np.max),
        ):
            data = np.array([r, -r, 7], dtype)
            expected = fn([[k, -k, 7] for k in range(p)], axis=0)
            out = np.empty(3, dtype)
            comm.Allreduce(data, out, op=op)
            check("Allreduce", np.array_equal(out, expected))
            comm.Reduce(data, out if r == 0 else None, op=op, root=0)
            check("Reduce", r != 0 or np.array_equal(out, expected))
    x = np.array([r + 1.0])
    comm.Allreduce(xgeo.mpi.IN_PLACE, x)
    check("IN_PLACE", x[0] == p * (p + 1) / 2)
    out = np.empty(1)
    comm.Scan(np.array([r + 1.0]), out)
    check("Scan", out[0] == (r + 1) * (r + 2) / 2)
    out = np.zeros(1)
    comm.Exscan(np.array([r + 1.0]), out)
    check("Exscan", r == 0 or out[0] == r * (r + 1) / 2)
    out = np.empty(200_000)
    comm.Iallreduce(np.ones(200_000), out).Wait()
    check("Iallreduce", np.all(out == p))

    got = np.empty(200_000)
    requests = [comm.Irecv(got, source=left, tag=5)]
    requests.append(comm.Isend(np.full(200_000, float(r)), dest=right, tag=5))
    xgeo.mpi.Request.Waitall(requests)
    check("Isend/Irecv", got[-1] == left)
    status = xgeo.mpi.Status()
    got = np.empty(2)
    comm.Sendrecv(
        np.full(2, float(r)),
        right,
        3,
        got,
        xgeo.mpi.ANY_SOURCE,
        xgeo.mpi.ANY_TAG,
        status,
    )
    check("Sendrecv", got[0] == left)
    check(
        "Status",
        (status.Get_source(), status.Get_tag(), status.Get_count()) == (left, 3, 16),
    )
    if p > 1 and r == 0:
        comm.Send(np.arange(4.0), dest=1, tag=9)
        comm.send({"a": [1, 2]}, dest=1, tag=11)
    elif r == 1:
        a = np.empty(4)
        comm.Recv(a, status=status)
        check("Recv any", a[-1] == 3 and status.Get_tag() == 9)
        check("recv", comm.recv(source=xgeo.mpi.ANY_SOURCE, tag=11) == {"a": [1, 2]})

    everyone = [{"rank": k} for k in range(p)]
    check("bcast", comm.bcast(everyone[r], root=p - 1) == everyone[-1])
    check("gather", comm.gather(everyone[r], root=0) == (everyone if r == 0 else None))
    check("allgather", comm.allgather(everyone[r]) == everyone)
    check("scatter", comm.scatter(everyone if r == 0 else None, root=0) == everyone[r])
    check(
        "alltoall",
        comm.alltoall([(r, k) for k in range(p)]) == [(k, r) for k in range(p)],
    )
    check("allreduce", comm.allreduce(r + 1) == p * (p + 1) // 2)
    check(
        "reduce", comm.reduce(r, op=xgeo.mpi.MAX, root=0) == (p - 1 if r == 0 else None)
    )
    check("sendrecv", comm.sendrecv(r, right, source=left) == left)
    request = comm.isend(r, dest=right)
    check("isend", comm.recv(source=left) == left)
    request.wait()

    group = comm.Split(color=r % 2, key=r)
    members = [k for k in range(p) if k % 2 == r % 2]
    check("Split", group.allgather(r) == members and group.Get_size() == len(members))
    group.Free()

    x = np.ones(4 * p)
    with_raises(xgeo.mpi.Exception, lambda: comm.Allgather(x[:p], x[: p * p]))
    with_raises(xgeo.mpi.Exception, lambda: comm.Allreduce(x[:2], x[1:3]))
    with_raises(xgeo.mpi.Exception, lambda: comm.Allgather(x, np.empty(p)))
    with_raises(
        ValueError if p > 1 else xgeo.mpi.Exception,
        lambda: comm.Allgather(x, np.empty(p + 1)),
    )
    with_raises(
        ValueError,
        lambda: comm.Allgatherv(x, [np.empty(1), [4 * p] * p]),
    )
    with_raises(TypeError, lambda: comm.Allreduce(x, None))
    with_raises(KeyError, lambda: comm.Bcast(np.empty(2, object)))
    with_raises(BufferError, lambda: comm.Bcast(np.ones((4, 4))[:, 0]))
    with_raises(RuntimeError, lambda: comm.Allreduce(x, x.copy(), xgeo.mpi.BAND))
    with_raises(RuntimeError, lambda: comm.Send(x, p))
    if p > 1 and xgeo.mpi._CHECK:
        with_raises(ValueError, lambda: comm.Bcast(bytearray(4 + (r == p - 1))))
    with_raises(
        ValueError,
        lambda: comm.Allgatherv(x[:1], [np.empty(p), [1] * (p - 1)]),
    )
    with_raises(
        ValueError,
        lambda: comm.Allgatherv(x[:1], [np.empty(p), ([1] * p, [-1] * p)]),
    )
    with_raises(OverflowError, lambda: comm.Send(x, 0, 2**32))
    with_raises(OverflowError, lambda: comm.Send(x, 2**32))
    for code in ("i1", "u1", "i2", "u2", "u4", "u8", "c8", "c16"):
        got = np.zeros(3, code)
        comm.Allreduce(np.full(3, 2, code), got)
        check(f"sum {code}", np.array_equal(got, np.full(3, 2 * p, code)))
    flags = np.zeros(1, "?")
    comm.Allreduce(np.array([r == 0]), flags, xgeo.mpi.LOR)
    check("bool lor", flags[0])
    fortran = np.full((3, 4), float(r), order="F")
    fortran[1] = 7
    comm.Bcast(fortran)
    check("fortran order", fortran[0, 3] == 0 and fortran[1, 2] == 7)
    pending = comm.irecv(source=left)
    comm.send([r], right)
    check("irecv", pending.wait() == [left])
    try:
        comm.Send(np.ones(2), p)
    except xgeo.mpi.Exception as e:
        check("error class", e.Get_error_class() == xgeo.mpi.ERR_RANK)
    check("null comm", comm.Split(xgeo.mpi.UNDEFINED) == xgeo.mpi.COMM_NULL)
    twin = comm.Dup()
    check("dup", twin != comm and twin.allreduce(1) == p)
    twin.Free()
    comm.Barrier()
    check("iprobe empty", not comm.iprobe(tag=12))
    request = comm.Isend(np.full(3, r), right, 11)
    status = xgeo.mpi.Status()
    check("probe", comm.Probe(left, 11, status) and status.Get_count() == 24)
    check(
        "iprobe", comm.Iprobe(xgeo.mpi.ANY_SOURCE, 11, status) and status.source == left
    )
    got = np.zeros(3, int)
    comm.Recv(got, left, 11)
    request.Wait()
    check("probed recv", got[0] == left)
    spare = comm.Split()
    spare.Free()
    with_raises(RuntimeError, spare.Barrier)

    # Dropped requests must keep their buffers until completion.
    comm.isend(bytes([r]) * 4_000_000, right)
    gc.collect()
    junk = [bytearray(b"x" * 4_000_000) for _ in range(3)]
    check("dropped isend", comm.recv(source=left) == bytes([left]) * 4_000_000)
    comm.Irecv(np.empty(500_000), left, 7)
    gc.collect()
    junk = [np.zeros(500_000) for _ in range(3)]
    comm.Send(np.ones(500_000), right, 7)
    comm.Barrier()
    check("dropped irecv", not any(j.any() for j in junk))
    thread = threading.Thread(target=lambda: with_raises(RuntimeError, comm.Barrier))
    thread.start()
    thread.join()
    one = (ctypes.c_double * 1)(1.0)
    comm.Allreduce(one, total_ctypes := (ctypes.c_double * 1)())
    check("ctypes", total_ctypes[0] == p)
    for kind in ("datetime64[ns]", "timedelta64[s]"):
        want = np.arange(5).astype(kind)
        got = want.copy() if not r else np.zeros(5, kind)
        comm.Bcast(got)
        check(kind, np.array_equal(got, want))
        low = np.zeros(1, kind)
        comm.Allreduce(np.full(1, r + 10, kind), low, xgeo.mpi.MIN)
        check(f"{kind} min", low.astype("i8")[0] == 10)
    comm.Barrier()
    if r == 0:
        print(f"Passed with {p} rank(s)")


if __name__ == "__main__":
    test_mpi()
