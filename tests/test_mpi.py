"""Run with mpiexec -n 4 python test_mpi.py. Also supports one rank."""

import os
import sys

if not __package__:
    # Put the package root on sys.path instead of exposing core/operator.py.
    directory = os.path.dirname(os.path.realpath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.realpath(p) != directory]
    sys.path.insert(0, os.path.dirname(os.path.dirname(directory)))
    __package__ = "xgeo.core"

from array import array
from concurrent.futures import ThreadPoolExecutor
from unittest import TestCase

from ..core import mpi


def test_mpi() -> None:
    check = TestCase()
    with ThreadPoolExecutor(1) as pool, check.assertRaises(RuntimeError):
        pool.submit(mpi.rank).result()
    r, p = mpi.rank(), mpi.size()
    root = p - 1
    ring = array("i", [-1])
    received = mpi.sendrecv(array("i", [r]), (r + 1) % p, ring, (r - 1) % p)
    assert received == ring.itemsize and ring[0] == (r - 1) % p
    assert list(mpi.partition(11)) == list(range(r, 11, p))
    if p > 1:
        if r == 0:
            mpi.send(b"a\0b", root, 9)
            mpi.send(b"", root)
        if r == root:
            dst = bytearray(b"----")
            assert mpi.recv(dst, 0, 9) == 3
            assert dst == b"a\0b-"
            assert mpi.recv(dst, 0) == 0
    with check.assertRaises(ValueError):
        mpi.send(b"", r, mpi._mpi().tag_ub + 1)
    with check.assertRaises(ValueError):
        mpi.recv(bytearray(1), p)
    msg = b"abc" if r == root else bytearray(3)
    mpi.broadcast(msg, root)
    assert msg == b"abc"
    data = array("i", [r])
    full = array("i", [-1]) * p
    mpi.gather(data, full if r == root else None, root)
    if r == root:
        assert full.tolist() == list(range(p))
    data[0] = -1
    mpi.scatter(full if r == root else None, data, root)
    assert data[0] == r
    mpi.allgather(data, full)
    assert full.tolist() == list(range(p))
    for n in (0, p - 1, 2 * p + 1):
        indices = mpi.partition(n, contiguous=True)
        local = array("i", indices)
        total = array("i", [-1]) * n
        mpi.gatherv(local, total if r == root else None, root)
        if r == root:
            assert total.tolist() == list(range(n))
        out = array("i", [-1]) * len(local)
        mpi.scatterv(total if r == root else None, out, root)
        assert out == local
        mpi.allgatherv(memoryview(local).toreadonly(), total)
        assert total.tolist() == list(range(n))
    for fmt in "iqfd":
        values = array(fmt, [r, 1])
        result = array(fmt, [0, 0])
        for op, expected in (
            ("min", [0, 1]),
            ("max", [root, 1]),
            ("sum", [p * (p - 1) // 2, p]),
        ):
            mpi.reduce(values, result if r == root else None, op, root)
            if r == root:
                assert result.tolist() == expected
            result[0] = -1
            mpi.allreduce(values, result, op)
            assert result.tolist() == expected
    with check.assertRaises((ValueError, TypeError)):
        mpi.gather(b"x")
    with check.assertRaises(ValueError):
        mpi.gather(b"x", bytearray(p + 1))
    with check.assertRaises(ValueError):
        mpi.allgather(memoryview(full)[:1], full)
    with check.assertRaises(TypeError):
        mpi.broadcast(memoryview(bytearray(6))[::2])
    if p > 1:
        with check.assertRaises(ValueError):
            mpi.broadcast(bytearray(r))
        with check.assertRaises(ValueError):
            mpi.broadcast(bytearray(2), r)
        with check.assertRaises(ValueError):
            if r:
                mpi.barrier()
            else:
                mpi.broadcast(b"x")
        with check.assertRaises((TypeError, ValueError)):
            mpi.broadcast(b"x")
    mpi.barrier()
    if r == 0:
        print(f"Passed with {p} rank(s)")


if __name__ == "__main__":
    test_mpi()
