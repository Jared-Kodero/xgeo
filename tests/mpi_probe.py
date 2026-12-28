"""Run with bash tests/mpi_diag.sh. Reports where MPI fails and what it loaded."""

from pathlib import Path

from xgeo import mpi


def libraries() -> str:
    names = ("libmpi", "libuc", "hcoll", "libopen-")
    maps = Path("/proc/self/maps").read_text().splitlines()
    return "\n".join(
        sorted({m.split()[-1] for m in maps if any(n in m for n in names)})
    )


lib = mpi._load_mpi_lib()
print(f"loaded\n{libraries()}", flush=True)
comm = mpi.COMM_WORLD
rank = comm.rank
print(f"init ok {rank}", flush=True)
comm.Barrier()
print(f"barrier ok {rank}", flush=True)
