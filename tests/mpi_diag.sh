#!/usr/bin/env bash
# Run from the repository root with the failing MPI module loaded.
for opt in UCX_HANDLE_ERRORS=none UCX_MEM_EVENTS=no 'OMPI_MCA_coll=^hcoll,ucc' OMPI_MCA_pml=ob1; do
    echo "== $opt"
    env "$opt" mpirun -x "${opt%%=*}" -n 2 python -X faulthandler -u tests/mpi_probe.py 2>&1 | grep -v libcuda | tail -40
    echo "exit status ${PIPESTATUS[0]}"
done
