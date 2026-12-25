#!/bin/bash
# aotrun.sh WORKTREE script args...: run with jax 0.11.2 + libtpu for AOT v5e compiles
W=$1; shift; cd /tmp; PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$W exec timeout 3000 $OPT/pallas/venv11/bin/python "$@"
