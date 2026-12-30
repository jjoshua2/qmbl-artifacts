#!/bin/bash
# pair.sh STATE SEED1 SEED2 DIR: both full runs on the research verifier with ../tj.cpp. The same line continues a stopped pair.
# Run it in the folder with STATE.npz (build/export_tj.py), STATE.msgpack and tj_mps.py. Needs VERIFIER (a checkout of jjoshua2/verifier at 248067cf) and
# INSTANCE (the instance's JSON file). Build ../libtj.so first.
export J=0.35 ENG=$PWD/$1.npz OMP_NUM_THREADS=4
exec python -u "$(dirname "$0")/pair.py" --instance-file "$INSTANCE" --state tj_mps.py:build_model --params $1.msgpack --kernel tj_mps.py:make_kernel --max-hours 12 --seeds $2 $3 ${CONFIGS:+--configs $CONFIGS} --dir $4
