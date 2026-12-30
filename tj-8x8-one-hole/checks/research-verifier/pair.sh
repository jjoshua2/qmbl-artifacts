#!/bin/bash
# pair.sh STATE SEED1 SEED2 DIR [INSTANCE]: both full runs on the research verifier with tj.cpp, for the _any state. The same line continues a stopped pair.
export VERIFIER=${VERIFIER:?path of the research verifier 2.10.0} J=0.3333333333333333 ENG=$PWD/$1.npz OMP_NUM_THREADS=${T:-4}
exec python -u accel/pair.py --instance-file data/tJ/${5:-square_64_O_h1_J0.333333}.json --state tj_any.py:build_model --params $1.msgpack --kernel tj_any.py:make_kernel --max-hours 8 --seeds $2 $3 ${CONFIGS:+--configs $CONFIGS} --dir $4
