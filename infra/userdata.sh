#!/bin/bash
# Ported + adapted from 05-chemical-reaction-network/infra/userdata.sh (house AWS pattern).
# This study needs scipy (manhattan -> ceilings imports scipy at import time) + numpy; runs
# coupled_ablation.py across all cores.
set -x
exec > /var/log/cc-ablation.log 2>&1

# Hard watchdog: terminate within 1 h no matter what (the sweep finishes in minutes on 32 cores).
( sleep 3600; shutdown -h now ) &

# One numpy/BLAS thread per pool worker -- avoid oversubscription.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

BUCKET=3body-compute-290318
PREFIX=memristive-crossbar

# Upload results (if any) AND the log on ANY exit, then terminate -- a partial JSON survives interruption.
cleanup() {
  aws s3 cp /opt/ccab/coupled_ablation_parity3.json s3://$BUCKET/$PREFIX/out/coupled_ablation_parity3.json || true
  aws s3 cp /var/log/cc-ablation.log s3://$BUCKET/$PREFIX/out/run.log || true
  shutdown -h now
}
trap cleanup EXIT

# Live observability: stream the log (+ partial JSON) to S3 every 30 s.
( while true; do
    sleep 30
    aws s3 cp /var/log/cc-ablation.log s3://$BUCKET/$PREFIX/out/run.log >/dev/null 2>&1 || true
    [ -f /opt/ccab/coupled_ablation_parity3.json ] &&       aws s3 cp /opt/ccab/coupled_ablation_parity3.json s3://$BUCKET/$PREFIX/out/coupled_ablation_parity3.json >/dev/null 2>&1 || true
  done ) &

dnf install -y python3-pip
pip3 install numpy scipy

mkdir -p /opt/ccab && cd /opt/ccab
aws s3 cp s3://$BUCKET/$PREFIX/code/ . --recursive

# NOTE: `nproc --all` (installed CPUs), NOT bare `nproc`: GNU nproc honors OMP_NUM_THREADS, which we
# set to 1 above for BLAS, so bare `nproc` would return 1 and run the sweep serially (past the watchdog).
python3 coupled_ablation.py --nproc $(nproc --all) --out coupled_ablation_parity3.json
aws s3 cp /opt/ccab/coupled_ablation_parity3.json s3://$BUCKET/$PREFIX/out/coupled_ablation_parity3.json
# trap(EXIT) + 30s streamer upload the log/results; instance self-terminates.
