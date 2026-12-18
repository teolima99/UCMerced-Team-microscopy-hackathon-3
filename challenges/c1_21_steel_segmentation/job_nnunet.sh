#!/bin/bash
# bash job_nnunet.sh prepare (CPU) | train (GPU) | test (GPU, once)
cd "$(dirname "$0")"
B=$(realpath ../../outputs/c1_21)/nnunet; mkdir -p $B
export nnUNet_raw=$B/raw nnUNet_preprocessed=$B/pre nnUNet_results=$B/results nnUNet_n_proc_DA=0 nnUNet_compile=f OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1  # no worker processes: the pod has little shared memory
case $1 in
  prepare) python nnunet_ref.py prepare ;;
  train) nnUNetv2_train 121 2d 0 -tr nnUNetTrainer_100epochs ${RESUME:+--c} | grep --line-buffered -E "Epoch time|Error|error" | awk 'NR % 10 == 1 {print "NNUNET", NR, $0; fflush()}'; python nnunet_ref.py score ;;
  test) python nnunet_ref.py test ;;
esac
