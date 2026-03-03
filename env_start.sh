#!/bin/bash
export HCCL_WHITELIST_DISABLE=1
export OMP_NUM_THREADS=1
torchrun --nproc_per_node=8 hccl_test.py