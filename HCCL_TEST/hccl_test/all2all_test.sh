#!/bin/bash
export ASCEND_GLOBAL_LOG_LEVEL=0  # 0:DEBUG, 1:INFO, 2:WARNING, 3:ERROR
# export ASCEND_SLOG_PRINT_TO_STDOUT=1  # 日志输出到标准输出

# # 或者更详细的配置
# export HCCL_ENABLE_LOGGING=1
# export HCCL_LOG_LEVEL=1  # 1:INFO级别
# 每个rank的数据为16KB的倍数时，带宽更高
mpirun -n 8 ./bin/alltoall_test -b 8K -e 2G -f 2 -p 8 > all2all_8p.log 2>&1