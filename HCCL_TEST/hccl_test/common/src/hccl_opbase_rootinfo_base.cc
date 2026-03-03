#include <stdio.h>
#include <math.h>
#include <unistd.h>
#include <chrono>
#include <string>
#include <cmath>
#include <cstdint>
#include <hccl/hccl_types.h>
#include "hccl_opbase_rootinfo_base.h"
#include <fstream>
#include <iostream>

namespace hccl
{
HcclOpBaseTest::HcclOpBaseTest()
{
    host_buf = nullptr;
    recv_buff_temp = nullptr;
    check_buf = nullptr;
}

HcclOpBaseTest::~HcclOpBaseTest()
{
    destory_alloc_buf();
}

int HcclOpBaseTest::hccl_op_base_test()
{
    return 0;
}

void HcclOpBaseTest::init_data_count()
{
    switch(dtype)
    {
        case HCCL_DATA_TYPE_FP32:
            data->count = (data->data_size + sizeof(float) - 1)/sizeof(float); //count向上取整
            data->type_size = sizeof(float);
            break;
        case HCCL_DATA_TYPE_INT32:
            data->count = (data->data_size + sizeof(int) - 1)/sizeof(int);
            data->type_size = sizeof(int);
            break;
        case HCCL_DATA_TYPE_BFP16:
        case HCCL_DATA_TYPE_FP16:
        case HCCL_DATA_TYPE_INT16:
            data->count = (data->data_size + sizeof(short) - 1)/sizeof(short);
            data->type_size = sizeof(short);
            break;
        case HCCL_DATA_TYPE_INT8:
            data->count = (data->data_size + sizeof(signed char) - 1)/sizeof(signed char);
            data->type_size = sizeof(signed char);
            break;
        case HCCL_DATA_TYPE_INT64:
        case HCCL_DATA_TYPE_FP64:
            data->count = (data->data_size + sizeof(long long) - 1)/sizeof(long long);
            data->type_size = sizeof(long long);
            break;
        case HCCL_DATA_TYPE_UINT64:
            data->count = (data->data_size + sizeof(unsigned long long) - 1)/sizeof(unsigned long long);
            data->type_size = sizeof(unsigned long long);
            break;
        case HCCL_DATA_TYPE_UINT8:
            data->count = (data->data_size + sizeof(unsigned char) - 1)/sizeof(unsigned char);
            data->type_size = sizeof(unsigned char);
            break;
        case HCCL_DATA_TYPE_UINT16:
            data->count = (data->data_size + sizeof(unsigned short) - 1)/sizeof(unsigned short);
            data->type_size = sizeof(unsigned short);
            break;
        case HCCL_DATA_TYPE_UINT32:
            data->count = (data->data_size + sizeof(unsigned int) - 1)/sizeof(unsigned int);
            data->type_size = sizeof(unsigned int);
            break;
        default:
            data->count = (data->data_size + sizeof(float) - 1)/sizeof(float);
            data->type_size = sizeof(float);
            break;
    }
    return;
}

int HcclOpBaseTest::init_buf_val()
{
    return 0;
}

int HcclOpBaseTest::check_buf_result()
{
    return 0;
}

void HcclOpBaseTest::no_verification()
{
    check = 0; //不进行校验
    if (rank_id == root_rank && print_dump) {
        printf("Warning: The calculation result overflows, No verification is performed.\n");
        print_dump = false;
    }
    return;
}

void HcclOpBaseTest::is_initdata_overflow()
{
    if((dtype == HCCL_DATA_TYPE_INT8 || dtype == HCCL_DATA_TYPE_UINT8) && rank_size >= 128) {
        check = 0; //不进行校验
        if (rank_id == root_rank && print_dump) {
            printf("Warning: The initdata overflows, No verification is performed.\n");
            print_dump = false;
        }
    }
    return;
}

void HcclOpBaseTest::is_data_overflow()
{
    if (op_type == HCCL_REDUCE_PROD) {
        if (dtype == HCCL_DATA_TYPE_FP16 && rank_size >= 16) {
            no_verification();
        }
        if (dtype == HCCL_DATA_TYPE_FP32 && rank_size >= 128) {
            no_verification();
        }
        if ((dtype == HCCL_DATA_TYPE_INT8 || dtype == HCCL_DATA_TYPE_UINT8) && rank_size >= 7) {
            no_verification();
        }
        if ((dtype == HCCL_DATA_TYPE_INT32 || dtype == HCCL_DATA_TYPE_UINT32)  && rank_size >= 31) {
            no_verification();
        }
        if ((dtype == HCCL_DATA_TYPE_INT64 || dtype == HCCL_DATA_TYPE_UINT64) && rank_size >= 63) {
            no_verification();
        }
    } else if (op_type == HCCL_REDUCE_SUM) {
        if((dtype == HCCL_DATA_TYPE_INT8 || dtype == HCCL_DATA_TYPE_UINT8) && rank_size >= 63) {
            no_verification();
        }
    }

    return;
}

void HcclOpBaseTest::print_execution_time(double average_time_us, double algorithm_bandwith_GBytes_s)
{
    //不开启结果校验场景
    if (check == 0)
    {
        if (rank_id == root_rank) {
            if (print_header)
            {
                printf("%-15s | %-12s | %-18s | %s\n", data_size, aveg_time, alg_bandwidth, verification_result);
                print_header = false;
            }
            printf("%-17llu | %-14.2f | %-20.5f | NULL\n", data->data_size, average_time_us, algorithm_bandwith_GBytes_s);
        }
        return;
    }

    // 开启结果校验，部分rank结果校验失败场景
    bool check_result[rank_size];
    if (check_err != 0)
    {
        check_result[rank_id] = false; // 结果校验失败
        printf("rank id %d, check result failed, %-17llu | %-14.2f | %-20.5f | failed\n", rank_id, data->data_size, 
            average_time_us, algorithm_bandwith_GBytes_s);
    } else {
        check_result[rank_id] = true; // 结果校验成功
    }

    if (rank_id == root_rank)
    {
        if (print_header)
        {
            printf("%-15s | %-12s | %-18s | %s\n", data_size, aveg_time, alg_bandwidth, verification_result);
            print_header = false;
        }

        if (!check_result[root_rank])
        {
            printf("%-17llu | %-14.2f | %-20.5f | failed\n", data->data_size, average_time_us, algorithm_bandwith_GBytes_s);
        } else {
            printf("%-17llu | %-14.2f | %-20.5f | success\n", data->data_size, average_time_us, algorithm_bandwith_GBytes_s);
        }
        std::string csv_file = "hccl_op_base_test_result.csv";
        // 将结果写入csv文件
        std::ofstream outfile;
        // 检查文件是否存在
        bool file_exists = false;
        std::ifstream infile(csv_file);
        if (infile.good()) {
            file_exists = true;
        }
        // 以追加模式打开文件
        outfile.open(csv_file, std::ios::app);
        if (!outfile.is_open()) {
            std::cerr << "Error opening file: " << csv_file << std::endl;
            return;
        }
        if(file_exists == false) {
            // 写入表头
            outfile << "data_size_bytes,average_time_us,algorithm_bandwith_GBytes_s\n";
        }
        outfile << data->data_size << "," << average_time_us << "," << algorithm_bandwith_GBytes_s << "\n";
    }
    return;
}

int HcclOpBaseTest::destory_alloc_buf()
{
    if (host_buf != nullptr) {
        ACLCHECK(aclrtFreeHost(host_buf));
        host_buf = nullptr;
    }
    if (recv_buff_temp != nullptr) {
        ACLCHECK(aclrtFreeHost(recv_buff_temp));
        recv_buff_temp = nullptr;
    }
    if (check_buf != nullptr) {
        ACLCHECK(aclrtFreeHost(check_buf));
        check_buf = nullptr;
    }
    return 0;
}
}
