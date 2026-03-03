import pandas as pd
import numpy as np
import subprocess
import os

def calculate_all2all_data_size(row):
    """
    计算每个 rank 在 all2all 中发送的数据量
    
    公式：
    send_per_rank = (n_global_emb / n_ranks) × batch_size × embedding_dim × 4 bytes
    
    对于 DLRM:
    - n_global_emb = len(arch_embedding_size.split('-'))
    - batch_size = mini_batch_size
    - embedding_dim = arch_sparse_feature_size
    - n_ranks = npu_count
    """
    # 解析 embedding 表数量
    emb_tables = row['arch_embedding_size'].split('-')
    n_global_emb = len(emb_tables)
    
    # 获取配置参数
    batch_size = row['mini_batch_size']
    total_size = row['data_size']
    embedding_dim = row['arch_sparse_feature_size']
    n_ranks = row['npu_count']
    
    # 每个 rank 的本地 embedding 表数量
    n_local_emb = n_global_emb / n_ranks
    
    # 每个 rank 发送的数据量 (bytes)
    send_per_rank = n_local_emb * total_size * embedding_dim * 4  # 4 bytes per float32
    
    return int(send_per_rank)

def load_hccl_results(csv_path):
    """
    加载 HCCL all2all 测试结果
    返回：data_size -> time_us 的映射字典
    """
    df = pd.read_csv(csv_path)
    
    # 创建数据大小到时间的映射
    size_to_time = {}
    for _, row in df.iterrows():
        size_bytes = int(row['data_size_bytes'])
        time_us = float(row['average_time_us'])
        bandwidth = float(row['algorithm_bandwith_GBytes_s'])
        
        size_to_time[size_bytes] = {
            'time_us': time_us,
            'bandwidth_gbps': bandwidth
        }
    
    return size_to_time

def find_closest_tested_size(target_size, size_to_time):
    """
    找到最接近的已测试数据大小
    """
    tested_sizes = np.array(list(size_to_time.keys()))
    idx = np.argmin(np.abs(tested_sizes - target_size))
    closest_size = tested_sizes[idx]
    
    return closest_size, size_to_time[closest_size]

def run_alltoall_test(data_size_bytes):
    """
    运行 HCCL all2all 测试
    
    参数:
    - data_size_bytes: 每个 rank 发送的数据大小（字节）
    
    返回:
    - time_us: 平均时间（微秒）
    - bandwidth_gbps: 带宽（GB/s）
    """
    # 转换为合适的单位
    if data_size_bytes < 1024:
        size_str = f"{data_size_bytes}"
    elif data_size_bytes < 1024 * 1024:
        size_str = f"{data_size_bytes // 1024}K"
    elif data_size_bytes < 1024 * 1024 * 1024:
        size_str = f"{data_size_bytes // (1024 * 1024)}M"
    else:
        size_str = f"{data_size_bytes // (1024 * 1024 * 1024)}G"
    
    # 运行测试命令
    cmd = f"mpirun -n 8 ./bin/alltoall_test -b {size_str} -e {size_str} -f 1 -p 8"
    
    try:
        print(f"  Running: {cmd}")
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=60,
            cwd="/data/qc/HCCL/HCCL_TEST/hccl_test"
        )
        
        # 解析输出
        output = result.stdout
        lines = output.split('\n')
        
        # 查找包含测试结果的行
        for line in lines:
            if 'Avg' in line or 'avg' in line:
                parts = line.split()
                if len(parts) >= 5:
                    try:
                        time_us = float(parts[3])
                        algbw = float(parts[4])
                        return time_us, algbw
                    except:
                        continue
        
        print(f"  Warning: Could not parse output")
        return None, None
        
    except subprocess.TimeoutExpired:
        print(f"  Timeout for size {size_str}")
        return None, None
    except Exception as e:
        print(f"  Error: {e}")
        return None, None

def main():
    print("=" * 80)
    print("All2All Communication Time Extraction")
    print("=" * 80)
    
    # 1. 加载 CSV 文件
    input_csv = "useful_data_3.csv"
    hccl_results_csv = "hccl_op_base_test_result.csv"
    output_csv = "useful_data_4.csv"
    
    print(f"\n[1] Loading {input_csv}...")
    df = pd.read_csv(input_csv)
    print(f"  Total rows: {len(df)}")
    
    # 2. 加载已有的 HCCL 测试结果
    print(f"\n[2] Loading HCCL test results from {hccl_results_csv}...")
    size_to_time = load_hccl_results(hccl_results_csv)
    print(f"  Loaded {len(size_to_time)} tested data sizes")
    
    # 3. 计算每行的 all2all 数据大小
    print(f"\n[3] Calculating all2all data sizes...")
    df['all2all_data_size_bytes'] = df.apply(calculate_all2all_data_size, axis=1)
    
    # 统计唯一的数据大小
    unique_sizes = df['all2all_data_size_bytes'].unique()
    print(f"  Unique data sizes: {len(unique_sizes)}")
    
    # 4. 为每行提取或测试 all2all 时间
    print(f"\n[4] Extracting all2all communication times...")
    
    all2all_times = []
    all2all_bws = []
    needs_test = []
    closest_sizes = []
    size_diffs = []
    
    for idx, row in df.iterrows():
        target_size = row['all2all_data_size_bytes']
        
        # 查找最接近的已测试大小
        closest_size, result = find_closest_tested_size(target_size, size_to_time)
        
        size_diff = abs(closest_size - target_size)
        size_diff_pct = (size_diff / target_size) * 100
        
        closest_sizes.append(closest_size)
        size_diffs.append(size_diff)
        
        # 如果差异小于 5%，使用已有结果
        if size_diff_pct < 5.0:
            all2all_times.append(result['time_us'])
            all2all_bws.append(result['bandwidth_gbps'])
            needs_test.append(False)
            
            if (idx + 1) % 10 == 0:
                print(f"  Row {idx+1}/{len(df)}: size={target_size} bytes, "
                      f"using closest={closest_size} (diff={size_diff_pct:.1f}%), "
                      f"time={result['time_us']:.2f} us")
        else:
            # 需要运行测试
            needs_test.append(True)
            all2all_times.append(None)
            all2all_bws.append(None)
            
            print(f"  Row {idx+1}/{len(df)}: size={target_size} bytes, "
                  f"closest={closest_size} (diff={size_diff_pct:.1f}%), NEEDS TEST")
    
    # 添加到 DataFrame
    df['all2all_time_us'] = all2all_times
    df['all2all_bandwidth_gbps'] = all2all_bws
    df['all2all_closest_tested_size'] = closest_sizes
    df['all2all_size_diff_bytes'] = size_diffs
    df['all2all_needs_test'] = needs_test
    
    # 5. 运行缺失的测试
    missing_count = sum(needs_test)
    if missing_count > 0:
        print(f"\n[5] Running tests for {missing_count} missing sizes...")
        
        # 获取需要测试的唯一大小
        missing_sizes = df[df['all2all_needs_test']]['all2all_data_size_bytes'].unique()
        print(f"  Unique sizes to test: {len(missing_sizes)}")
        
        size_test_results = {}
        for i, size in enumerate(missing_sizes):
            print(f"\n  Test {i+1}/{len(missing_sizes)}: size={size} bytes ({size/(1024*1024):.2f} MB)")
            time_us, bw_gbps = run_alltoall_test(size)
            
            if time_us is not None:
                size_test_results[size] = {
                    'time_us': time_us,
                    'bandwidth_gbps': bw_gbps
                }
                print(f"    Result: time={time_us:.2f} us, bandwidth={bw_gbps:.2f} GB/s")
            else:
                print(f"    Failed to get result")
        
        # 更新 DataFrame
        for idx, row in df[df['all2all_needs_test']].iterrows():
            size = row['all2all_data_size_bytes']
            if size in size_test_results:
                df.at[idx, 'all2all_time_us'] = size_test_results[size]['time_us']
                df.at[idx, 'all2all_bandwidth_gbps'] = size_test_results[size]['bandwidth_gbps']
    else:
        print(f"\n[5] No missing tests needed - all sizes found in existing results!")
    
    # 6. 保存结果
    print(f"\n[6] Saving results to {output_csv}...")
    df.to_csv(output_csv, index=False)
    
    # 7. 打印统计信息
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    print(f"\nData Size Statistics:")
    print(f"  Min: {df['all2all_data_size_bytes'].min():,} bytes ({df['all2all_data_size_bytes'].min()/(1024*1024):.2f} MB)")
    print(f"  Max: {df['all2all_data_size_bytes'].max():,} bytes ({df['all2all_data_size_bytes'].max()/(1024*1024):.2f} MB)")
    print(f"  Mean: {df['all2all_data_size_bytes'].mean():,.0f} bytes ({df['all2all_data_size_bytes'].mean()/(1024*1024):.2f} MB)")
    
    valid_times = df[df['all2all_time_us'].notna()]
    if len(valid_times) > 0:
        print(f"\nAll2All Time Statistics (valid results: {len(valid_times)}/{len(df)}):")
        print(f"  Min: {valid_times['all2all_time_us'].min():.2f} us")
        print(f"  Max: {valid_times['all2all_time_us'].max():.2f} us")
        print(f"  Mean: {valid_times['all2all_time_us'].mean():.2f} us")
        print(f"  Median: {valid_times['all2all_time_us'].median():.2f} us")
        
        print(f"\nAll2All Bandwidth Statistics:")
        print(f"  Min: {valid_times['all2all_bandwidth_gbps'].min():.2f} GB/s")
        print(f"  Max: {valid_times['all2all_bandwidth_gbps'].max():.2f} GB/s")
        print(f"  Mean: {valid_times['all2all_bandwidth_gbps'].mean():.2f} GB/s")
    
    print(f"\n✓ Results saved to {output_csv}")
    
    # 8. 显示前几行示例
    print("\n" + "=" * 80)
    print("SAMPLE DATA (first 5 rows)")
    print("=" * 80)
    print(df[['mini_batch_size', 'arch_sparse_feature_size', 'num_indices_per_lookup',
              'all2all_data_size_bytes', 'all2all_time_us', 'all2all_bandwidth_gbps']].head())

if __name__ == "__main__":
    main()