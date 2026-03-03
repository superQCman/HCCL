import pandas as pd
import matplotlib.pyplot as plt
import os

# CSV 文件路径
file_path = r'./hccl_op_base_test_result.csv'

# 检查文件是否存在，如果不存在尝试读取当前目录下的同名文件
if not os.path.exists(file_path):
    file_path = 'hccl_op_base_test_result.csv'

try:
    # 读取 CSV 文件
    # on_bad_lines='skip' 可以跳过格式错误的行
    df = pd.read_csv(file_path, on_bad_lines='skip')

    # --- 数据清洗 ---
    # 强制将列转换为数字，无法转换的（如重复的表头）变为 NaN
    df['data_size_bytes'] = pd.to_numeric(df['data_size_bytes'], errors='coerce')
    df['algorithm_bandwith_GBytes_s'] = pd.to_numeric(df['algorithm_bandwith_GBytes_s'], errors='coerce')

    # 删除包含 NaN 的行
    df = df.dropna()

    # --- 绘图 ---
    plt.figure(figsize=(12, 7))
    
    # 分离数据：判断是否为 16KB (16 * 1024) 的倍数
    # 注意：浮点数取模通常没问题，但为了精确匹配整数倍，数据本身应为整数意义
    mask_16kb = (df['data_size_bytes'] % (8*16 * 1024) == 0)
    
    df_16kb = df[mask_16kb]
    df_other = df[~mask_16kb]

    # 绘制其他数据点 (蓝色)
    

    # 绘制 16KB 倍数的数据点 (红色)
    plt.scatter(df_16kb['data_size_bytes'], df_16kb['algorithm_bandwith_GBytes_s'], 
                alpha=0.8, s=20, c='r', label='128KB Multiples')
    
    

    # 设置横轴为对数坐标 (因为数据量跨度通常很大，从几KB到几GB)
    # 如果你想看线性坐标，注释掉下面这一行即可
    plt.xscale('log')

    # 设置标签和标题
    plt.xlabel('Communication Data Size (Bytes) [Log Scale]')
    plt.ylabel('Algorithm Bandwidth (GB/s)')
    plt.title('HCCL Communication Bandwidth vs Data Size')
    
    # 添加 100MB 和 200MB 的垂直虚线
    mb_100 = 100 * 1024 * 1024
    mb_200 = 200 * 1024 * 1024
    mb_10 = 10 * 1024 * 1024
    GB_1 = 1 * 1024 * 1024 * 1024
    
    plt.axvline(x=mb_100, color='green', linestyle='--', alpha=0.7, label='100MB')
    plt.axvline(x=mb_200, color='orange', linestyle='--', alpha=0.7, label='200MB')
    plt.axvline(x=mb_10, color='purple', linestyle='--', alpha=0.7, label='10MB')
    plt.axvline(x=GB_1, color='brown', linestyle='--', alpha=0.7, label='1GB')

    # 显示网格
    plt.grid(True, which="both", ls="-", alpha=0.2)
    
    # 显示图例
    plt.legend()

    # 自动调整布局并显示
    plt.tight_layout()
    # plt.show()
    plt.savefig('hccl_all2all_bandwidth_plot.png', dpi=300)
    
    # --- 修改开始：深入分析 "Other Sizes" ---
    plt.figure(figsize=(12, 7))
    
    # 假设 Rank Size 为 8 (根据你之前的 8*16KB 推断)
    # 检查是否能被 32KB (4*1024*8) 整除
    mask_aligned_512 = (df_other['data_size_bytes'] % (4*1024*8) == 0)
    
    df_other_aligned = df_other[mask_aligned_512]
    df_other_misaligned = df_other[~mask_aligned_512]

    # 绘制 "Other" 中相对对齐较好的点 (绿色)
    plt.scatter(df_other_aligned['data_size_bytes'], df_other_aligned['algorithm_bandwith_GBytes_s'], 
                alpha=0.6, s=15, c='g', label='Other (32KB Aligned)')
    
    
    
    # 第二张图也加上这两条线
    plt.axvline(x=mb_100, color='green', linestyle='--', alpha=0.7, label='100MB')
    plt.axvline(x=mb_200, color='orange', linestyle='--', alpha=0.7, label='200MB')
    plt.axvline(x=mb_10, color='purple', linestyle='--', alpha=0.7, label='10MB')
    plt.axvline(x=GB_1, color='brown', linestyle='--', alpha=0.7, label='1GB')

    plt.xscale('log')
    plt.xlabel('Communication Data Size (Bytes) [Log Scale]')
    plt.ylabel('Algorithm Bandwidth (GB/s)')
    plt.title('HCCL Communication Bandwidth vs Data Size')
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig('hccl_all2all_bandwidth_plot_2.png', dpi=300)
    
    plt.figure(figsize=(12, 7))
    # 绘制 "Other" 中完全不对齐的点 (蓝色)
    plt.scatter(df_other_misaligned['data_size_bytes'], df_other_misaligned['algorithm_bandwith_GBytes_s'], 
                alpha=0.6, s=15, c='b', label='Other (Misaligned)')
    plt.xscale('log')
    plt.xlabel('Communication Data Size (Bytes) [Log Scale]')
    plt.ylabel('Algorithm Bandwidth (GB/s)')
    plt.title('HCCL Communication Bandwidth vs Data Size')
    plt.axvline(x=mb_100, color='green', linestyle='--', alpha=0.7, label='100MB')
    plt.axvline(x=mb_200, color='orange', linestyle='--', alpha=0.7, label='200MB')
    plt.axvline(x=mb_10, color='purple', linestyle='--', alpha=0.7, label='10MB')
    plt.axvline(x=GB_1, color='brown', linestyle='--', alpha=0.7, label='1GB')
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig('hccl_all2all_bandwidth_plot_3.png', dpi=300)

    print(f"成功绘制图表，共处理数据点: {len(df)} 个")

except FileNotFoundError:
    print(f"错误: 找不到文件 {file_path}")
except Exception as e:
    print(f"发生错误: {e}")