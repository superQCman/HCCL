import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import os

# --- 1. 数据读取 ---
file_path = r'./hccl_op_base_test_result.csv'
if not os.path.exists(file_path):
    file_path = 'hccl_op_base_test_result.csv'

try:
    df = pd.read_csv(file_path, on_bad_lines='skip')
    
    # 转换为数值
    df['data_size_bytes'] = pd.to_numeric(df['data_size_bytes'], errors='coerce')
    df['algorithm_bandwith_GBytes_s'] = pd.to_numeric(df['algorithm_bandwith_GBytes_s'], errors='coerce')
    
    # 删除 NaN
    df = df.dropna()
    
    # --- 2. 四层分离数据 ---
    mask_8x16kb = (df['data_size_bytes'] % (8 * 16 * 1024) == 0)
    
    df_8x16kb = df[mask_8x16kb]
    df_other = df[~mask_8x16kb]
    
    # 在 "other" 中进一步分离：能被 32KB 整除 vs 不能被 32KB 整除
    mask_32kb_aligned = (df_other['data_size_bytes'] % (32 * 1024) == 0)
    
    df_other_32kb_aligned = df_other[mask_32kb_aligned]
    df_other_misaligned = df_other[~mask_32kb_aligned]
    
    # 将不对齐数据按 200MB 分界点再拆分
    threshold_200mb = 200 * 1024 * 1024  # 200MB in bytes
    
    mask_below_200mb = (df_other_misaligned['data_size_bytes'] < threshold_200mb)
    df_misaligned_below_200mb = df_other_misaligned[mask_below_200mb]
    df_misaligned_above_200mb = df_other_misaligned[~mask_below_200mb]
    
    print(f"总数据点数: {len(df)}")
    print(f"8*16KB 倍数数据点: {len(df_8x16kb)}")
    print(f"其他数据 (能被 32KB 整除): {len(df_other_32kb_aligned)}")
    print(f"其他数据 (不能被 32KB 整除, < 200MB): {len(df_misaligned_below_200mb)}")
    print(f"其他数据 (不能被 32KB 整除, >= 200MB): {len(df_misaligned_above_200mb)}")
    print("="*60)
    
    # --- 3. 定义 Hockney 吞吐量模型 ---
    def hockney_throughput(S, alpha, beta):
        """
        Hockney 吞吐量模型
        S: 数据大小 (Bytes)
        alpha: 延迟相关参数 (s)
        beta: 带宽相关参数 (s/byte)
        返回: 吞吐量 (Bytes/s)
        """
        return S / (alpha + beta * S)
    
    # --- 4. 拟合函数 ---
    def fit_and_evaluate(S_data, T_data_GBps, label):
        """对给定数据进行拟合并评估"""
        if len(S_data) == 0:
            print(f"\n警告: {label} 没有数据点，跳过拟合")
            return None
            
        T_data_Bps = T_data_GBps * (1024**3)  # GB/s -> Bytes/s
        
        # 初始猜测
        p0 = [0.001, 1/123480309760]
        
        try:
            # 拟合
            popt, pcov = curve_fit(hockney_throughput, S_data, T_data_Bps, p0=p0, maxfev=10000)
            
            alpha_fit = popt[0]  # s
            beta_fit = popt[1]   # s/byte
            
            # 推导物理量
            bandwidth_fit_Bps = 1.0 / beta_fit
            bandwidth_fit_GBps = bandwidth_fit_Bps / (1024**3)
            latency_us = alpha_fit * 1e6
            
            # 计算预测值
            T_pred_Bps = hockney_throughput(S_data, alpha_fit, beta_fit)
            T_pred_GBps = T_pred_Bps / (1024**3)
            
            # 计算残差
            residuals = T_data_GBps - T_pred_GBps
            
            # 误差指标
            rmse = np.sqrt(np.mean(residuals**2))
            mae = np.mean(np.abs(residuals))
            
            # --- 新增：计算相对误差 (MAPE) ---
            # 避免除以0 (虽然吞吐量通常不为0，但为了健壮性)
            with np.errstate(divide='ignore', invalid='ignore'):
                mape = np.mean(np.abs(residuals / T_data_GBps)) * 100
            
            ss_res = np.sum(residuals**2)
            ss_tot = np.sum((T_data_GBps - np.mean(T_data_GBps))**2)
            r_squared = 1 - (ss_res / ss_tot)
            
            print(f"\n{'='*60}")
            print(f"{label} - 拟合结果:")
            print(f"{'='*60}")
            print(f"固定延迟 (latency): {latency_us:.2f} μs")
            print(f"渐近带宽 (bandwidth): {bandwidth_fit_GBps:.4f} GB/s")
            print(f"  alpha = {alpha_fit:.2e} s")
            print(f"  beta  = {beta_fit:.2e} s/byte")
            print(f"\n误差评估:")
            print(f"  RMSE: {rmse:.4f} GB/s")
            print(f"  MAE:  {mae:.4f} GB/s")
            print(f"  MAPE: {mape:.2f}%  <-- 平均相对误差") # 新增打印
            print(f"  R²:   {r_squared:.6f}")
            print("="*60)
            
            return {
                'alpha': alpha_fit,
                'beta': beta_fit,
                'latency_us': latency_us,
                'bandwidth_GBps': bandwidth_fit_GBps,
                'residuals': residuals,
                'rmse': rmse,
                'r_squared': r_squared
            }

        except Exception as e:
            print(f"\n错误: {label} 拟合失败 - {e}")
            return None
    
    # --- 5. 分别拟合四组数据 ---
    results_8x16kb = fit_and_evaluate(
        df_8x16kb['data_size_bytes'].values,
        df_8x16kb['algorithm_bandwith_GBytes_s'].values,
        "8*16KB 倍数数据"
    )
    
    results_32kb_aligned = fit_and_evaluate(
        df_other_32kb_aligned['data_size_bytes'].values,
        df_other_32kb_aligned['algorithm_bandwith_GBytes_s'].values,
        "其他数据 (能被 32KB 整除)"
    )
    
    results_misaligned_below_200mb = fit_and_evaluate(
        df_misaligned_below_200mb['data_size_bytes'].values,
        df_misaligned_below_200mb['algorithm_bandwith_GBytes_s'].values,
        "其他数据 (不能被 32KB 整除, < 200MB)"
    )
    
    results_misaligned_above_200mb = fit_and_evaluate(
        df_misaligned_above_200mb['data_size_bytes'].values,
        df_misaligned_above_200mb['algorithm_bandwith_GBytes_s'].values,
        "其他数据 (不能被 32KB 整除, >= 200MB)"
    )
    
    # --- 6. 绘图对比 (拆分为两张 2x2 的图) ---
    
    # ====== 图表 1: 对齐数据 (Aligned Data) ======
    fig1, axes1 = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1.1: 8*16KB 倍数数据 - 拟合曲线
    if results_8x16kb is not None:
        ax = axes1[0, 0]
        S_data = df_8x16kb['data_size_bytes'].values
        T_data = df_8x16kb['algorithm_bandwith_GBytes_s'].values
        ax.scatter(S_data / 1024**2, T_data, s=8, alpha=0.6, c='red', label='Measured')
        
        S_smooth = np.linspace(S_data.min(), S_data.max(), 200)
        T_smooth = hockney_throughput(S_smooth, results_8x16kb['alpha'], results_8x16kb['beta']) / (1024**3)
        ax.plot(S_smooth / 1024**2, T_smooth, 'b-', linewidth=2,
                 label=f"Fit: Lat={results_8x16kb['latency_us']:.1f}μs, BW={results_8x16kb['bandwidth_GBps']:.2f}GB/s")
        
        ax.set_xlabel('Data Size (MB)')
        ax.set_ylabel('Throughput (GB/s)')
        ax.set_title(f'8*16KB Multiples (R²={results_8x16kb["r_squared"]:.4f})')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 1.2: 8*16KB 倍数 - 残差
        ax = axes1[0, 1]
        ax.scatter(S_data / 1024**2, results_8x16kb['residuals'], s=8, alpha=0.6, c='red')
        ax.axhline(y=0, color='black', linestyle='--', linewidth=1)
        ax.set_xlabel('Data Size (MB)')
        ax.set_ylabel('Residual (GB/s)')
        ax.set_title(f'8*16KB Residuals (RMSE={results_8x16kb["rmse"]:.3f} GB/s)')
        ax.grid(True, alpha=0.3)
    
    # 1.3: 32KB 对齐数据 - 拟合曲线
    if results_32kb_aligned is not None:
        ax = axes1[1, 0]
        S_data = df_other_32kb_aligned['data_size_bytes'].values
        T_data = df_other_32kb_aligned['algorithm_bandwith_GBytes_s'].values
        ax.scatter(S_data / 1024**2, T_data, s=8, alpha=0.6, c='green', label='Measured')
        
        S_smooth = np.linspace(S_data.min(), S_data.max(), 200)
        T_smooth = hockney_throughput(S_smooth, results_32kb_aligned['alpha'], results_32kb_aligned['beta']) / (1024**3)
        ax.plot(S_smooth / 1024**2, T_smooth, 'r-', linewidth=2,
                 label=f"Fit: Lat={results_32kb_aligned['latency_us']:.1f}μs, BW={results_32kb_aligned['bandwidth_GBps']:.2f}GB/s")
        
        ax.set_xlabel('Data Size (MB)')
        ax.set_ylabel('Throughput (GB/s)')
        ax.set_title(f'Other (32KB Aligned) (R²={results_32kb_aligned["r_squared"]:.4f})')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 1.4: 32KB 对齐数据 - 残差
        ax = axes1[1, 1]
        ax.scatter(S_data / 1024**2, results_32kb_aligned['residuals'], s=8, alpha=0.6, c='green')
        ax.axhline(y=0, color='black', linestyle='--', linewidth=1)
        ax.set_xlabel('Data Size (MB)')
        ax.set_ylabel('Residual (GB/s)')
        ax.set_title(f'32KB Aligned Residuals (RMSE={results_32kb_aligned["rmse"]:.3f} GB/s)')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('hockney_fit_part1_aligned.png', dpi=200)
    print("\n✓ 图表1已保存为 hockney_fit_part1_aligned.png")


    # ====== 图表 2: 非对齐数据 (Misaligned Data) ======
    fig2, axes2 = plt.subplots(2, 2, figsize=(16, 12))

    # 2.1: 不对齐数据 (< 200MB) - 拟合曲线
    if results_misaligned_below_200mb is not None:
        ax = axes2[0, 0]
        S_data = df_misaligned_below_200mb['data_size_bytes'].values
        T_data = df_misaligned_below_200mb['algorithm_bandwith_GBytes_s'].values
        ax.scatter(S_data / 1024**2, T_data, s=8, alpha=0.6, c='blue', label='Measured')
        
        S_smooth = np.linspace(S_data.min(), S_data.max(), 200)
        T_smooth = hockney_throughput(S_smooth, results_misaligned_below_200mb['alpha'], results_misaligned_below_200mb['beta']) / (1024**3)
        ax.plot(S_smooth / 1024**2, T_smooth, 'r-', linewidth=2,
                 label=f"Fit: Lat={results_misaligned_below_200mb['latency_us']:.1f}μs, BW={results_misaligned_below_200mb['bandwidth_GBps']:.2f}GB/s")
        
        ax.axvline(x=200, color='orange', linestyle='--', alpha=0.7, label='200MB Threshold')
        ax.set_xlabel('Data Size (MB)')
        ax.set_ylabel('Throughput (GB/s)')
        ax.set_title(f'Misaligned (< 200MB) (R²={results_misaligned_below_200mb["r_squared"]:.4f})')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 2.2: 不对齐数据 (< 200MB) - 残差
        ax = axes2[0, 1]
        ax.scatter(S_data / 1024**2, results_misaligned_below_200mb['residuals'], s=8, alpha=0.6, c='blue')
        ax.axhline(y=0, color='black', linestyle='--', linewidth=1)
        ax.set_xlabel('Data Size (MB)')
        ax.set_ylabel('Residual (GB/s)')
        ax.set_title(f'Misaligned (< 200MB) Residuals (RMSE={results_misaligned_below_200mb["rmse"]:.3f} GB/s)')
        ax.grid(True, alpha=0.3)
    
    # 2.3: 不对齐数据 (>= 200MB) - 拟合曲线
    if results_misaligned_above_200mb is not None:
        ax = axes2[1, 0]
        S_data = df_misaligned_above_200mb['data_size_bytes'].values
        T_data = df_misaligned_above_200mb['algorithm_bandwith_GBytes_s'].values
        ax.scatter(S_data / 1024**2, T_data, s=8, alpha=0.6, c='purple', label='Measured')
        
        S_smooth = np.linspace(S_data.min(), S_data.max(), 200)
        T_smooth = hockney_throughput(S_smooth, results_misaligned_above_200mb['alpha'], results_misaligned_above_200mb['beta']) / (1024**3)
        ax.plot(S_smooth / 1024**2, T_smooth, 'r-', linewidth=2,
                 label=f"Fit: Lat={results_misaligned_above_200mb['latency_us']:.1f}μs, BW={results_misaligned_above_200mb['bandwidth_GBps']:.2f}GB/s")
        
        ax.axvline(x=200, color='orange', linestyle='--', alpha=0.7, label='200MB Threshold')
        ax.set_xlabel('Data Size (MB)')
        ax.set_ylabel('Throughput (GB/s)')
        ax.set_title(f'Misaligned (>= 200MB) (R²={results_misaligned_above_200mb["r_squared"]:.4f})')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 2.4: 不对齐数据 (>= 200MB) - 残差
        ax = axes2[1, 1]
        ax.scatter(S_data / 1024**2, results_misaligned_above_200mb['residuals'], s=8, alpha=0.6, c='purple')
        ax.axhline(y=0, color='black', linestyle='--', linewidth=1)
        ax.set_xlabel('Data Size (MB)')
        ax.set_ylabel('Residual (GB/s)')
        ax.set_title(f'Misaligned (>= 200MB) Residuals (RMSE={results_misaligned_above_200mb["rmse"]:.3f} GB/s)')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('hockney_fit_part2_misaligned.png', dpi=200)
    print("\n✓ 图表2已保存为 hockney_fit_part2_misaligned.png")

except Exception as e:
    print(f"发生错误: {e}")
    import traceback
    traceback.print_exc()