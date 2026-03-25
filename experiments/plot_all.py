import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["figure.figsize"] = (6,4)
plt.rcParams["font.size"] = 11

# ============================================================
# 1. 时间分解（核心图）
# ============================================================
def plot_time_breakdown(csv_file, size=4096, phi=0.5):
    df = pd.read_csv(csv_file)

    df = df[(df["m"]==size) & (df["phi"]==phi)]

    df = df.sort_values("moduli")

    s = df["moduli"]

    scaling = df["scaling_ms"]
    gemm    = df["gemm_ms"]
    conv    = df["conv_ms"]
    inv     = df["inv_ms"]

    plt.figure()

    plt.stackplot(
        s,
        scaling,
        gemm,
        conv,
        inv,
        labels=["Scaling", "GEMM", "Convert", "Inverse"]
    )

    plt.xlabel("Number of Moduli (s)")
    plt.ylabel("Time (ms)")
    plt.title(f"Time Breakdown (size={size})")

    plt.legend()
    plt.tight_layout()
    plt.savefig(f"time_breakdown_{size}.pdf")
    plt.close()


    
# 条状图，纵轴单位量为10%
# ============================================================
# 2. 时间占比分解（百分比堆叠条状图）
# ============================================================
def plot_time_percentage(csv_file, size=4096, phi=0.5):
    import pandas as pd
    import matplotlib.pyplot as plt
    import numpy as np

    df = pd.read_csv(csv_file)

    df = df[(df["m"]==size) & (df["phi"]==phi)]
    df = df.sort_values("moduli")

    s = df["moduli"].values
    n_bars = len(s)

    # 提取各阶段时间
    scaling = df["scaling_ms"].values
    gemm    = df["gemm_ms"].values
    conv    = df["conv_ms"].values
    inv     = df["inv_ms"].values

    # 计算百分比
    total = scaling + gemm + conv + inv
    scaling_pct = scaling / total * 100
    gemm_pct    = gemm / total * 100
    conv_pct    = conv / total * 100
    inv_pct     = inv / total * 100

    # 设置图形
    fig, ax = plt.subplots(figsize=(12, 7))

    # 柱状图宽度
    width = 0.6
    x = np.arange(n_bars)

    # 绘制堆叠柱状图（从下到上）
    p1 = ax.bar(x, scaling_pct, width, label="Scaling", alpha=0.9)
    p2 = ax.bar(x, gemm_pct, width, bottom=scaling_pct, label="GEMM", alpha=0.9)
    p3 = ax.bar(x, conv_pct, width, bottom=scaling_pct + gemm_pct, label="Convert", alpha=0.9)
    p4 = ax.bar(x, inv_pct, width, bottom=scaling_pct + gemm_pct + conv_pct, label="Inverse", alpha=0.9)

    # 设置X轴
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(val)) for val in s])
    ax.set_xlabel("Number of Moduli (s)", fontsize=12)

    # 设置Y轴：单位量为10%
    ax.set_ylabel("Percentage (%)", fontsize=12)
    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 10))  # 0, 10, 20, ..., 100

    # 标题和图例
    ax.set_title(f"Time Distribution by Stage (size={size}, φ={phi})", fontsize=14)
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1))

    # 添加水平网格线（每10%一条）
    ax.grid(True, axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)  # 网格线在柱状图下方

    plt.tight_layout()
    plt.savefig(f"time_percentage_v2_{size}.pdf", bbox_inches='tight')
    plt.close()
    print(f"Saved: time_percentage_v2_{size}.pdf")




# ============================================================
# 2. GFLOPS vs moduli
# ============================================================
def plot_perf_vs_moduli(csv_file, size=2048, phi=0.5):
    import pandas as pd
    import matplotlib.pyplot as plt

    df = pd.read_csv(csv_file)

    # 过滤数据（使用 m 列表示矩阵大小，phi 列表示参数）
    df = df[(df["m"] == size) & (df["phi"] == phi)]
    df = df.sort_values("moduli")

    plt.figure()

    if "fastmode" in df.columns:
        # 为两种模式定义不同的样式（线型 + 标记 + 颜色）
        styles = {
            "fast": {"linestyle": "-", "marker": "o", "color": "blue", "label": "Fast Mode"},
            "accu": {"linestyle": "--", "marker": "s", "color": "red", "label": "Accurate Mode"}
        }
        for mode, group in df.groupby("fastmode"):
            style = styles.get(mode, {"linestyle": "-", "marker": "o"})
            plt.plot(group["moduli"], group["GFLOPS"],
                     linestyle=style["linestyle"], marker=style["marker"],
                     color=style.get("color", None), label=style["label"])
        plt.legend()
    else:
        # 向后兼容：无 fastmode 列时仅绘制一条线
        plt.plot(df["moduli"], df["GFLOPS"], marker='o', linestyle='-', color='black')

    plt.xlabel("Number of Moduli (s)")
    plt.ylabel("GFLOPS")
    plt.title(f"Performance vs Moduli (size={size}, phi={phi})")

    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"perf_vs_moduli_{size}.pdf")
    plt.close()


def plot_hdw_perf_vs_moduli(csv_file, size=2048):
    import pandas as pd
    import matplotlib.pyplot as plt

    df = pd.read_csv(csv_file)
    df = df[(df["size"] == size)]
    df = df.sort_values("moduli")

    plt.figure()

    if "mode" in df.columns:
        # 为两种模式定义不同的样式（线型 + 标记）
        styles = {
            "fast": {"linestyle": "-", "marker": "o", "color": "blue", "label": "Fast Mode"},
            "accu": {"linestyle": "--", "marker": "s", "color": "red", "label": "Accurate Mode"}
        }
        for mode, group in df.groupby("mode"):
            style = styles.get(mode, {"linestyle": "-", "marker": "o"})
            plt.plot(group["moduli"], group["GFLOPS"],
                     linestyle=style["linestyle"], marker=style["marker"],
                     color=style.get("color", None), label=style["label"])
        plt.legend()
    else:
        # 向后兼容：无 fastmode 列时仅绘制一条线
        plt.plot(df["moduli"], df["GFLOPS"], marker='o', linestyle='-', color='black')

    plt.xlabel("Number of Moduli (s)")
    plt.ylabel("GFLOPS")
    plt.title(f"Hardware Performance vs Moduli (size={size})")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"hdw_perf_vs_moduli_{size}.pdf")
    plt.close()

# ============================================================
# 3. 精度曲线
# ============================================================
def plot_error_vs_moduli(csv_file, phi=0.5):
    import pandas as pd
    import matplotlib.pyplot as plt

    df = pd.read_csv(csv_file)

    sizes = [512, 1024, 2048, 4096]

    # 颜色映射（固定，保证论文一致）
    colors = {
        512:  "tab:blue",
        1024: "tab:orange",
        2048: "tab:green",
        4096: "tab:red"
    }

    plt.figure()

    for size in sizes:
        for mode in ["fast", "accu"]:
            sub = df[
                (df["m"] == size) &
                (df["phi"] == phi) &
                (df["fastmode"] == mode)
            ].sort_values("moduli")

            if sub.empty:
                continue

            linestyle = "-" if mode == "fast" else "--"

            plt.semilogy(
                sub["moduli"],
                sub["relerr_max"],
                marker='o',
                linestyle=linestyle,
                color=colors[size],
                label=f"{size} - {mode}"
            )

    # FP64 参考线
    plt.axhline(1e-15, linestyle=":", linewidth=1)

    plt.xlabel("Number of Moduli (s)")
    plt.ylabel("Max Relative Error")
    plt.title("Error Convergence Across Matrix Sizes")

    plt.legend(ncol=2, fontsize=9)
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)

    plt.tight_layout()
    plt.savefig("error_vs_moduli_multi_size.pdf")
    plt.close()


# ============================================================
# 4. 能效图（GFLOPS/W）
# ============================================================
def plot_energy(csv_file, phi=0.5):
    df = pd.read_csv(csv_file)

    df = df[df["phi"]==phi]
    df = df.sort_values("m")

    sizes = df["m"]

    plt.figure()

    plt.plot(sizes, df["GFLOPS_per_watt"], marker='o')

    plt.xlabel("Matrix Size")
    plt.ylabel("GFLOPS/W")
    plt.title("Energy Efficiency")

    plt.grid(True)
    plt.tight_layout()
    plt.savefig("energy_efficiency.pdf")
    plt.close()


# ============================================================
# 5. 吞吐 vs size
# ============================================================
def plot_perf_vs_size(csv_file, phi=0.5, moduli=16):
    df = pd.read_csv(csv_file)

    df = df[(df["phi"]==phi) & (df["moduli"]==moduli)]
    df = df.sort_values("m")

    plt.figure()

    plt.plot(df["m"], df["GFLOPS"], marker='o')

    plt.xlabel("Matrix Size")
    plt.ylabel("GFLOPS")
    plt.title(f"Performance vs Size (s={moduli})")

    plt.grid(True)
    plt.tight_layout()
    plt.savefig("perf_vs_size.pdf")
    plt.close()


def plot_vs_cblas(csv_file):
    df = pd.read_csv(csv_file)

    sizes = sorted(df["size"].unique())

    plt.figure()

    for method in ["CBLAS", "Ozaki_14", "Ozaki_16", "Ozaki_18"]:
        sub = df[df["method"] == method]
        sub = sub.sort_values("size")

        plt.plot(sub["size"], sub["GFLOPS"], marker='o', label=method)

    plt.xlabel("Matrix Size")
    plt.ylabel("GFLOPS")
    plt.title("Ozaki vs CBLAS Performance")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("vs_cblas.pdf")
    plt.close()




def plot_sme_kernel(csv_file, size=4096):
    import pandas as pd
    import matplotlib.pyplot as plt
    import numpy as np

    df = pd.read_csv(csv_file)

    # 过滤 size
    df = df[(df["Size"] == size)]
    
    # 确保有 Mode 和 Kernel 列
    if "Mode" not in df.columns or "Kernel" not in df.columns:
        print("CSV 缺少 Mode 或 Kernel 列")
        return
    
    # 获取所有唯一的 kernel
    kernels = df["Kernel"].unique()
    # 获取所有唯一的 mode (可能不止两种，但通常 Standard 和 Prepack)
    modes = df["Mode"].unique()
    # 如果 modes 不是恰好两个，可能需要调整，但这里假设是 Standard 和 Prepack
    # 为了通用，我们取 modes 中实际出现的
    
    # 构建数据字典：对于每个 kernel，记录每个 mode 的 GFLOPS
    data = {}
    for kernel in kernels:
        data[kernel] = {}
        for mode in modes:
            val = df[(df["Kernel"] == kernel) & (df["Mode"] == mode)]["GFLOPS"]
            if not val.empty:
                data[kernel][mode] = val.iloc[0]
            else:
                data[kernel][mode] = 0  # 或 np.nan
    
    # 设置条形位置
    x = np.arange(len(kernels))  # 每个 kernel 的中心位置
    width = 0.35  # 条形的宽度
    
    # 为每个 mode 生成位置偏移
    offsets = np.linspace(-width/2, width/2, len(modes))  # 如果需要并排，偏移量
    # 或者手动指定偏移量，例如 Standard 在左，Prepack 在右
    # 假设 modes 顺序可能是 ['Standard', 'Prepack']，我们可以这样：
    # 但为了通用，我们根据 modes 列表生成偏移量，使条形并排
    
    # 绘图
    fig, ax = plt.subplots()
    
    # 对于每个 mode，绘制一组条形
    for i, mode in enumerate(modes):
        # 提取该 mode 下每个 kernel 的值
        values = [data[kernel].get(mode, 0) for kernel in kernels]
        # 位置偏移：每个 kernel 位置加上偏移量
        pos = x + (i - (len(modes)-1)/2) * width
        ax.bar(pos, values, width, label=mode)
    
    ax.set_xlabel("Kernel")
    ax.set_ylabel("GFLOPS")
    ax.set_title(f"SME Kernel Comparison (size={size})")
    ax.set_xticks(x)
    ax.set_xticklabels(kernels, rotation=20)
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(f"sme_kernel_{size}.pdf")
    plt.close()




def plot_backend(csv_file, size=512):
    df = pd.read_csv(csv_file)

    df = df[df["size"] == size]

    labels = df["backend"]
    gflops = df["GFLOPS"]

    plt.figure()

    plt.bar(labels, gflops)

    plt.ylabel("GFLOPS")
    plt.title(f"Backend Comparison (size={size})")

    plt.tight_layout()
    plt.savefig(f"backend_{size}.pdf")
    plt.close()


# ============================================================
# main
# ============================================================
if __name__ == "__main__":
    profile_csv = "../build/results/oz2_profiling_20260320_172409.csv"
    watt_csv    = "../build/results/oz2_results_d_watt_sme_optimal.csv"

    # plot_time_breakdown(profile_csv, size=4096)
    #plot_time_percentage(profile_csv, size=4096)
    plot_time_percentage("../build/results/oz2_profiling_20260323_160121.csv", size=4096)
    #plot_perf_vs_moduli(profile_csv, size=2048)
    #plot_hdw_perf_vs_moduli("../build/results/paper_main.csv", size=2048)
    # plot_error_vs_moduli(profile_csv)
    #plot_perf_vs_size(profile_csv)

    # plot_energy(watt_csv)

    # plot_vs_cblas("../build/results/vs_cblas_20260320_133241.csv")
    #plot_sme_kernel("../build/results/sme_ablation_results.csv", size=4096)
    # plot_backend("../build/results/bench_gemm_backend_part2_20260320_131611.csv", size=512)

    print("All plots generated.")