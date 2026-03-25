#!/bin/bash
# =============================================================================
# run_benchmark.sh - 一键运行SME GEMM基准测试和分析
# =============================================================================

set -e  # 遇到错误立即退出

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 打印带颜色的消息
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 显示使用说明
show_usage() {
    cat << EOF
使用方法: $0 [选项]

选项:
    -q, --quick         快速测试（小矩阵）
    -f, --full          完整测试（所有矩阵大小）
    -c, --custom SIZE   自定义矩阵大小（逗号分隔，如：256,512,1024）
    -i, --iterations N  测试迭代次数（默认：10）
    -w, --warmup N      预热次数（默认：3）
    -o, --output FILE   输出CSV文件名（默认：gemm_benchmark.csv）
    -p, --peak GFLOPS   理论峰值性能（用于效率计算，默认：48.0）
    -n, --no-analyze    不运行分析脚本
    -h, --help          显示此帮助信息

示例:
    $0 -q                        # 快速测试
    $0 -f                        # 完整测试
    $0 -c "512,1024" -i 20       # 自定义矩阵大小，20次迭代
    $0 -f -p 96.0                # 完整测试，理论峰值96 GFLOPS

EOF
}

# 默认参数
TEST_MODE="default"
MATRIX_SIZES="64,128,256,512,1024,2048"
ITERATIONS=10
WARMUP=3
OUTPUT_CSV="gemm_benchmark.csv"
THEORETICAL_PEAK=48.0
RUN_ANALYSIS=true

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        -q|--quick)
            TEST_MODE="quick"
            MATRIX_SIZES="64,128,256"
            ITERATIONS=5
            shift
            ;;
        -f|--full)
            TEST_MODE="full"
            MATRIX_SIZES="64,128,256,512,1024,2048"
            shift
            ;;
        -c|--custom)
            MATRIX_SIZES="$2"
            shift 2
            ;;
        -i|--iterations)
            ITERATIONS="$2"
            shift 2
            ;;
        -w|--warmup)
            WARMUP="$2"
            shift 2
            ;;
        -o|--output)
            OUTPUT_CSV="$2"
            shift 2
            ;;
        -p|--peak)
            THEORETICAL_PEAK="$2"
            shift 2
            ;;
        -n|--no-analyze)
            RUN_ANALYSIS=false
            shift
            ;;
        -h|--help)
            show_usage
            exit 0
            ;;
        *)
            print_error "未知选项: $1"
            show_usage
            exit 1
            ;;
    esac
done

# 打印banner
echo ""
echo "═══════════════════════════════════════════════════════════════════════════"
echo "                    SME GEMM 性能基准测试套件"
echo "═══════════════════════════════════════════════════════════════════════════"
echo ""

# 步骤1: 检查编译器和依赖
print_info "步骤 1/5: 检查编译环境..."

if ! command -v clang++ &> /dev/null; then
    print_error "未找到 clang++ 编译器"
    exit 1
fi

CLANG_VERSION=$(clang++ --version | head -n1)
print_success "编译器: $CLANG_VERSION"

# 检查CPU支持
if [ -f /proc/cpuinfo ]; then
    if grep -q "sme" /proc/cpuinfo; then
        print_success "CPU支持SME指令集"
    else
        print_warning "CPU可能不支持SME指令集，测试可能失败"
    fi
fi

# 步骤2: 编译基准测试程序
print_info "步骤 2/5: 编译基准测试程序..."

if [ -f "Makefile" ]; then
    make clean > /dev/null 2>&1 || true
    if make all; then
        print_success "编译成功"
    else
        print_error "编译失败"
        exit 1
    fi
else
    print_warning "未找到Makefile，尝试直接编译..."
    clang++ -std=c++17  -march=armv9-a+sme \
        benchmark_gemm_os2.cpp \
        ../src/cpu/cpu_gemm_os2_final.cpp \
        ../src/backend/gemm_neon_int8.cpp \
        ../src/cpu/cpu_dgemm_baseline.cpp \
        ../src/cpu/cpu_scaling_fast.cpp \
        ../src/cpu/cpu_scaling_accu.cpp \
        ../src/cpu/cpu_conv32i_2_8i.cpp \
        ../src/cpu/cpu_inverse_scaling.cpp \
        ../src/sme/sme_kernel.s \
        -framework Accelerate -I. -I../common -I../../include \
        -o benchmark_gemm
    
    if [ $? -eq 0 ]; then
        print_success "编译成功"
    else
        print_error "编译失败"
        exit 1
    fi
fi

# 步骤3: 运行基准测试
print_info "步骤 3/5: 运行基准测试..."
print_info "配置: 矩阵大小=$MATRIX_SIZES, 迭代=$ITERATIONS, 预热=$WARMUP"

START_TIME=$(date +%s)

./benchmark_gemm \
    --sizes "$MATRIX_SIZES" \
    --iterations "$ITERATIONS" \
    --warmup "$WARMUP" \
    --csv "$OUTPUT_CSV"

if [ $? -eq 0 ]; then
    END_TIME=$(date +%s)
    DURATION=$((END_TIME - START_TIME))
    print_success "基准测试完成 (耗时: ${DURATION}秒)"
    print_success "结果已保存到: $OUTPUT_CSV"
else
    print_error "基准测试失败"
    exit 1
fi

# 步骤4: 检查Python环境（如果需要分析）
if [ "$RUN_ANALYSIS" = true ]; then
    print_info "步骤 4/5: 检查Python环境..."
    
    if ! command -v python3 &> /dev/null; then
        print_error "未找到 python3"
        print_warning "跳过结果分析"
        RUN_ANALYSIS=false
    else
        PYTHON_VERSION=$(python3 --version)
        print_success "Python: $PYTHON_VERSION"
        
        # 检查必要的Python包
        MISSING_PACKAGES=()
        for package in pandas matplotlib numpy; do
            if ! python3 -c "import $package" 2>/dev/null; then
                MISSING_PACKAGES+=("$package")
            fi
        done
        
        if [ ${#MISSING_PACKAGES[@]} -gt 0 ]; then
            print_warning "缺少Python包: ${MISSING_PACKAGES[*]}"
            print_info "尝试安装: pip3 install ${MISSING_PACKAGES[*]}"
            
            if pip3 install ${MISSING_PACKAGES[*]}; then
                print_success "Python包安装成功"
            else
                print_warning "Python包安装失败，跳过结果分析"
                RUN_ANALYSIS=false
            fi
        else
            print_success "Python环境检查通过"
        fi
    fi
else
    print_info "步骤 4/5: 跳过Python环境检查（不运行分析）"
fi

# 步骤5: 分析结果
if [ "$RUN_ANALYSIS" = true ]; then
    print_info "步骤 5/5: 分析测试结果..."
    
    if [ -f "analyze_gemm_results.py" ]; then
        python3 analyze_gemm_results.py "$OUTPUT_CSV" \
            --theoretical-peak "$THEORETICAL_PEAK"
        
        if [ $? -eq 0 ]; then
            print_success "分析完成"
            print_info "查看结果:"
            print_info "  - 图表: analysis_output/performance_analysis.png"
            print_info "  - 报告: analysis_output/performance_report.txt"
        else
            print_warning "分析过程出现错误"
        fi
    else
        print_warning "未找到分析脚本: analyze_gemm_results.py"
    fi
else
    print_info "步骤 5/5: 跳过结果分析"
fi

# 完成
echo ""
echo "═══════════════════════════════════════════════════════════════════════════"
print_success "所有步骤完成!"
echo "═══════════════════════════════════════════════════════════════════════════"
echo ""

# 显示快速摘要
if [ -f "$OUTPUT_CSV" ]; then
    print_info "性能摘要:"
    
    # 使用简单的awk命令提取关键信息
    if command -v awk &> /dev/null; then
        echo ""
        echo "后端性能对比 (GFLOPS):"
        echo "────────────────────────"
        awk -F',' 'NR>1 {backend[$6]+=$14; count[$6]++; if($14>max[$6]) max[$6]=$14} 
                   END {for(b in backend) printf "  %-15s: 平均 %.2f, 最高 %.2f\n", b, backend[b]/count[b], max[b]}' \
            "$OUTPUT_CSV" | sort -k3 -rn
        echo ""
    fi
fi

print_info "完整结果: $OUTPUT_CSV"
if [ -d "analysis_output" ]; then
    print_info "分析输出: analysis_output/"
fi

echo ""