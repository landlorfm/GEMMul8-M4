#!/usr/bin/env bash
# check_mac_env.sh —— 快速检查 macOS 高性能计算/开发环境
set -e

OK="\033[32m[OK]\033[0m"
MISS="\033[31m[MISS]\033[0m"

echo "========== 1. 编译器 =========="
if xcrun -f clang &>/dev/null; then
    echo -e "$OK clang  $(xcrun clang -dumpversion) 路径：$(xcrun -f clang)"
else
    echo -e "$MISS clang 未找到，请先安装 Xcode Command Line Tools"
fi

if xcrun -f clang++ &>/dev/null; then
    echo -e "$OK clang++ 路径：$(xcrun -f clang++)"
else
    echo -e "$MISS clang++ 未找到"
fi

echo
echo "========== 2. Accelerate 框架 =========="
# 编译一个 5 行的小程序验证 BLAS/LAPACK 链接
cat > /tmp/test_acc.c <<'EOF'
#include <Accelerate/Accelerate.h>
int main(){ int n=1; double a=1,x=1,y=1; cblas_daxpy(n,a,&x,1,&y,1); return 0; }
EOF
if xcrun clang -framework Accelerate /tmp/test_acc.c -o /tmp/test_acc &>/dev/null; then
    echo -e "$OK Accelerate 框架可用（BLAS/LAPACK/vDSP）"
else
    echo -e "$MISS Accelerate 链接失败"
fi
rm -f /tmp/test_acc.*

echo
echo "========== 3. Xcode 完整包 =========="
if xcode-select -p &>/dev/null && [ -d "/Applications/Xcode.app" ]; then
    echo -e "$OK Xcode.app 已安装"
    echo "   版本：$(plutil -extract CFBundleShortVersionString raw /Applications/Xcode.app/Contents/Info.plist 2>/dev/null || echo '未知')"
else
    echo -e "$MISS Xcode.app 未找到（如需 Metal 调试/GPU 捕获需完整 Xcode）"
fi

echo
echo "========== 4. 性能分析工具 =========="
# Instruments
if [ -d "/Applications/Xcode.app/Contents/Applications/Instruments.app" ]; then
    echo -e "$OK Instruments 可用"
else
    echo -e "$MISS Instruments 未找到"
fi

# powermetrics
if which powermetrics &>/dev/null; then
    echo -e "$OK powermetrics 可用"
else
    echo -e "$MISS powermetrics 未找到"
fi

# 系统自带 top/vm_stat
echo -e "$OK top 可用"
echo -e "$OK vm_stat 可用"

# htop（可选）
if which htop &>/dev/null; then
    echo -e "$OK htop 可用"
else
    echo -e "$MISS htop 未安装（brew install htop）"
fi

echo
echo "========== 5. Python & 科学栈 =========="
PY_OK=true
if ! which python3 &>/dev/null; then
    echo -e "$MISS python3 未找到"
    PY_OK=false
else
    echo -e "$OK python3  $(python3 --version)"
fi

check_py_pkg(){
    $PY_OK && python3 -c "import $1" 2>/dev/null && echo -e "$OK $1" || echo -e "$MISS $1"
}
check_py_pkg numpy
check_py_pkg matplotlib
# check_py_pkg pandas
# check_py_pkg seaborn

echo
echo "========== 汇总建议 =========="
echo "若出现 [MISS]，请按下列方式补齐："
cat <<'EOF'
1) 缺少 clang/clang++ / Accelerate
   xcode-select --install
2) 缺少完整 Xcode（含 Instruments、Metal 调试）
   App Store 搜索 Xcode 安装
3) 缺少 htop
   brew install htop
4) 缺少 Python 包
   python3 -m pip install -U numpy matplotlib pandas seaborn
EOF