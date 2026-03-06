#!/bin/bash
# probe_clang_sme.sh
# 在 Mac 上运行，探测 Apple clang 的 SME 属性支持
# 使用方法：bash probe_clang_sme.sh 2>&1 | tee sme_probe_result.txt

set -e
CXX=${CXX:-clang++}
FLAGS="-std=c++17 -march=armv9-a+sme"

echo "=== Apple clang 版本 ==="
$CXX --version
echo ""

echo "=== SDK 路径 ==="
xcrun --show-sdk-path
echo ""

echo "=== arm_sme.h 路径 ==="
SME_H=$(find "$(xcrun --show-sdk-path)" -name "arm_sme.h" 2>/dev/null | head -1)
echo "$SME_H"
echo ""

echo "=== arm_sme.h 中与属性相关的宏/定义 ==="
if [ -n "$SME_H" ]; then
    grep -iE "streaming|new_za|arm_za|attribute|pragma" "$SME_H" | grep -v "^//" | head -30
fi
echo ""

echo "=== __ARM_FEATURE_SME 宏测试 ==="
cat > /tmp/sme_macro.cpp << 'EOF'
#include <cstdio>
int main() {
#ifdef __ARM_FEATURE_SME
    printf("__ARM_FEATURE_SME defined\n");
#else
    printf("__ARM_FEATURE_SME NOT defined\n");
#endif
#ifdef __ARM_FEATURE_STREAMING
    printf("__ARM_FEATURE_STREAMING defined\n");
#endif
    return 0;
}
EOF
$CXX $FLAGS /tmp/sme_macro.cpp -o /tmp/sme_macro 2>&1
[ -f /tmp/sme_macro ] && /tmp/sme_macro
echo ""

echo "=== 属性语法测试 ==="
# 辅助函数：测试一段代码是否编译成功
test_compile() {
    local desc="$1"
    local code="$2"
    echo "$code" > /tmp/sme_attr_test.cpp
    local result
    result=$($CXX $FLAGS /tmp/sme_attr_test.cpp -o /tmp/sme_attr_test 2>&1)
    local rc=$?
    if [ $rc -eq 0 ] && ! echo "$result" | grep -q "error\|ignored\|unknown"; then
        echo "  PASS: $desc"
    else
        echo "  FAIL: $desc"
        echo "$result" | grep -E "error|warning.*unknown|warning.*ignored" | head -3 | sed 's/^/    /'
    fi
}

test_compile '[[arm::streaming]]' '
#include <arm_sme.h>
[[arm::streaming]] void f() {}
int main() { return 0; }
'

test_compile '[[arm::new_za]]' '
#include <arm_sme.h>
[[arm::new_za]] void f() {}
int main() { return 0; }
'

test_compile '[[arm::streaming]] + [[arm::new_za]] together' '
#include <arm_sme.h>
[[arm::streaming, arm::new_za]] void f() { svzero_za(); }
int main() { return 0; }
'

test_compile '__attribute__((arm_streaming))' '
#include <arm_sme.h>
__attribute__((arm_streaming)) void f() {}
int main() { return 0; }
'

test_compile '__attribute__((arm_new_za))' '
#include <arm_sme.h>
__attribute__((arm_new_za)) void f() {}
int main() { return 0; }
'

test_compile 'Inline asm smstart sm / smstop sm' '
void f() {
    asm volatile("smstart sm" ::: "memory");
    asm volatile("smstop  sm" ::: "memory");
}
int main() { return 0; }
'

test_compile 'RDSVL inline asm' '
#include <cstdint>
uint64_t get_svl() {
    uint64_t v;
    asm volatile("rdsvl %0, #1" : "=r"(v));
    return v;
}
int main() { return 0; }
'

test_compile 'svmopa_za32_s8_m in [[arm::streaming, arm::new_za]]' '
#include <arm_sme.h>
[[arm::streaming, arm::new_za]]
void tile_kernel(const int8_t* a, const int8_t* b) {
    svbool_t pt = svptrue_b8();
    svzero_za();
    svint8_t va = svld1_s8(pt, a);
    svint8_t vb = svld1_s8(pt, b);
    svmopa_za32_s8_m(0, pt, pt, va, vb);
}
int main() { return 0; }
'

echo ""
echo "=== SMOPA 汇编直接测试（不用 intrinsics）==="
test_compile 'Raw SMOPA asm in smstart/smstop' '
#include <cstdint>
void sme_asm_test(const int8_t* a, const int8_t* b, int32_t* c) {
    asm volatile(
        "smstart sm\n"
        "smstart za\n"
        "zero  {za}\n"
        "ld1b  z0.b, p0/z, [%[a]]\n"
        "ld1b  z1.b, p0/z, [%[b]]\n"
        "smopa za0.s, p0/m, p0/m, z0.b, z1.b\n"
        "smstop za\n"
        "smstop sm\n"
        : : [a]"r"(a), [b]"r"(b), [c]"r"(c)
        : "memory", "z0", "z1", "p0"
    );
}
int main() { return 0; }
'