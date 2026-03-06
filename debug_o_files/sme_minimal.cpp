#include <cstdio>
#include <cstdint>
#include <cstring>

// Apple Clang 17: __arm_locally_streaming不能在extern"C"或
// __attribute__((target))单独使用，需要正确放置

// 正确写法：属性紧贴函数声明，不加extern"C"
__arm_locally_streaming
__arm_new("za")
static void test_smstart_only() {
}

__arm_locally_streaming
__arm_new("za")
static void test_zero_za() {
    asm volatile("zero {za}" : : : "za");
}

__arm_locally_streaming
__arm_new("za")
static void test_ptrue() {
    asm volatile("ptrue p0.b" : : : "p0");
    asm volatile("ptrue p1.b" : : : "p1");
}

__arm_locally_streaming
__arm_new("za")
static void test_load() {
    alignas(16) int8_t buf[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
    asm volatile("ptrue p0.b" : : : "p0");
    asm volatile("ld1b {z0.b}, p0/z, [%0]" : : "r"(buf) : "z0");
}

__arm_locally_streaming
__arm_new("za")
static void test_smopa() {
    alignas(16) int8_t a[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
    alignas(16) int8_t b[16] = {2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2};
    asm volatile("ptrue p0.b" : : : "p0");
    asm volatile("ptrue p1.b" : : : "p1");
    asm volatile("zero {za}"  : : : "za");
    asm volatile("ld1b {z0.b}, p0/z, [%0]" : : "r"(a) : "z0");
    asm volatile("ld1b {z1.b}, p1/z, [%0]" : : "r"(b) : "z1");
    asm volatile("smopa za0.s, p0/m, p1/m, z0.b, z1.b" : : : "za");
}

__arm_locally_streaming
__arm_new("za")
static void test_store() {
    alignas(64) int32_t out[16] = {};
    asm volatile("ptrue p0.b" : : : "p0");
    asm volatile("zero {za}"  : : : "za");
    uint32_t row = 0;
    asm volatile(
        "mov w12, %w0\n"
        "st1w {za0h.s[w12, 0]}, p0, [%1]\n"
        : : "r"(row), "r"(out) : "w12", "memory");
}

int main() {
    printf("Test 1: smstart/smstop only... "); fflush(stdout);
    test_smstart_only();
    printf("OK\n");

    printf("Test 2: zero za... "); fflush(stdout);
    test_zero_za();
    printf("OK\n");

    printf("Test 3: ptrue... "); fflush(stdout);
    test_ptrue();
    printf("OK\n");

    printf("Test 4: load... "); fflush(stdout);
    test_load();
    printf("OK\n");

    printf("Test 5: smopa... "); fflush(stdout);
    test_smopa();
    printf("OK\n");

    printf("Test 6: store... "); fflush(stdout);
    test_store();
    printf("OK\n");

    printf("All done.\n");
    return 0;
}