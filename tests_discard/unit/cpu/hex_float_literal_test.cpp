#include <iostream>
#include <iomanip>
#include <bit>
#include <cstdint>

void analyze_hex_float(const char* literal, float value) {
    uint32_t bits = std::__bit_cast<uint32_t>(value);
    
    std::cout << "Literal: " << literal << "\n";
    std::cout << "Value:   " << std::setprecision(20) << value << "\n";
    std::cout << "Bits:    0x" << std::hex << std::setfill('0') << std::setw(8) << bits << std::dec << "\n";
    
    // 分解位模式
    uint32_t sign = (bits >> 31) & 0x1;
    uint32_t exponent = (bits >> 23) & 0xFF;
    uint32_t mantissa = bits & 0x7FFFFF;
    
    std::cout << "  Sign:     " << sign << "\n";
    std::cout << "  Exponent: " << exponent << " (biased), " << (int(exponent) - 127) << " (actual)\n";
    std::cout << "  Mantissa: 0x" << std::hex << mantissa << std::dec << " (" << mantissa << ")\n";
    
    // 重构值
    double reconstructed = (sign ? -1.0 : 1.0) * 
                          (1.0 + double(mantissa) / (1 << 23)) * 
                          std::pow(2.0, int(exponent) - 127);
    std::cout << "  Reconstructed: " << std::setprecision(20) << reconstructed << "\n";
    std::cout << "\n";
}

int main() {
    std::cout << std::fixed;
    
    std::cout << "=== Analyzing CUDA Hex Float Literal ===\n\n";
    
    // CUDA 原始: 0x1.0000060000000p-1F
    // 但 float 只有 23 位尾数，后面的 0 会被截断
    
    // 测试不同的解释
    float test1 = 0x1.000006p-1f;      // 6 in last position
    float test2 = 0x1.00000cp-1f;      // c = 12
    float test3 = 0x1.000060p-1f;      // 60 = 96
    
    analyze_hex_float("0x1.000006p-1f", test1);
    analyze_hex_float("0x1.00000cp-1f", test2);
    analyze_hex_float("0x1.000060p-1f", test3);
    
    // 精确值计算
    std::cout << "=== Manual Calculation ===\n";
    std::cout << "0x1.000006 = 1 + 0x6/0x1000000\n";
    std::cout << "           = 1 + " << (6.0 / 0x1000000) << "\n";
    std::cout << "           = " << std::setprecision(20) << (1.0 + 6.0 / 0x1000000) << "\n";
    std::cout << "Divided by 2: " << (1.0 + 6.0 / 0x1000000) / 2.0 << "\n\n";
    
    std::cout << "0x1.000060 = 1 + 0x60/0x1000000\n";
    std::cout << "           = 1 + " << (0x60 / double(0x1000000)) << "\n";
    std::cout << "           = " << std::setprecision(20) << (1.0 + 0x60 / double(0x1000000)) << "\n";
    std::cout << "Divided by 2: " << (1.0 + 0x60 / double(0x1000000)) / 2.0 << "\n\n";
    
    // 直接从 CUDA 代码字符串
    std::cout << "=== CUDA Original: 0x1.0000060000000p-1F ===\n";
    std::cout << "This has 13 hex digits after the point, but float only uses 6\n";
    std::cout << "The effective part is: 0x1.000006p-1f\n";
    
    return 0;
}