#pragma once

#include <cstdint>
#include <type_traits>
#include "ozaki_types.hpp"

/* 
 * 等价替换原仓库 template_type.hpp 文件， 暂时只保留 FP64 real 所需
 */

namespace oz2 {

//==============================
// Underlying scalar type
//==============================
template <typename T> struct underlying_type;

template <> struct underlying_type<double> {
    using type = double;
};

template <typename T>
using underlying_t = typename underlying_type<T>::type;

//==============================
// Same-size integer mapping
//==============================
template <typename T> struct samesize_int;

template <> struct samesize_int<double> {
    using type = int64_t;
};

template <typename T>
using int_t = typename samesize_int<T>::type;

//==============================
// Floating-point traits (FP64)
//==============================
template <typename T> struct fp;

template <>
struct fp<double> {
    static constexpr int32_t bias = 1023;
    static constexpr int32_t prec = 52;
    static constexpr int32_t bits = 64;
    static constexpr double th    = 0x1p+60;
};

//==============================
// Type constants
//==============================
template <typename T>
struct Tconst {
    static constexpr T zero() { return static_cast<T>(0); }
    static constexpr T one()  { return static_cast<T>(1); }
    static constexpr T mone() { return static_cast<T>(-1); }
};

template <>
struct Tconst<double2> {
    static constexpr double2 zero() { return {0.0, 0.0}; }
    static constexpr double2 one()  { return {1.0, 0.0}; }
    static constexpr double2 mone() { return {-1.0, 0.0}; }
};

//==============================
// Table type (FP64 only)
//==============================
namespace table {

template <typename T> struct tab_type;

template <>
struct tab_type<double> {
    using type = double2;
};

template <typename T>
using tab_t = typename tab_type<T>::type;

} // namespace table

} // namespace oz2
