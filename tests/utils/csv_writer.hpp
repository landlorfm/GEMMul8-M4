// // #pragma once

// // #include <fstream>
// // #include <string>
// // #include <vector>
// // #include <filesystem>
// // #include <stdexcept>

// // // ------------------------------------------------------------
// // // CSV Writer for benchmark results
// // //
// // // Features
// // //   - automatic directory creation
// // //   - immediate flush after each row
// // //   - simple vector<string> interface
// // //
// // // Example:
// // //
// // //   CSVWriter csv("results/backend.csv");
// // //
// // //   csv.write_header({
// // //       "backend","size","time","gflops"
// // //   });
// // //
// // //   csv.write_row({
// // //       "SME","1024","0.0123","178.2"
// // //   });
// // //
// // // ------------------------------------------------------------

// // class CSVWriter
// // {
// // public:

// //     explicit CSVWriter(const std::string& path)
// //     {
// //         std::filesystem::path p(path);

// //         if (p.has_parent_path())
// //         {
// //             std::filesystem::create_directories(p.parent_path());
// //         }

// //         file_.open(path);

// //         if (!file_.is_open())
// //         {
// //             throw std::runtime_error(
// //                 "CSVWriter: cannot open file " + path);
// //         }
// //     }

// //     ~CSVWriter()
// //     {
// //         if (file_.is_open())
// //             file_.close();
// //     }

// //     // write header row
// //     void write_header(const std::vector<std::string>& cols)
// //     {
// //         write_line(cols);
// //     }

// //     // write data row
// //     void write_row(const std::vector<std::string>& values)
// //     {
// //         write_line(values);
// //     }


// // // private:
// // //     std::ofstream file_;

// // //     void write_line(const std::vector<std::string>& fields)
// // //     {
// // //         const size_t n = fields.size();
// // //         // 定义每一列的宽度，可以根据你的数据长度调整
// // //         const int col_width = 12; 

// // //         for (size_t i = 0; i < n; ++i)
// // //         {
// // //             // 1. 写入文件 (保持 CSV 标准格式，不加空格)
// // //             file_ << fields[i];
// // //             if (i + 1 < n)
// // //                 file_ << ",";

// // //             // 2. 同步输出到命令行 (使用 setw 保证对齐)
// // //             // std::left 表示左对齐
// // //             std::cout << std::left << std::setw(col_width) << fields[i];
            
// // //             if (i + 1 < n)
// // //                 std::cout << " | ";
// // //         }

// // //         file_ << "\n";
// // //         std::cout << std::endl;

// // //         file_.flush();
// // //     }



// // private:
// //     std::ofstream file_;

// //     void write_line(const std::vector<std::string>& fields)
// //     {
// //         const size_t n = fields.size();
// //         for (size_t i = 0; i <= n; ++i)
// //         {
// //             // 写入文件
// //             file_ << fields[i];
            
// //             // 同步输出到命令行 (使用制表符对齐，看起来更舒服)
// //             std::cout << fields[i] << (i < n ? "\t| " : "");

// //             if (i + 1 < n)
// //                 file_ << ",";
// //         }

// //         file_ << "\n";
// //         std::cout << std::endl; // 命令行换行

// //         // // 确保数据立即写入磁盘，防止程序崩溃导致丢失数据
// //         file_.flush();
// //     }

// // };


// #pragma once
// #include <fstream>
// #include <string>
// #include <vector>
// #include <filesystem>
// #include <stdexcept>

// class CSVWriter
// {
// public:
//     explicit CSVWriter(const std::string& path)
//     {
//         std::filesystem::path p(path);
//         if (p.has_parent_path())
//             std::filesystem::create_directories(p.parent_path());

//         file_.open(path);
//         if (!file_.is_open())
//             throw std::runtime_error("CSVWriter: cannot open file " + path);
//     }

//     ~CSVWriter() { if (file_.is_open()) file_.close(); }

//     void write_header(const std::vector<std::string>& cols) { write_line(cols); }
//     void write_row   (const std::vector<std::string>& vals) { write_line(vals); }

// private:
//     std::ofstream file_;

//     void write_line(const std::vector<std::string>& fields)
//     {
//         const size_t n = fields.size();
//         for (size_t i = 0; i < n; ++i)          // 原来是 <= n，越界 UB
//         {
//             file_ << fields[i];
//             if (i + 1 < n) file_ << ',';
//         }
//         file_ << '\n';
//         file_.flush();
//         // 不再在此处写 stdout，避免与 main() 的输出交叉
//     }
// };

#pragma once
#include <sstream>
#include <unordered_map>
#include <fstream>
#include <string>
#include <vector>
#include <filesystem>
#include <stdexcept>

class CSVWriter
{
public:
    explicit CSVWriter(const std::string& path)
    {
        std::filesystem::path p(path);
        if (p.has_parent_path())
            std::filesystem::create_directories(p.parent_path());

        file_.open(path);
        if (!file_.is_open())
            throw std::runtime_error("CSVWriter: cannot open file " + path);
    }

    ~CSVWriter() { if (file_.is_open()) file_.close(); }

    // ========= 原接口（保留） =========
    void write_header(const std::vector<std::string>& cols)
    {
        header_ = cols;
        write_line(cols);
    }

    void write_row(const std::vector<std::string>& vals)
    {
        write_line(vals);
    }

    // ========= 新接口（核心） =========

    template<typename T>
    static std::string to_string(T v)
    {
        std::ostringstream oss;
        oss << v;
        return oss.str();
    }

    template<>
    static std::string to_string<double>(double v)
    {
        std::ostringstream oss;
        oss.setf(std::ios::scientific);
        oss.precision(6);
        oss << v;
        return oss.str();
    }

    void write_row_kv(const std::vector<std::pair<std::string, std::string>>& kvs)
    {
        if (header_.empty())
        {
            // 自动生成 header（第一次调用）
            for (auto& kv : kvs)
                header_.push_back(kv.first);

            write_line(header_);
        }

        std::vector<std::string> row(header_.size(), "");

        for (auto& kv : kvs)
        {
            auto it = std::find(header_.begin(), header_.end(), kv.first);
            if (it != header_.end())
            {
                size_t idx = std::distance(header_.begin(), it);
                row[idx] = kv.second;
            }
        }

        write_line(row);
    }

private:
    std::ofstream file_;
    std::vector<std::string> header_;

    void write_line(const std::vector<std::string>& fields)
    {
        const size_t n = fields.size();
        for (size_t i = 0; i < n; ++i)
        {
            file_ << fields[i];
            if (i + 1 < n) file_ << ',';
        }
        file_ << '\n';
        file_.flush();
    }
};