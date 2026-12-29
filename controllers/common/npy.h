#pragma once

// NumPy .npy files (format version 1.0, numpy.lib.format): writing them one
// row at a time (NpyWriter), reading them whole (read_npy()), and the --samples
// files built on them (SampleWriter).

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// ============================================================================
// Writing
// ============================================================================

// How NpyWriter stores each value: float32 halves the file; float64 keeps
// the doubles exactly (e.g. a solve's context, which a rollout must reproduce).
enum class NpyDtype { Float32, Float64 };

// Writes a NumPy .npy file (format version 1.0, numpy.lib.format) of float32
// or float64 rows, one append() at a time, for np.load() in learning/. File
// shape is (rows, *row_shape): row_shape {40, 24} gives (N, 40, 24).
//
// The header is fixed-length and rewritten after every row, with the row
// written first. A run killed mid-episode therefore leaves a file whose header
// counts at most the rows on disk, which np.load reads (it ignores any extra
// trailing row).
class NpyWriter {
public:
    // Creates path, replacing any file there. Throws if it can't be opened.
    NpyWriter(const std::string& path, std::vector<int> row_shape, NpyDtype dtype = NpyDtype::Float32)
        : path_(path), row_shape_(std::move(row_shape)), dtype_(dtype)
    {
        for (int d : row_shape_) row_size_ *= static_cast<size_t>(d);

        // Room for the widest possible row count, padded so the data starts
        // on a 64-byte boundary, as the format asks.
        const size_t needed = kPreamble + header_dict(LLONG_MAX).size() + 1;   // + closing '\n'
        header_size_ = (needed + 63) / 64 * 64;

        out_.open(path_, std::ios::binary | std::ios::trunc);
        if (!out_) throw std::runtime_error("NpyWriter: cannot open " + path_);
        write_header();
    }

    // Append one row of row_size() values, stored as the writer's dtype.
    void append(const double* row)
    {
        out_.seekp(0, std::ios::end);
        if (dtype_ == NpyDtype::Float64) {
            out_.write(reinterpret_cast<const char*>(row), row_size_ * sizeof(double));
        } else {
            buf_.resize(row_size_);
            for (size_t i = 0; i < row_size_; ++i) buf_[i] = static_cast<float>(row[i]);
            out_.write(reinterpret_cast<const char*>(buf_.data()), row_size_ * sizeof(float));
        }
        out_.flush();   // the row is on disk before the header counts it
        check_written();

        ++rows_;
        write_header();
    }

    size_t    row_size() const { return row_size_; }
    long long rows()     const { return rows_; }

private:
    static constexpr size_t kPreamble = 10;   // magic "\x93NUMPY" (6) + version (2) + header length (2)

    // The header's Python dict literal, as numpy writes it. Data is in this
    // machine's byte order, which descr records.
    std::string header_dict(long long rows) const
    {
        std::string shape = "(" + std::to_string(rows);
        if (row_shape_.empty()) shape += ",";
        for (int d : row_shape_) shape += ", " + std::to_string(d);
        shape += ")";

        const uint16_t probe = 1;
        const char order = *reinterpret_cast<const uint8_t*>(&probe) == 1 ? '<' : '>';
        const char* type = dtype_ == NpyDtype::Float64 ? "f8" : "f4";
        return std::string("{'descr': '") + order + type + "', 'fortran_order': False, 'shape': "
               + shape + ", }";
    }

    void write_header()
    {
        std::string header = header_dict(rows_);
        header.resize(header_size_ - kPreamble - 1, ' ');
        header += '\n';

        const auto len = static_cast<uint16_t>(header.size());   // stored little-endian
        const char preamble[kPreamble] = {'\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0,
                                          static_cast<char>(len & 0xff), static_cast<char>(len >> 8)};
        out_.seekp(0);
        out_.write(preamble, kPreamble);
        out_.write(header.data(), header.size());
        out_.flush();
        check_written();
    }

    void check_written()
    {
        if (!out_) throw std::runtime_error("NpyWriter: write failed: " + path_);
    }

    std::string        path_;
    std::vector<int>   row_shape_;
    NpyDtype           dtype_;
    size_t             row_size_    = 1;
    size_t             header_size_ = 0;   // preamble + header text: where the data starts
    long long          rows_        = 0;
    std::ofstream      out_;
    std::vector<float> buf_;
};

// ============================================================================
// Reading
// ============================================================================

struct NpyArray {
    std::vector<int>    shape;
    std::vector<double> values;   // C order: the last index varies fastest
};

// Reads a whole NumPy .npy file (format version 1.0, numpy.lib.format) of
// float64 values in C order and this machine's byte order: what NpyWriter
// writes with NpyDtype::Float64, and what np.save writes for a float64 array.
// Anything else throws rather than being misread.
inline NpyArray read_npy(const std::string& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("read_npy: cannot open " + path);

    char preamble[10] = {};   // magic "\x93NUMPY" (6) + version (2) + header length (2)
    in.read(preamble, sizeof(preamble));
    if (!in || std::memcmp(preamble, "\x93NUMPY\x01\x00", 8) != 0)
        throw std::runtime_error("read_npy: not a version 1.0 .npy file: " + path);
    const size_t length = static_cast<uint8_t>(preamble[8]) | (static_cast<uint8_t>(preamble[9]) << 8);
    std::string header(length, '\0');
    in.read(header.data(), static_cast<std::streamsize>(length));

    const uint16_t probe = 1;
    const char order = *reinterpret_cast<const uint8_t*>(&probe) == 1 ? '<' : '>';
    if (header.find(std::string("'descr': '") + order + "f8'") == std::string::npos)
        throw std::runtime_error("read_npy: not float64 in this machine's byte order: " + path);
    if (header.find("'fortran_order': False") == std::string::npos)
        throw std::runtime_error("read_npy: not in C order: " + path);

    // The shape tuple: "(1504, 40, 24)", or "(37,)" for one dimension.
    NpyArray array;
    const size_t open  = header.find('(', header.find("'shape':"));
    const size_t close = header.find(')', open);
    if (open == std::string::npos || close == std::string::npos)
        throw std::runtime_error("read_npy: no shape in the header: " + path);
    size_t count = 1;
    for (size_t at = open + 1; at < close;) {
        const size_t comma = std::min(header.find(',', at), close);
        const std::string item = header.substr(at, comma - at);
        if (item.find_first_not_of(' ') != std::string::npos) {
            array.shape.push_back(std::stoi(item));
            count *= static_cast<size_t>(array.shape.back());
        }
        at = comma + 1;
    }

    array.values.resize(count);
    in.read(reinterpret_cast<char*>(array.values.data()), static_cast<std::streamsize>(count * sizeof(double)));
    if (static_cast<size_t>(in.gcount()) != count * sizeof(double))
        throw std::runtime_error("read_npy: fewer values than the shape declares: " + path);
    return array;
}

// ============================================================================
// MPPI's samples (--samples)
// ============================================================================

// MPPI's own samples of each update, one row per update, as float64 .npy files:
// sync_sim_controller / pd_sync_sim_controller --samples write them from the controller's
// record_samples() record, to check the landscape scorer against what MPPI did.
//
//   <prefix>_center.npy  (N, n_knots, V)             knot values the samples were drawn around
//   <prefix>_noise.npy   (N, n_samples, n_knots, V)  noise added at each knot, in control units
//   <prefix>_costs.npy   (N, n_samples)              MPPI's cost of each sample
//
// V: values per knot step (NUM_MUSCLES or NUM_JOINTS).
class SampleWriter {
public:
    SampleWriter(const std::string& prefix, int n_samples, int n_knots, int values)
        : center_(prefix + "_center.npy", {n_knots, values}, NpyDtype::Float64),
          noise_(prefix + "_noise.npy", {n_samples, n_knots, values}, NpyDtype::Float64),
          costs_(prefix + "_costs.npy", {n_samples}, NpyDtype::Float64) {}

    static const std::vector<std::string>& suffixes()
    {
        static const std::vector<std::string> suffixes = {"_center.npy", "_noise.npy", "_costs.npy"};
        return suffixes;
    }

    void append(const double* center, const double* noise, const double* costs)
    {
        center_.append(center);
        noise_.append(noise);
        costs_.append(costs);
    }

private:
    NpyWriter center_, noise_, costs_;
};
