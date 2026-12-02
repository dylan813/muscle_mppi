#pragma once

// MPPI's own samples of each update, one row per update, as float64 .npy files:
// sync_sim_controller / pd_sync_sim_controller --samples write them from the controller's
// record_samples() record, to check the landscape scorer against what MPPI did.
//
//   <prefix>_center.npy  (N, n_knots, V)             knot values the samples were drawn around
//   <prefix>_noise.npy   (N, n_samples, n_knots, V)  noise added at each knot, in control units
//   <prefix>_costs.npy   (N, n_samples)              MPPI's cost of each sample
//
// V: values per knot step (NUM_MUSCLES or NUM_JOINTS).

#include <string>
#include <vector>

#include "npy_writer.h"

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
