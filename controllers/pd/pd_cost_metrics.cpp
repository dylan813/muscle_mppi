// MPPI's cost at saved solves, for the landscape toolbox
// (Toolbox-Cost-Analysis): the cost of any knot values, each turned into a
// plan as cubic sampling turns its knots into a sample, and rolled out from
// what one update() of a `pd_sync_sim_controller --contexts` run planned from. The PD
// mirror of ../muscle/cost_metrics.cpp, with the same protocol.
//
//   ./pd_cost_metrics <task> <yaml> <contexts prefix> <threads> --cost <activation|joint>
//
// <task> and <yaml> must be what the pd_sync_sim_controller run used: the cost weights,
// PD gains and gait the contexts were saved under (control/context_files_pd.h).
// --cost is the cost scored, the run's or the other one: each row's gait
// references are rebuilt for it from the row's gait step (fill_gait_refs()).
// <threads>: the OpenMP threads the rollouts run on. The controller is built,
// and the run's contexts loaded, once.
//
// Speaks binary over stdin/stdout, in this machine's byte order. Everything
// the controller prints goes to stderr instead. Each request starts with an
// int32 Request:
//   End     (also the end of stdin)
//   Select  int32 row: score at that CSV row's solve from now on. Reply: int32
//           K = n_knots × NUM_JOINTS; K float64, the knot values of the plan
//           that row's update() chose (knots_from_plan()); float64, the --cost cost
//           of that plan itself, which pd_sync_sim_controller logged as the row's plan_cost
//           when --cost is the run's
//   Score   int32 n, then n × K float64 knot values, each [k * NUM_JOINTS + j].
//           Reply: n float64 costs, MPPILocomotionPD::score_plans() of each
//           plan_from_knots(), at the selected row. Needs a Select first.
//   ScoreTerms  as Score. Reply: int32 T, then per plan T + 2 float64: the cost
//           (as Score), valid (1; 0 when the rollout went non-finite and the cost
//           is MPPI's 1e6), and the T cost terms of the --cost type, in
//           cost_term_names() order (control/mppi_locomotion_pd.h):
//             activation   pos, orientation, vel, ang_vel, activation
//             joint        pos, orientation, vel, ang_vel, joint, joint_vel, torque

#include <cstdint>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <omp.h>
#include <unistd.h>

#include "control/context_files_pd.h"
#include "control/mppi_locomotion_pd.h"

using namespace pd;

enum class Request : int32_t { End = 0, Select = 1, Score = 2, ScoreTerms = 3 };

// One plan's ScoreTerms reply: cost, valid, then cost type `type`'s terms.
static std::vector<double> terms_reply(CostType type, const RolloutCostPD& r)
{
    std::vector<double> reply = {r.total, r.valid ? 1.0 : 0.0};
    for (double v : cost_term_values(type, r.terms)) reply.push_back(v);
    return reply;
}

// Read exactly n values of T from stdin; false at the end of stdin.
template <class T>
static bool read_values(T* values, size_t n)
{
    return std::fread(values, sizeof(T), n, stdin) == n;
}

// As read_values(), where the end of stdin would cut a request short.
template <class T>
static void read_request_values(T* values, size_t n)
{
    if (!read_values(values, n)) throw std::runtime_error("stdin ended inside a request");
}

template <class T>
static void write_values(std::FILE* out, const T* values, size_t n)
{
    if (std::fwrite(values, sizeof(T), n, out) != n) throw std::runtime_error("cannot write to stdout");
}

int main(int argc, char** argv)
{
    const std::optional<CostType> cost =
        argc == 7 && std::string(argv[5]) == "--cost" ? parse_cost_type(argv[6]) : std::nullopt;
    if (!cost) {
        std::fprintf(stderr, "usage: %s <task> <yaml> <contexts prefix> <threads> --cost <activation|joint>\n",
                     argv[0]);
        return 2;
    }
    const std::string task_name = argv[1], yaml = argv[2], prefix = argv[3];
    const int threads = std::stoi(argv[4]);

    // The replies keep the real stdout; the controller's own prints go to stderr.
    std::FILE* out = fdopen(dup(STDOUT_FILENO), "wb");
    dup2(STDERR_FILENO, STDOUT_FILENO);

    try {
        MPPILocomotionPD mppi(task_name, yaml, *cost);
        omp_set_num_threads(threads);
        const TaskConfig& task = mppi.task_ref();
        const int32_t n_values = task.n_knots * NUM_JOINTS;
        const int     stride   = task.horizon * NUM_JOINTS;
        const ContextReaderPD contexts(prefix, task.horizon);

        RolloutContextPD context;
        bool selected = false;
        std::vector<double> chosen, chosen_knots(n_values), knots, plans, reply;
        std::vector<RolloutCostPD> results;

        int32_t request = 0;
        while (read_values(&request, 1)) {
            switch (static_cast<Request>(request)) {
            case Request::End:
                return 0;

            case Request::Select: {
                int32_t row = 0;
                read_request_values(&row, 1);
                context  = contexts.read(row, chosen);
                mppi.fill_gait_refs(context);
                selected = true;

                mppi.knots_from_plan(chosen.data(), chosen_knots.data());
                RolloutCostPD chosen_cost;
                mppi.score_plans(context, chosen.data(), 1, &chosen_cost);

                write_values(out, &n_values, 1);
                write_values(out, chosen_knots.data(), chosen_knots.size());
                write_values(out, &chosen_cost.total, 1);
                std::fflush(out);
                break;
            }

            case Request::Score:
            case Request::ScoreTerms: {
                if (!selected) throw std::runtime_error("Score before any Select");
                int32_t n = 0;
                read_request_values(&n, 1);
                if (n < 0) throw std::runtime_error("negative request size " + std::to_string(n));

                knots.resize(static_cast<size_t>(n) * n_values);
                read_request_values(knots.data(), knots.size());

                plans.resize(static_cast<size_t>(n) * stride);
                for (int i = 0; i < n; ++i)
                    mppi.plan_from_knots(&knots[static_cast<size_t>(i) * n_values], &plans[static_cast<size_t>(i) * stride]);

                results.resize(n);
                mppi.score_plans(context, plans.data(), n, results.data());

                reply.clear();
                if (static_cast<Request>(request) == Request::Score) {
                    for (const RolloutCostPD& r : results) reply.push_back(r.total);
                } else {
                    const int32_t n_terms = static_cast<int32_t>(cost_term_names(*cost).size());
                    write_values(out, &n_terms, 1);
                    for (const RolloutCostPD& r : results) {
                        const std::vector<double> row = terms_reply(*cost, r);
                        reply.insert(reply.end(), row.begin(), row.end());
                    }
                }
                write_values(out, reply.data(), reply.size());
                std::fflush(out);
                break;
            }

            default:
                throw std::runtime_error("unknown request " + std::to_string(request));
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "pd_cost_metrics: %s\n", e.what());
        return 1;
    }
    return 0;
}
