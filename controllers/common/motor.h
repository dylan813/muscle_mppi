#pragma once

// External motor between every controller variant and the robot: the driver's
// torque limit and velocity feedback (MotorParams, task_config.h).
//
// Per joint, the controller supplies its torque without the driver's velocity
// feedback (τ_other) at the velocity q̇ₖ a physics step starts from, that
// feedback's gain kd (PD's kd, the muscle's driver kd), and its own damping
// there, c: the part of τ_other that depends on velocity is −c·q̇ₖ (the
// muscles' force-velocity damping, which changes every step; none for PD).
// The motor commands τ_cmd = clamp(τ_other − kd·q̇), the driver's torque
// limit. Its velocity feedback, the driver's and the controller's own, has
// gain g = kd + c:
//
//   Explicit  ctrl = clamp(τ_other − kd·q̇ₖ)
//   Implicit  ctrl = clamp(τ_other − kd·q̇ₖ) + g·q̇ₖ, with g added to the joint
//             damping MuJoCo integrates implicitly (implicit_damping()), so
//             the torque applied is ctrl − g·q̇ₖ₊₁ (applied()). Unsaturated,
//             that is τ_other with its velocity part −c·q̇ taken at q̇ₖ₊₁
//             instead of q̇ₖ, minus kd·q̇ₖ₊₁; saturated, the + g·q̇ₖ offset
//             keeps it at the limit to first order. c changes every step, so
//             the joint damping must be set every step too.
//
// ctrl can leave the torque limits under Implicit, so the model's own
// ctrlrange clamp must be off while the motor drives it.

#include <algorithm>

#include "task_config.h"

// Controller damping c of a controller without any of its own (PD).
inline constexpr double kNoControllerDamping[NUM_JOINTS] = {};

class Motor {
public:
    // kd: velocity-feedback gain per joint. lo, hi: torque limits per joint.
    void init(const MotorParams& p, const double kd[NUM_JOINTS],
              const double lo[NUM_JOINTS], const double hi[NUM_JOINTS])
    {
        damping_ = p.damping;
        std::copy(kd, kd + NUM_JOINTS, kd_);
        std::copy(lo, lo + NUM_JOINTS, lo_);
        std::copy(hi, hi + NUM_JOINTS, hi_);
    }

    // Joint damping MuJoCo must integrate on top of the physical damping, for
    // a step whose controller damping is c (see command()).
    double implicit_damping(int j, double c = 0.0) const
    {
        return damping_ == MotorDamping::Implicit ? kd_[j] + c : 0.0;
    }

    // ctrl for one physics step, from the joint velocity dq at its start and
    // the controller's damping c there. tau_cmd: the command before the torque
    // limit (for logging).
    void command(const double tau_other[NUM_JOINTS], const double c[NUM_JOINTS], const double dq[NUM_JOINTS],
                 double ctrl[NUM_JOINTS], double tau_cmd[NUM_JOINTS]) const
    {
        for (int j = 0; j < NUM_JOINTS; ++j) {
            tau_cmd[j] = tau_other[j] - kd_[j] * dq[j];
            const double limited = std::clamp(tau_cmd[j], lo_[j], hi_[j]);
            ctrl[j] = damping_ == MotorDamping::Implicit ? limited + (kd_[j] + c[j]) * dq[j] : limited;
        }
    }

    // A controller without damping of its own (PD).
    void command(const double tau_other[NUM_JOINTS], const double dq[NUM_JOINTS],
                 double ctrl[NUM_JOINTS], double tau_cmd[NUM_JOINTS]) const
    {
        command(tau_other, kNoControllerDamping, dq, ctrl, tau_cmd);
    }

    // Torque applied over a step, from its ctrl, the controller damping c it
    // was commanded with, and the joint velocity dq_after at its end.
    void applied(const double ctrl[NUM_JOINTS], const double c[NUM_JOINTS], const double dq_after[NUM_JOINTS],
                 double tau[NUM_JOINTS]) const
    {
        for (int j = 0; j < NUM_JOINTS; ++j)
            tau[j] = ctrl[j] - implicit_damping(j, c[j]) * dq_after[j];
    }

    // A controller without damping of its own (PD).
    void applied(const double ctrl[NUM_JOINTS], const double dq_after[NUM_JOINTS], double tau[NUM_JOINTS]) const
    {
        applied(ctrl, kNoControllerDamping, dq_after, tau);
    }

private:
    MotorDamping damping_ = MotorDamping::Explicit;
    double       kd_[NUM_JOINTS] = {};
    double       lo_[NUM_JOINTS] = {};
    double       hi_[NUM_JOINTS] = {};
};
