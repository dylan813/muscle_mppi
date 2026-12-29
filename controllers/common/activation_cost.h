#pragma once

// The activation cost's gait term, shared by both variants so they score a
// state identically. It reads the state alone, never the actuators' commands:
// per joint, the activations that would carry the planned stance load at the
// state's joint angle and velocity (hill_invert_torque()), against the
// activation gait's.

#include <mujoco/mujoco.h>

#include "muscle.h"
#include "stance_load.h"

// mj_step() integrates qpos/qvel but leaves every derived quantity (geom_xpos,
// subtree_com, cvel, qfrc_bias, ...) at the PRE-step state. Recompute what the
// gait term reads for the new state — otherwise it would score the previous
// step while the base, orientation and joint terms (read straight from
// qpos/qvel) score this one:
//   mj_kinematics + mj_comPos   geom_xpos, subtree_com (foot points, Jacobians)
//   mj_comVel                   cvel
//   mj_rne without acceleration qfrc_bias, gravity + Coriolis; needs
//                               mj_comPos and mj_comVel first
// The next mj_step recomputes all of these anyway, so the dynamics are unaffected.
inline void refresh_derived(const mjModel* m, mjData* d)
{
    mj_kinematics(m, d);
    mj_comPos(m, d);
    mj_comVel(m, d);
    mj_rne(m, d, 0, d->qfrc_bias);
}

// Squared activation error of d's state, weighted per joint and summed.
//   qpos_adr, qvel_adr  each actuated joint's addresses in d
//   gait_ref            the activation gait's column (GaitScheduler::get_phase())
//   gait_forces         its planned stance forces (GaitScheduler::get_forces())
// Call after mj_step() or once qpos/qvel are set; refreshes d's derived quantities.
inline double activation_gait_cost(const mjModel* m, mjData* d, const FootGeoms& feet,
                                   const int qpos_adr[NUM_JOINTS], const int qvel_adr[NUM_JOINTS],
                                   const MuscleParams& muscle, const double weights[NUM_JOINTS],
                                   const double gait_ref[NUM_MUSCLES], const double gait_forces[NUM_FOOT_FORCES])
{
    refresh_derived(m, d);

    // The torque the state needs to carry the reference's planned stance load,
    // as the activation gait was generated (stance_load.h).
    double tau[NUM_JOINTS];
    loaded_joint_torques(m, d, feet, qvel_adr, gait_forces, tau);

    double cost = 0.0;
    for (int j = 0; j < NUM_JOINTS; ++j) {
        if (weights[j] == 0.0) continue;

        double a1, a2;
        hill_invert_torque(d->qpos[qpos_adr[j]], d->qvel[qvel_adr[j]], tau[j], j, muscle, muscle.stiffness, a1, a2);

        const double e1 = a1 - gait_ref[2 * j];
        const double e2 = a2 - gait_ref[2 * j + 1];
        cost += weights[j] * (e1*e1 + e2*e2);
    }
    return cost;
}
