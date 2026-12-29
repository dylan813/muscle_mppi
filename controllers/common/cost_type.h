#pragma once

// Which cost MPPI plans with, shared by both variants.

#include <optional>
#include <string>

// Picked per run (--cost) and read from the task's cost_activation or
// cost_joint block. Both score the base the same way; they differ in how they
// track the gait:
//   Activation  activation error against the activation gait
//               (gait_gen/activation_gaits/<label>.tsv), activation_cost.h
//   Joint       joint angle and velocity error against the joint table
//               (gait_gen/gaits/<label>.tsv), and a torque penalty: PD's own
//               terms (pd/control/mppi_locomotion_pd.cpp), or with the Hill
//               torque in the muscle variant
enum class CostType { Activation, Joint };

// The --cost value naming a cost type ("activation", "joint"); nullopt for any other.
inline std::optional<CostType> parse_cost_type(const std::string& name)
{
    if (name == "activation") return CostType::Activation;
    if (name == "joint")      return CostType::Joint;
    return std::nullopt;
}

// The task's YAML block of cost type `type`'s weights.
inline const char* cost_block(CostType type)
{
    return type == CostType::Activation ? "cost_activation" : "cost_joint";
}
