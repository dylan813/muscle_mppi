cmake_minimum_required(VERSION 3.16)
project(muscle_mppi)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -DNDEBUG -fPIC")

list(APPEND CMAKE_PREFIX_PATH "/opt/unitree_robotics/lib/cmake")
find_package(unitree_sdk2 REQUIRED)
find_package(OpenMP REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(onnxruntime REQUIRED)   # ONNX Runtime's own config, /usr/local/lib/cmake/onnxruntime

set(MUJOCO_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../unitree_mujoco/simulate/mujoco")
include_directories(${MUJOCO_DIR}/include)
link_directories(${MUJOCO_DIR}/lib)

set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,--disable-new-dtags,-rpath,/opt/unitree_robotics/lib")

set(COMMON_LIBS unitree_sdk2 mujoco yaml-cpp pthread OpenMP::OpenMP_CXX)

# Absolute repo root, compiled into every binary so default config, gait and
# output paths resolve the same from any working directory (common/task_config.h).
get_filename_component(MUSCLE_MPPI_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
add_compile_definitions(MUSCLE_MPPI_ROOT="${MUSCLE_MPPI_ROOT}")

# Layout: muscle/ (muscle-actuated controller), pd/ (PD-actuated baseline),
# common/ (code shared by both).

# --- Real-time controller over DDS (unitree_mujoco on this PC, or the Go2) ---
add_executable(controller
    muscle/controller.cpp
    muscle/control/base_mppi.cpp
    muscle/control/mppi_locomotion.cpp
    common/flow_policy.cpp
    common/activation_cost.cpp
    common/muscle.cpp
    muscle/utils/tasks.cpp
    common/task_config.cpp
)
target_link_libraries(controller ${COMMON_LIBS} onnxruntime::onnxruntime)

# --- Controller and MuJoCo sim stepped in lockstep (no DDS, no real-time constraint) ---
add_executable(sync_sim_controller
    muscle/sync_sim_controller.cpp
    muscle/control/base_mppi.cpp
    muscle/control/mppi_locomotion.cpp
    common/flow_policy.cpp
    common/activation_cost.cpp
    common/muscle.cpp
    muscle/utils/tasks.cpp
    common/task_config.cpp
)
target_link_libraries(sync_sim_controller ${COMMON_LIBS} onnxruntime::onnxruntime)

# --- MPPI's cost at one saved solve, for the landscape toolbox (reads sync_sim_controller --contexts) ---
add_executable(cost_metrics
    muscle/cost_metrics.cpp
    muscle/control/base_mppi.cpp
    muscle/control/mppi_locomotion.cpp
    common/flow_policy.cpp
    common/activation_cost.cpp
    common/muscle.cpp
    muscle/utils/tasks.cpp
    common/task_config.cpp
)
target_link_libraries(cost_metrics mujoco yaml-cpp pthread OpenMP::OpenMP_CXX onnxruntime::onnxruntime)

# --- PD-actuated real-time controller over DDS (mirrors controller) ---
add_executable(pd_controller
    pd/pd_controller.cpp
    pd/control/base_mppi_pd.cpp
    pd/control/mppi_locomotion_pd.cpp
    common/flow_policy.cpp
    common/activation_cost.cpp
    common/muscle.cpp
    pd/utils/tasks_pd.cpp
    common/task_config.cpp
)
target_link_libraries(pd_controller ${COMMON_LIBS} onnxruntime::onnxruntime)

# --- PD-actuated lockstep sim (mirrors sync_sim_controller, but with ---
# --- direct joint-space PD control instead of the muscle model)      ---
add_executable(pd_sync_sim_controller
    pd/pd_sync_sim_controller.cpp
    pd/control/base_mppi_pd.cpp
    pd/control/mppi_locomotion_pd.cpp
    common/flow_policy.cpp
    common/activation_cost.cpp
    common/muscle.cpp
    pd/utils/tasks_pd.cpp
    common/task_config.cpp
)
target_link_libraries(pd_sync_sim_controller ${COMMON_LIBS} onnxruntime::onnxruntime)

# --- PD MPPI's cost at one saved solve, for the landscape toolbox (reads pd_sync_sim_controller --contexts) ---
add_executable(pd_cost_metrics
    pd/pd_cost_metrics.cpp
    pd/control/base_mppi_pd.cpp
    pd/control/mppi_locomotion_pd.cpp
    common/flow_policy.cpp
    common/activation_cost.cpp
    common/muscle.cpp
    pd/utils/tasks_pd.cpp
    common/task_config.cpp
)
target_link_libraries(pd_cost_metrics mujoco yaml-cpp pthread OpenMP::OpenMP_CXX onnxruntime::onnxruntime)

# --- Both variants behind one interface (robot_mppi.h), for other robot stacks ---
# --- (quad-sdk's robot_driver). No DDS; only make_robot_mppi() is exported.   ---
add_library(muscle_mppi SHARED
    robot_mppi.cpp
    muscle/control/base_mppi.cpp
    muscle/control/mppi_locomotion.cpp
    muscle/utils/tasks.cpp
    pd/control/base_mppi_pd.cpp
    pd/control/mppi_locomotion_pd.cpp
    pd/utils/tasks_pd.cpp
    common/flow_policy.cpp
    common/activation_cost.cpp
    common/muscle.cpp
    common/task_config.cpp
)
set_target_properties(muscle_mppi PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
target_include_directories(muscle_mppi INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(muscle_mppi INTERFACE MUSCLE_MPPI_ROOT="${MUSCLE_MPPI_ROOT}")
target_link_libraries(muscle_mppi PRIVATE mujoco yaml-cpp pthread OpenMP::OpenMP_CXX onnxruntime::onnxruntime)
target_link_options(muscle_mppi PRIVATE -Wl,--disable-new-dtags)

# find_package(muscle_mppi) from another project, with muscle_mppi_DIR set to this build folder.
export(TARGETS muscle_mppi FILE ${CMAKE_CURRENT_BINARY_DIR}/muscle_mppiConfig.cmake)
