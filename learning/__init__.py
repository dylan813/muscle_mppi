"""Flow-matching policy for muscle MPPI, ported from gpc (Generative Predictive
Control, Kurtz & Burdick 2025, github.com/vincekurtz/gpc) to PyTorch.

    architectures.py   gpc's architectures.py: the DenoisingCNN
    policy.py          gpc's policy.py: Policy, observation normalizer, flow sampler
    training.py        gpc's training.py: loss, fitting, settings, logging, the
                       commands (python -m learning.training train | fit)
    mppi.py            the C++ controller's side: observation layout, knots, dataset
                       files, running mppi_sim episodes
    runtime.py         gpc's sample command: one mppi_sim run with a trained policy
                       (python -m learning.runtime)
    train.yaml         training settings
    runtime.yaml       runtime settings
"""
