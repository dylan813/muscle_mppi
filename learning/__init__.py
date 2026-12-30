"""Flow-matching policy for the muscle and PD MPPI controllers, ported from gpc (Generative Predictive
Control, Kurtz & Burdick 2025, github.com/vincekurtz/gpc) to PyTorch.

    architectures.py   gpc's architectures.py: the DenoisingCNN
    policy.py          gpc's policy.py: Policy, observation normalizer, flow sampler
    training.py        gpc's training.py: loss, fitting, settings, logging, the
                       commands (python -m learning.training train | fit)
    mppi.py            the C++ controllers' side: observation layout, sizes, knots, dataset
                       files, running simulator episodes
    runtime.py         gpc's sample command: one simulator run with a trained policy
                       (python -m learning.runtime)
    train.yaml         training settings, muscle; train_pd.yaml: PD
    runtime.yaml       runtime settings, muscle; runtime_pd.yaml: PD
"""
