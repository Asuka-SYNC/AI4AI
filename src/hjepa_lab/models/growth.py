"""Function-preserving hidden-size expansion for the numpy cooperative policy."""
from __future__ import annotations

from typing import List

import numpy as np

from .coop_comm_policy import CoopCommPolicy


def expand_policy_genome(
    genome: np.ndarray,
    obs_dim: int,
    n_actions: int,
    n_messages: int,
    n_layers: int,
    old_hidden: int,
    new_hidden: int,
) -> np.ndarray:
    """Expand the hidden width while preserving the input-output function.

    Existing units are copied into the top-left blocks; new units have zero
    incoming/outgoing weights.  For tanh MLPs the function is exactly preserved.
    """
    if n_layers != 2:
        raise NotImplementedError("expansion currently supports n_layers=2")
    if new_hidden < old_hidden:
        raise ValueError("new_hidden must be >= old_hidden")
    old = CoopCommPolicy(
        obs_dim, n_actions=n_actions, n_messages=n_messages,
        hidden_dim=old_hidden, n_layers=n_layers,
    )
    old.set_flat(genome)
    W1, b1, W2, b2, W3, b3 = old.params
    # layer 1: obs -> hidden
    NW1 = np.zeros((obs_dim, new_hidden), dtype=np.float32)
    NW1[:, :old_hidden] = W1
    Nb1 = np.zeros(new_hidden, dtype=np.float32)
    Nb1[:old_hidden] = b1
    # layer 2: hidden -> hidden
    NW2 = np.zeros((new_hidden, new_hidden), dtype=np.float32)
    NW2[:old_hidden, :old_hidden] = W2
    Nb2 = np.zeros(new_hidden, dtype=np.float32)
    Nb2[:old_hidden] = b2
    # output: hidden -> actions + messages
    NW3 = np.zeros((new_hidden, n_actions + n_messages), dtype=np.float32)
    NW3[:old_hidden] = W3
    Nb3 = b3.copy()
    new = CoopCommPolicy(
        obs_dim, n_actions=n_actions, n_messages=n_messages,
        hidden_dim=new_hidden, n_layers=n_layers,
    )
    new.params = [NW1, Nb1, NW2, Nb2, NW3, Nb3]
    return new.flat()
