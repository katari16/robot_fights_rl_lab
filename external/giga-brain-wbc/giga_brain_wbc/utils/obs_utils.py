"""
Utility functions for observation processing and indexing.
"""

import numpy as np


def get_group_term_obs_shape(example_obs, group_name):
    """Get observation shapes for a group.

    Handles both cases:
    - Dict observations (concatenate_terms: False) - returns individual term dims/names
    - Tensor observations (concatenate_terms: True) - returns total dim only
    """
    obs_data = example_obs[group_name]

    # Handle case where observation is already concatenated to a tensor
    # (when concatenate_terms: True in observation group config)
    if not isinstance(obs_data, dict):
        # obs_data is a tensor, not a dict
        group_obs_total_dim = int(np.prod(obs_data.shape[1:]).item())
        # Return single entry with the group name as key
        group_obs_dims = {group_name: tuple(obs_data.shape[1:])}
        group_obs_names = [group_name]
        return group_obs_dims, group_obs_names, group_obs_total_dim

    # Original behavior for dict observations
    group_obs_dims = {}
    group_obs_names = list(obs_data.keys())
    group_obs_total_dim = 0
    for key, value in obs_data.items():
        group_obs_dims[key] = tuple(value.shape[1:])
        group_obs_total_dim += np.prod(group_obs_dims[key]).item()
    return group_obs_dims, group_obs_names, group_obs_total_dim


def build_term_indices(term_names, term_dims, exclude_terms=(), total_dim=None):
    """Return the flat indices of a concatenated group, minus excluded terms.

    This lets a loss select, e.g., "every proprioceptive term except the previous
    action" without hard-coding offsets, so the selection stays correct when an
    optional term (such as ``body_lin_acc``) is enabled or removed.

    Args:
        term_names: Ordered term names of the concatenated group.
        term_dims: Per-term shapes (without the leading env dimension), in the
            same order as ``term_names``.
        exclude_terms: Term names to skip.
        total_dim: Expected width of the concatenated vector. When given, the
            layout is rejected if the per-term sizes do not add up (for example
            when a term has observation history that flattens extra dims).

    Returns:
        List of global indices into the concatenated vector, or ``None`` when the
        layout is missing or inconsistent.
    """
    if term_names is None or term_dims is None:
        return None
    names = list(term_names)
    dims = list(term_dims)
    if not names or len(names) != len(dims):
        return None

    sizes = []
    for dim in dims:
        shape = tuple(dim) if dim is not None else ()
        sizes.append(int(np.prod(shape)) if shape else 1)
    if total_dim is not None and sum(sizes) != int(total_dim):
        return None

    exclude = set(exclude_terms or ())
    indices = []
    offset = 0
    for name, size in zip(names, sizes):
        if name not in exclude:
            indices.extend(range(offset, offset + size))
        offset += size
    return indices or None
