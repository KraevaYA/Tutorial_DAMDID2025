import numpy as np
import pandas as pd
import math

import stumpy
from stumpy import config

from modules.utils import *


def compute_mp(ts1: np.ndarray, m: int, exclusion_zone: int = None, ts2: np.ndarray = None) -> dict:
    """
    Compute the matrix profile.

    Parameters
    ----------
    ts1 : numpy.ndarrray
        The first time series.

    m : int
        The subsequence length.

    exclusion_zone : int, default None
        The exclusion zone.

    ts2 : numpy.ndarrray, default None
        The second time series.

    Returns
    -------
    output : dict
        The matrix profile structure 
        (matrix profile, matrix profile index, subsequence length, 
        exclusion zone, the first and second time series).
    """
    
    ts1 = ts1.astype(np.float64)

    if (ts2 is None):
        ignore_trivial = True
    else:
        ignore_trivial = False
        ts2 = ts2.astype(np.float64)

    if (exclusion_zone is not None):
        config.STUMPY_EXCL_ZONE_DENOM = int(np.ceil(m / exclusion_zone))

    mp = stumpy.stump(ts1, m, ts2, ignore_trivial)

    return {'mp': mp[:, 0],
            'mpi': mp[:, 1],
            'm' : m,
            'excl_zone': exclusion_zone,
            'data': {'ts1' : ts1, 'ts2' : ts2}
            }


def find_top_k_discords(ts: np.ndarray, m: int, top_k: int = 3, exclusion_zone: int = 1) -> dict:
    """
    Find the top-k discords based on matrix profile.

    Parameters
    ---------
    ts : numpy.ndarray
        The time series.

    m : int
        The discord length.

    top_k : int, default 3
        The number of discords.

    exclusion_zone: int, default 1
        The exclusion zone.

    Returns
    --------
    discords : dict
        Top-k discords (indices, distances to its nearest neighbor 
        and the nearest neighbors indices).
    """

    discords_idx = []
    discords_dist = []
    discords_nn_idx = []
 
    exclusion_zone_denom = int(np.ceil(m/exclusion_zone))

    # compute matrix profile
    mp = compute_mp(ts, m, exclusion_zone_denom)

    mp_values = np.copy(mp['mp']).astype(np.float64)
    mp_index = mp['mpi']
    
    for i in range(top_k):
        discord_idx = np.argmax(mp_values)
        discord_dist = mp_values[discord_idx]
        nn_idx = mp_index[discord_idx]

        if is_nan_inf(discord_dist):
            break

        mp_values = apply_exclusion_zone(mp_values, discord_idx, exclusion_zone_denom, val=-np.inf)

        discords_idx.append(discord_idx)
        discords_dist.append(discord_dist)
        discords_nn_idx.append(nn_idx)

    return {
        'm': [m]*top_k, 
        'indices': discords_idx,
        'distances': discords_dist,
        'nn_indices': discords_nn_idx,
        'mp': np.copy(mp['mp']).astype(np.float64)    
    }