import numpy as np
import pandas as pd
import math

from modules.config import *


def read_ts(file_path: str) -> np.ndarray:
    """
    Read time series

    Parameters
    ----------
    file_path : str 
        Path to file where time series data are stored.
     
    Returns
    -------
    ts : np.ndarray
        The time series data.
    """

    ts = pd.read_csv(file_path, header=None, delim_whitespace=True)
    
    return ts.to_numpy()


def z_normalize(ts: np.ndarray) -> np.ndarray:
    """
    Calculate the z-normalized time series by subtracting the mean and
    dividing by the standard deviation along a given axis

    Parameters
    ----------
    ts : np.ndarray
        The time series.
    
    Returns
    -------
    norm_ts : np.ndarray
        The z-normalized time series.
    """

    norm_ts = (ts - np.mean(ts, axis=0)) / np.std(ts, axis=0)

    return norm_ts


def is_nan_inf(val):
    """
    Check if the array contains np.nan, -np.nan, or np.inf values.

    Parameters
    ----------
    a : numpy.ndarray
        Array.

    Returns
    -------
    output : bool
    """

    return np.isnan(val) or np.isinf(abs(val))


def apply_exclusion_zone(a, idx: int, excl_zone: int, val: float = -np.inf) -> np.ndarray:
    """ 
    Set all values of array to `val` in a window around a given index.  

    Parameters
    ----------
    a : numpy.ndarray
        Array.

    idx : int
        The index around which the window should be centered.

    excl_zone : int
        Size of the exclusion zone.

    val : float, dafault -np.inf 
        The elements within the exclusion zone will be set to this value.

    Returns
    -------
    a : numpy.ndarray
        Array that is applied an exclusion zone.
    """
    
    zone_start = max(0, idx - excl_zone)
    zone_stop = min(a.shape[-1], idx + excl_zone)

    a[zone_start : zone_stop + 1] = val

    return a


def find_non_overlap_discords(discords_profile: np.ndarray, excl_zone: int) -> dict:
    """
    Search the topK discords based on discords distance profile

    Parameters
    ----------
    dist_profile: np.ndarray 
        Distances between discords and its nearest neighbors of time series.
    
    excl_zone: int 
        Size of the exclusion zone.
    
    Returns
    -------
    topK_match_results: dict 
        Results of algorithm
    """

    discords = {
        'indices': [],
        'distances': []
    }

    discords_profile_len = len(discords_profile)
    discords_profile = np.copy(discords_profile).astype(float)

    while np.any(discords_profile >= 0):
        max_idx = np.argmax(discords_profile)
        max_dist = discords_profile[max_idx]

        if (np.isnan(abs(max_dist))) or (np.isinf(abs(max_dist))):
            break

        discords_profile = apply_exclusion_zone(discords_profile, max_idx, excl_zone, -np.inf)

        discords['indices'].append(max_idx)
        discords['distances'].append(max_dist)

    return discords


def define_N_pad(n: int, min_m: int, max_m: int) -> int:
    """
    Calculate the maximum number of subsequences with lengths 
    from the specified length range in the padded time series 

    Parameters
    ----------
    n: int 
        The time series length.
    
    min_m : int
        The minimum length of discords.

    max_m : int
        The maximum length of discords.

    Returns
    -------
    pad_N: int 
        The maximum number of subsequences with lengths 
        from the specified length range in the padded time series.
    """
    
    pad_N = 0
    pad = np.ceil((n - min_m + 1)/SEGMENT_N)*SEGMENT_N + 2*min_m - 2 - n
    pad_per_segment = np.ceil(pad/SEGMENT_N)
    delta_m = pad_per_segment*SEGMENT_N - pad - 2
    m_N_max = delta_m + min_m

    if (pad_per_segment == 1):
        m_N_max = m_N_max + min_m

    if (m_N_max > max_m):
        m_N_max = max_m

    pad_N = np.ceil((n-m_N_max+1)/SEGMENT_N)*SEGMENT_N + 2*m_N_max - 2 - m_N_max + 1

    return int(pad_N)