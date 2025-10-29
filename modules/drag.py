import numpy as np
from stumpy import core, config
import time
from typing import Callable

config.STUMPY_EXCL_ZONE_DENOM = 1

def _get_chunks_ranges(a: np.ndarray, shift: int = None) -> np.ndarray:
    """
    This function takes an array that contains only integer numbers in ascending order, and return the
    `(inclusive) start index` and `(exclusive) stop index + shift` for each continuous segment of array.
    
    Parameters
    --------
    a : numpy.ndarray
        The 1-dim array that contains integer numbers in ascending order.
    
    shift : int, default None
        An integer number by which the stop index of each segement should be shifted. If None, no shift will be applied.
        
    Returns
    -------
    out : numpy.ndarray
        A 2-dim numpy array. The first column is the (inclusive) start index of each segment. The second column is the
        (exclusive) stop index shifted by `shift` units.
    """

    repeats = np.full(len(a), 2)
    diff_is_one = np.diff(a) == 1
    repeats[1:] -= diff_is_one
    repeats[:-1] -= diff_is_one
    out = np.repeat(a, repeats).reshape(-1, 2)
    out[:, 1] += 1
    
    if shift is not None:
        out[:, 1] += shift

    return out


def find_candidates(T: np.ndarray, m: int, M_T: np.ndarray, Σ_T: np.ndarray, r: float, T_subseq_isconstant: np.ndarray | Callable[[np.ndarray, int], np.ndarray] = None, init_cands: np.ndarray = None, right: bool = True, finite: bool = False) -> np.ndarray:
    """
    For a time series T, this function finds a set of candidates whose distance to all of their right (left) neighbors 
    is at least `r` when parameter `right` is TRUE (FALSE). If there is no such candidate, all elements of is_cands
    becomes False.
    
    Parameters
    ---------
    T : numpy.ndarray
        The time series or sequence from which the candidates are being selected.
    
    m : int
        Window size
    
    M_T : ndarray
        Sliding mean of `T`.
    
    Σ_T : ndarray
        Sliding standard deviation of `T`.
    
    r : float 
        An estimate of discord_dist. The selected candidates retuned by this function have distances of at least `r` 
        to all of their right(left) neighbors when input `right` is set to True(False).
        
        Choosing different values for `r`can affect the performance of the algorithm 
        (see Fig. 5 of the paper). For instance, choosing a very large value for `r` may result in no candidates 
        while choosing a very small value may result in a lot of candidates.  
        (note: `r` is passed to this private function when it is called inside the top-level function `_discords`).
    
    T_subseq_isconstant : numpy.ndarray or function, default None
        A boolean array that indicates whether a subsequence in ``T`` is constant
        (``True``). Alternatively, a custom, user-defined function that returns a
        boolean array that indicates whether a subsequence in ``T`` is constant
        (``True``). The function must only take two arguments, ``a``, a 1-D array,
        and ``w``, the window size, while additional arguments may be specified
        by currying the user-defined function using ``functools.partial``. Any
        subsequence with at least one ``np.nan``/``np.inf`` will automatically have
        its corresponding value set to ``False`` in this boolean array.

    init_cands : numpy.ndarray, default None
        is a 1-dim boolean array, with shape=(k,) where `k` is the total number of subsquences in the time series. 
        `init_cands[i]` is True if the subsequence with start index `i` is considered as one of the 
        prospective candidates.
        
    right : bool, default True
        If True (False), candidates returned by the function are guaranteed to have at least the distance of `r` 
        to all of their 'right`('left') neighbors.
    
    finite : bool, default False
        If True, subsequence with infinite values will not be considered as candidates.   
    
    Returns
    --------
    is_cands : numpy.ndarray
        is a 1-dim boolean array, with shape=(k,) where `k` is the total number of subsquences in the time series. 
        `is_cands[i]` is True if the subsequence with start index `i` has minimum distance of `r` to all of its 
        right (left) neighbors when right is True (False).
    
    NOTE
    -------    
    Unlike the MERLIN paper where the exclusion zone is m, the default exclusion zone considered here
    is the STUMPY default config m/4. This can be changed by setting config.STUMPY_EXCL_ZONE_DENOM.
    """

    excl_zone = int(np.ceil(m / config.STUMPY_EXCL_ZONE_DENOM))
    
    k = T.shape[0] - m + 1 
    
    is_cands = np.ones(k, dtype=bool)
    if init_cands is not None:
        is_cands[:] = init_cands
    
    T_subseq_isfinite = np.isfinite(M_T)
    if not finite:
        T_subseq_isfinite[:] = True
    is_cands[~T_subseq_isfinite] = False
    
    for i in np.flatnonzero(T_subseq_isfinite):
        if np.all(is_cands == False):
            break

        cands_idx = np.flatnonzero(is_cands)
        
        if right: 
            non_trivial_cands_idx = cands_idx[cands_idx < max(0, i - excl_zone)]
        else:
            non_trivial_cands_idx = cands_idx[cands_idx > i + excl_zone]
        
        if len(non_trivial_cands_idx) > 0:        
            cand_idx_chunks = _get_chunks_ranges(non_trivial_cands_idx, shift=m-1) 
            #shift=m-1: convert from subsequence space to time series space
            
            for start, stop in cand_idx_chunks:
                QT = core._sliding_dot_product(T[i:i+m], T[start:stop])
                D = core._mass(T[i:i+m], T[start:stop], QT,  M_T[i], Σ_T[i], M_T[start:stop-m+1], Σ_T[start:stop-m+1], T_subseq_isconstant[i], T_subseq_isconstant)

                mask = np.flatnonzero(D < r)   
                is_cands[start:stop-m+1][mask] = False

                if len(mask):
                    is_cands[i] = False
        
    return is_cands


def refine_candidates(T: np.ndarray, m: int, M_T: np.ndarray, Σ_T: np.ndarray, is_cands: np.ndarray, T_subseq_isconstant: np.ndarray | Callable[[np.ndarray, int], np.ndarray] = None) -> np.ndarray:
    """
    For a time series `T`, this function searches the candidates (i.e. subsequences indicated by `is_cands`) and 
    return candidates discords in descending order according to their distance to their nearest neighbor.
    After finding the top-discord among candidates, the discord subsequence and its trivial neighbors will be excluded 
    from candidates before finding the next top-discord.
 
    Parameters
    ---------
    T : numpy.ndarray
        The time series or sequence from which the top discord (out of selected candidates) is discovered. 
    
    m : int
        Window size.
    
    M_T : numpy.ndarray
        Sliding mean of `T`.
    
    Σ_T : numpy.ndarray
        Sliding standard deviation of `T`.

    is_cands : numpy.ndarray
        is a 1-dim boolean array, with shape=(k,) where `k` is the total number of subsquences in the time series. 
        when `is_cands[i]` is True, a subsequence with start index `i` is a discord candidate.
     
    T_subseq_isconstant : numpy.ndarray or function, default None
        A boolean array that indicates whether a subsequence in ``T`` is constant
        (``True``). Alternatively, a custom, user-defined function that returns a
        boolean array that indicates whether a subsequence in ``T`` is constant
        (``True``). The function must only take two arguments, ``a``, a 1-D array,
        and ``w``, the window size, while additional arguments may be specified
        by currying the user-defined function using ``functools.partial``. Any
        subsequence with at least one ``np.nan``/``np.inf`` will automatically have
        its corresponding value set to ``False`` in this boolean array.
     
    Returns
    ---------
    out : numpy.ndarray
        is a 2-dim array with three columns. The first column is indices of discords, sorted according to their 
        corresponding distances to their nearest neighbor, provided in the second column. 
        The third column is the indices of the discords' nearest neighbor. 
    """

    excl_zone = int(np.ceil(m / config.STUMPY_EXCL_ZONE_DENOM)) 
    k = T.shape[0] - m + 1
    
    P = np.full(k, -np.inf, dtype=np.float64) # matrix profile
    I = np.full(k, -1, dtype=np.int64) # index of Nearest Neighbor 
    
    for idx in np.flatnonzero(is_cands): 
        Q = T[idx:idx+m]
        QT = core._sliding_dot_product(Q, T)
        D = core._mass(Q, T, QT, M_T[idx], Σ_T[idx], M_T, Σ_T, T_subseq_isconstant[idx], T_subseq_isconstant)
        core.apply_exclusion_zone(D, idx, excl_zone, val=np.inf)
        
        nn_idx = np.argmin(D)  
        if D[nn_idx] == np.inf:
            nn_idx = -1
        P[idx] = D[nn_idx]
        I[idx] = nn_idx
    
    discords_idx = []
    discords_dist = []
    discords_nn_idx = []

    mp = np.copy(P)

    while np.any(mp >= 0):
        idx = np.argmax(mp)
        discords_idx.append(idx)
        discords_dist.append(mp[idx])
        discords_nn_idx.append(I[idx])  
        core.apply_exclusion_zone(mp, idx, excl_zone, -np.inf)
     
    return discords_idx, discords_dist, discords_nn_idx, P


def DRAG(ts: np.ndarray, m: int, r: float, is_statistics: bool = False) -> tuple:
    """
    Perform DRAG algorithm that is serial algorithm for discovering the discords of the user-defined length m.
    DRAG is proposed by Yankov et al. [https://doi.org/10.1109/ICDM.2007.61]. 
    Discord is the subsequence of the time series that is at least r away from its nearest neighbor,
    while the nearest neighbor of this subsequence is a non-self-match at a minimum distance away. 

    Parameters
    ----------
    ts : numpy.ndarray
        The time series to detect arbitrary length discords in it.

    m : int
        The length of discords.

    r : float
        The distance threshold.

    is_statistics : bool, default False
        When set to ``True``, the function returns the statistics of 
        algorithm's phases about number of candidates and discords and its indices in time series.    
        Otherwise, the function does not return the statistics.

    Returns
    -------
    discords : dict
        Top-k discords (indices, distances to its nearest neighbor and distance profile).

    times : dict
        Execution times of the PD3's phases in ms. 

    statistics : dict (optional)
        Statistics of PD3's phases about the number of candidates 
        and discords and its indices in time series.
    """

    include = np.ones(len(ts)-m+1, dtype=bool)

    # preprocessing time series
    start = time.time()
    T, M_T, Σ_T, T_subseq_isconstant = core.preprocess(ts, m)
    preprocessing_time = (time.time() - start) * 1e3

    # phase 1: selection of candidates
    start = time.time()
    is_cands = find_candidates(T, m, M_T, Σ_T, r, T_subseq_isconstant, init_cands=include, right=True)
    cand_index = np.flatnonzero(is_cands)
    is_cands = find_candidates(T, m, M_T, Σ_T, r, T_subseq_isconstant, init_cands=is_cands, right=False)
    cand_index = np.flatnonzero(is_cands)
    selection_time = (time.time() - start) * 1e3

    # phase 2: refinement of discords
    start = time.time()
    drag_results = refine_candidates(T, m, M_T, Σ_T, is_cands, T_subseq_isconstant) 
    refinement_time = (time.time() - start) * 1e3

    discords = {
        'm': [m]*len(drag_results[0]),
        'indices': drag_results[0],
        'distances': drag_results[1],
        'mp': drag_results[3]
    }

    times = {'preprocessing_time': preprocessing_time,
            'selection_time': selection_time,
            'refinement_time': refinement_time
            }

    if (is_statistics):
        statistics = {
            'candidates_num': len(cand_index),
            'candidates_indices': cand_index,
            'discords_num': len(drag_results[0]),
            'discords_indices': drag_results[0],
        }
        return discords, times, statistics
    else:
        return discords, times
