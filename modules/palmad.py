import numpy as np
import pandas as pd
import copy
from numba import cuda, float32, int32

from modules.pd3 import *
from modules.config import *
from modules.utils import *


def PALMAD(ts: np.ndarray, minL: int, maxL: int, topK: int = 3, is_statistics: bool = False) -> tuple:
    """
    Perform PALMAD algorithm that accelerates all-length anomaly discovery 
    in time series with a graphics processor.  
    PALMAD is based on the MERLIN serial algorithm by Nakamura et al. 
    [https://doi.org/10.1109/ICDM50108.2020.00147].

    Parameters
    ----------
    ts : numpy.ndarray
        The time series to detect arbitrary length discords in it.

    minL : int
        The minimum length of discords.

    maxL : int
        The maximum length of discords.

    topK : int, default 3
        The number of discords of each length to be discovered.

    is_statistics : bool, default False
        When set to ``True``, the function returns the statistics of 
        algorithm's phases about number of candidates and discords and its indices in time series.    
        Otherwise, the function does not return the statistics.

    Returns
    -------
    discords_set : dict
        Top-k discords (indices, distances to its nearest neighbor and distance profile) 
        for each length in a specified length range [minL, maxL].

    times : dict
        Execution times of the PALMAD's phases in ms. 

    statistics_set : dict (optional)
        Statistics of PALMAD's phases about the number of candidates 
        and discords and its indices in time series.
    """

    discords_set = {}
    discords = {
        'indices': (-np.ones((topK))).tolist(),
        'distances': np.full((topK), -np.inf).tolist(),
        'mp': np.full(len(ts), -np.inf, dtype=np.float64),
        }

    times = {'preprocessing_time': 0,
            'selection_time': 0,
            'refinement_time': 0 
            }

    statistics_set = {}

    n = len(ts)
    num_lengths = maxL - minL + 1

    N_pad = define_N_pad(n, minL, maxL)
    n_pad = N_pad + maxL

    h_T = np.pad(ts, (0, n_pad-n), 'constant')
    #h_cand = np.ones(N_pad, dtype=np.int32)
    #h_neighbor = np.ones(N_pad, dtype=np.int32)
    #h_nnDist = np.array([np.inf]*N_pad, dtype=np.float32)

    # create event handles
    start = cuda.event()
    stop = cuda.event()

    # copy time series from host to device memory 
    # and allocate memory for additional arrays
    d_T = cuda.to_device(h_T)
    d_mean = cuda.device_array(N_pad, dtype=np.float32)
    d_std = cuda.device_array(N_pad, dtype=np.float32)
    d_cand = cuda.device_array(N_pad, dtype=np.int32)
    d_neighbor = cuda.device_array(N_pad, dtype=np.int32)
    d_nnDist = cuda.device_array(N_pad, dtype=np.float32)

    m = minL
    w = minL
    N = n - minL + 1
    r = 2*np.sqrt(minL)

    print("Start PALMAD")
    print(f"===== m = {minL} =====")

    # Init mean and std for subsequences with minimum length
    start.record()
    cuda_compute_statistics(d_T, d_mean, d_std, N_pad, m)
    stop.record()
    stop.synchronize()
    
    preprocessing_time = cuda.event_elapsed_time(start, stop)
    times['preprocessing_time'] += preprocessing_time

    while (discords['distances'][topK-1] == -np.inf):
        print(f"r = {r}")
        PD3_result, PD3_times = perform_PD3_phases(d_T, d_mean, d_std, d_cand, d_neighbor, d_nnDist, N, m, w, r**2, N)
        PD3_topK_discords = find_non_overlap_discords(PD3_result['mp'], w)
        PD3_topK_discords_num = len(PD3_topK_discords['indices'])

        times['selection_time'] += PD3_times[0] 
        times['refinement_time'] += PD3_times[1]

        if (PD3_topK_discords_num < topK):
            r*=0.5
            continue
        else:
            discords['indices'] = PD3_topK_discords['indices'][0:topK]
            discords['distances'] = np.sqrt(PD3_topK_discords['distances'])[0:topK]
            discords['mp'][:(n-minL+1)] = PD3_result['mp']

    discords_set[str(minL)] = copy.deepcopy(discords)
    if (is_statistics):
        statistics_set[str(minL)] = {
                'candidates_num': PD3_result['candidates_num'],
                'candidates_indices': PD3_result['candidates_indices'],
                'discords_num': len(PD3_topK_discords['distances']),
                'discords_indices': PD3_topK_discords['indices']
            }

    for m in range(minL+1, minL+5):

        if (m > maxL):
            break

        print(f"===== m = {m} =====")
        w = m
        N = n - m + 1

        discords['indices'] = (-np.ones((topK))).tolist()
        discords['distances'] = np.full((topK), -np.inf).tolist()
        discords['mp'] = np.full(len(ts), -np.inf, dtype=np.float64)

        start.record()
        cuda_update_statistics(d_T, d_mean, d_std, N_pad, m)
        stop.record()
        stop.synchronize()

        preprocessing_time = cuda.event_elapsed_time(start, stop)
        times['preprocessing_time'] += preprocessing_time

        r = 0.99 * discords_set[str(m-1)]['distances'][0]   

        while (discords['distances'][topK-1] == -np.inf):
            print(f"r = {r}")
            PD3_result, PD3_times = perform_PD3_phases(d_T, d_mean, d_std, d_cand, d_neighbor, d_nnDist, N, m, w, r**2, N)
            PD3_topK_discords = find_non_overlap_discords(PD3_result['mp'], w)
            PD3_topK_discords_num = len(PD3_topK_discords['indices'])
        
            times['selection_time'] += PD3_times[0] 
            times['refinement_time'] += PD3_times[1]

            if (PD3_topK_discords_num < topK):
                r = 0.99 * r
                continue
            else:
                discords['indices'] = PD3_topK_discords['indices'][0:topK]
                discords['distances'] = np.sqrt(PD3_topK_discords['distances'])[0:topK]
                discords['mp'][:(n-m+1)] = PD3_result['mp']

        discords_set[str(m)] = copy.deepcopy(discords)
        if (is_statistics):
            statistics_set[str(m)] = {
                    'candidates_num': PD3_result['candidates_num'],
                    'candidates_indices': PD3_result['candidates_indices'],
                    'discords_num': len(PD3_topK_discords['distances']),
                    'discords_indices': PD3_topK_discords['indices']
                }

    for m in range(minL+5, maxL+1):
        
        print(f"===== m = {m} =====")
        
        w = m
        N = n - m + 1

        mu = np.mean([discords_set[str(m_i)]['distances'][0] for m_i in range(m-5, m)])
        sigma = np.std([discords_set[str(m_i)]['distances'][0] for m_i in range(m-5, m)])
        r = mu - 2 * sigma

        discords['indices'] = (-np.ones((topK))).tolist()
        discords['distances'] = np.full((topK), -np.inf).tolist()
        discords['mp'] = np.full(len(ts), -np.inf, dtype=np.float64)

        start.record()
        cuda_update_statistics(d_T, d_mean, d_std, N_pad, m)
        stop.record()
        stop.synchronize()
        preprocessing_time = cuda.event_elapsed_time(start, stop)
        times['preprocessing_time'] += preprocessing_time

        while (discords['distances'][topK-1] == -np.inf):
            print(f"r = {r}")
            PD3_result, PD3_times = perform_PD3_phases(d_T, d_mean, d_std, d_cand, d_neighbor, d_nnDist, N, m, w, r**2, N)
            PD3_topK_discords = find_non_overlap_discords(PD3_result['mp'], w)
            PD3_topK_discords_num = len(PD3_topK_discords['indices'])
            
            times['selection_time'] += PD3_times[0] 
            times['refinement_time'] += PD3_times[1]

            if (PD3_topK_discords_num < topK):
                r = r - sigma
                continue
            else:
                discords['indices'] = PD3_topK_discords['indices'][0:topK]
                discords['distances'] = np.sqrt(PD3_topK_discords['distances'])[0:topK]
                discords['mp'][:(n-m+1)] = PD3_result['mp']
        
        discords_set[str(m)] = copy.deepcopy(discords)
        if (is_statistics):
            statistics_set[str(m)] = {
                'candidates_num': PD3_result['candidates_num'],
                'candidates_indices': PD3_result['candidates_indices'],
                'discords_num': len(PD3_topK_discords['distances']),
                'discords_indices': PD3_topK_discords['indices']
            }

    print("Finish PALMAD")

    if (is_statistics):
        return discords_set, times, statistics_set
    else:
        return discords_set, times