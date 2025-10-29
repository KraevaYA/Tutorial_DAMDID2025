import math
import ctypes
import numpy as np
import pandas as pd
from numba import cuda, float32, int32

from modules.cuda_kernels import *
from modules.config import *
from modules.utils import *


def cuda_compute_statistics(d_T, d_mean, d_std, N, m):
    """
    Call the Numba CUDA kernel that calculates mean values 
    and standard deviations of all subsequences of the time series.

    Parameters
    ----------
    d_T : numpy.ndarray
        The time series.

    d_mean : numpy.ndarray
        The array including means of time series subsequences 

    d_std : numpy.ndarray
        The array including standard deviations of time series subsequences 

    N : int
        The number of subsequences in time series.

    m : int
        The discord length.

    Returns
    -------
    None
    """

    threads_per_block = THREADS_PER_BLOCK
    blocks_per_grid = math.ceil(N/THREADS_PER_BLOCK)

    gpu_compute_statistics[blocks_per_grid, threads_per_block](d_T, d_mean, d_std, N, m)


def cuda_update_statistics(d_T, d_mean, d_std, N, m):
    """
    Call the Numba CUDA kernel to update mean values and standard deviations 
    of all time series subsequences with length from [minL+1; maxL].

    Parameters
    ----------
    d_T : numpy.ndarray
        The time series.

    d_mean : numpy.ndarray
        The array including means of time series subsequences 

    d_std : numpy.ndarray
        The array including standard deviations of time series subsequences 

    N : int
        The number of subsequences in time series.

    m : int
        The discord length.

    Returns
    -------
    None
    """

    threads_per_block = THREADS_PER_BLOCK
    blocks_per_grid = math.ceil(N/THREADS_PER_BLOCK)

    gpu_update_statistics[blocks_per_grid, threads_per_block](d_T, d_mean, d_std, N, m)


def perform_PD3_phases(d_T, d_mean, d_std, d_cand, d_neighbor, d_nnDist, N, m, w, squared_r, max_N):
    """
    Call the Numba CUDA kernels that perform phases of PD3 algorithm: candidate selection and discord refinement, respectively.

    Parameters
    ----------
    d_T : numpy.ndarray
        The time series.

    d_mean : numpy.ndarray
        The array including means of time series subsequences 

    d_std : numpy.ndarray
        The array including standard deviations of time series subsequences 

    d_cand : numpy.ndarray
        The boolean-valued array where the ith element is TRUE if the subsequence T_{i,m} is a potential discord, and FALSE otherwise.
        This array is initialized with TRUE values.

    d_neighbor : numpy.ndarray 
        The boolean-valued array where the ith element is TRUE if the nearest neighbor T_{i,m} is not pruned, and FALSE otherwise.
        This array is initialized with TRUE values.

    d_nnDist : numpy.ndarray
        The array of distances, where an element is a distance from a correspondent subsequence to its nearest neighbor 
        if the subsequence is a candidate discord and +inf otherwise.

    N : int
        The number of subsequences with length m in time series.

    m : int
        The discord length.

    w : int
        The window size.

    squared_r : float
        The squered distance threshold.

    max_N : int
        The number of subsequences with length minL in the padded time series.

    Returns
    -------
    None
    """

    start = cuda.event()
    stop = cuda.event()

    # Phase 1. Candidate Selection Algorithm
    blocks_per_grid = math.ceil(N/SEGMENT_N)
    threads_per_block = SEGMENT_N
    N_pad = blocks_per_grid*SEGMENT_N + m - 1

    start.record()
    gpu_candidates_select[blocks_per_grid, threads_per_block, 0, 2*(SEGMENT_N+m-1)*ctypes.sizeof(ctypes.c_float)](d_T, d_mean, d_std, d_cand, d_neighbor, d_nnDist, N_pad, squared_r, m)
    stop.record()
    stop.synchronize()
    selection_time = cuda.event_elapsed_time(start, stop)

    # Phase 1. Candidate Clarification
    blocks_per_grid = math.ceil(N_pad/THREADS_PER_BLOCK)
    threads_per_block = THREADS_PER_BLOCK

    start.record()
    gpu_candidates_clarify[blocks_per_grid, threads_per_block](d_cand, d_neighbor, N_pad)
    stop.record()
    stop.synchronize()
    clarification_time = cuda.event_elapsed_time(start, stop)

    selection_time += clarification_time 

    h_cand_gpu = d_cand.copy_to_host()
    h_neighbor_gpu = d_neighbor.copy_to_host()

    C_size = np.sum(h_cand_gpu[0:N])
    cand_index = np.flatnonzero(h_cand_gpu[0:N])
    #print("C_size = " + str(C_size))

    # Phase 2. Discord Refinement Algorithm
    blocks_per_grid = math.ceil((N_pad-m+1)/SEGMENT_N)
    threads_per_block = SEGMENT_N
    N_pad = blocks_per_grid*SEGMENT_N

    start.record()
    gpu_discords_refine[blocks_per_grid, threads_per_block, 0, 2*(SEGMENT_N+m-1)*ctypes.sizeof(ctypes.c_float)](d_T, d_mean, d_std, d_cand, d_nnDist, N_pad, m, squared_r)
    stop.record()
    stop.synchronize()
    refinement_time = cuda.event_elapsed_time(start, stop)

    h_cand_gpu = d_cand.copy_to_host()
    h_nnDist_gpu = d_nnDist.copy_to_host()

    #D_size = np.sum(h_cand_gpu[0:N])
    #print("D_size = " + str(D_size))

    discord_profile = np.array([-np.inf]*N, dtype=np.float32)
    discord_profile = np.where(h_cand_gpu[0:N] == 1, h_nnDist_gpu[0:N], discord_profile)

    times = [selection_time, refinement_time]

    return {'mp': discord_profile,
            'candidates_num': C_size,
            'candidates_indices': cand_index,
            #'discords_num' : D_size,
            }, times


def PD3(ts: np.ndarray, m: int, r: float, is_statistics: bool = False) -> tuple:
    """
    Perform PD3 algorithm that accelerates anomaly discovery in time series with a graphics processor.
    PD3 is based on the DRAG serial algorithm by Yankov et al. [https://doi.org/10.1109/ICDM.2007.61]. 
    The PD3 uses the concept of discord, which is a subsequence of the time series farthest from its nearest neighbor, 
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

    n = len(ts)
    w = m
    N = n - m + 1

    # preprocessing data
    N_pad = define_N_pad(n, m, m)
    n_pad = N_pad + m
    h_T = np.pad(ts, (0, n_pad-n), 'constant')
    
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

    # Init mean and std for subsequences of time series
    start.record()
    cuda_compute_statistics(d_T, d_mean, d_std, N_pad, m)
    stop.record()
    stop.synchronize()

    preprocessing_time = cuda.event_elapsed_time(start, stop)

    phases_result, phases_times = perform_PD3_phases(d_T, d_mean, d_std, d_cand, d_neighbor, d_nnDist, N, m, w, r**2, N)
    PD3_discords = find_non_overlap_discords(phases_result['mp'], w) # discords.keys() = ['indices' , 'distances']

    discords = {
        'm': [m]*len(PD3_discords['indices']),
        'indices': PD3_discords['indices'],
        'distances': np.sqrt(PD3_discords['distances']),
        'mp': phases_result['mp']
    }

    times = {'preprocessing_time': preprocessing_time,
            'selection_time': phases_times[0],
            'refinement_time': phases_times[1]
            }

    if (is_statistics):
        statistics = {
            'candidates_num': phases_result['candidates_num'],
            'candidates_indices': phases_result['candidates_indices'],
            'discords_num': len(PD3_discords['distances']),
            'discords_indices': PD3_discords['indices']
        }
        return discords, times, statistics
    else:
        return discords, times