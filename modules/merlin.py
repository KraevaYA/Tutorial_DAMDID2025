import numpy as np
import copy

from modules.drag import *


def select_topk_interest_discords(discords: dict, topk: int) -> dict:
    """
    Select topK interesting discords among all discovered variable-length discords. 
    The discord’s interest is defined as a normalized distance to its 
    nearest neighbor: dist(discord, nearest neightbor) / 2m, 
    where m is the length of discord and nearest neightbor.

    Parameters
    ----------
    discords : dict
        Top-k discords (indices, distances to its nearest neighbor and distance profile) 
        for each length in a specified length range [minL, maxL].

    topK : int
        The number of discords of each length to be discovered.

    Returns
    -------
    interest_discords : dict
        Top-k interesting discords (indices, distances to its nearest neighbor, lengths, and distance profile).
    """

    discords_list = []
    minL = int(list(discords.keys())[0])
    maxL = int(list(discords.keys())[-1])

    n = len(discords[str(minL)]['mp'])

    anomaly_scores = np.full(n, -np.inf, dtype=np.float64).tolist()

    norm_discords = copy.deepcopy(discords)
    for m in range(minL, maxL+1):
        norm_discords[str(m)]['distances'] = list(map(lambda item: (item**2) /(2*m), norm_discords[str(m)]['distances']))
        norm_discords[str(m)]['mp'][:(n-m+1)] = list(map(lambda item: (item**2) /(2*m), norm_discords[str(m)]['mp'][0:(n-m+1)]))
        neg_inf_idxs = [index for index, item in enumerate(discords[str(m)]['mp']) if item == -np.inf]
        norm_discords[str(m)]['mp'][neg_inf_idxs] = -np.inf
        anomaly_scores = list(map(max, anomaly_scores, norm_discords[str(m)]['mp']))

    for m in range(minL, maxL+1):
        for idx, dist, _ in zip(*norm_discords[str(m)].values()):
            discords_list.append((m, idx, dist))
    sorted_discords_list = sorted(discords_list, key=lambda x: x[2], reverse=True)

    topK_idxs = []
    topK_m = []
    topK_distances = []

    j = 0
    while (j < len(sorted_discords_list)) and (len(topK_idxs) < topk):
           
        if (len(topK_idxs) > 0):
            non_self_match = 0
            discord_idx = sorted_discords_list[j][1]
            discord_m = sorted_discords_list[j][0]

            for k in range(len(topK_idxs)):
                diff_subs = set(np.arange(discord_idx, discord_idx+discord_m)) - set(np.arange(topK_idxs[k], topK_idxs[k]+topK_m[k]))
                if (len(diff_subs) < m):
                    non_self_match = 1
                    break
            if (non_self_match == 0):
                topK_idxs.append(discord_idx)
                topK_m.append(discord_m)
                topK_distances.append(sorted_discords_list[j][2])
        else:
            topK_m.append(sorted_discords_list[j][0])
            topK_idxs.append(sorted_discords_list[j][1])
            topK_distances.append(sorted_discords_list[j][2])

        j = j + 1

    return {'m': topK_m,
            'indices': topK_idxs,
            'distances': topK_distances,
            'mp': np.array(anomaly_scores)
            }


def MERLIN(ts: np.ndarray, minL: int, maxL: int, topK: int = 3, is_statistics: bool = False) -> tuple:
    """
    Perform MERLIN algorithm, sequential algorithm for discovering the top-k discords 
    of each length in the specified length range in time series.
    MERLIN calls DRAG repeatedly and adaptively selects the parameter r.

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
        Execution times of the MERLIN's phases in ms. 

    statistics_set : dict (optional)
        Statistics of MERLIN's phases about the number of candidates 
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
    
    r = 2*np.sqrt(minL)
    print("Start MERLIN")
    print(f"===== m = {minL} =====")
    while (discords['distances'][topK-1] == -np.inf):
        print(f"r = {r}")
        if (is_statistics):
            drag_discords, drag_times, drag_statistics = DRAG(ts, m=minL, r=r, is_statistics=is_statistics)
        else:
            drag_discords, drag_times = DRAG(ts, m=minL, r=r)
        
        times['preprocessing_time'] += drag_times['preprocessing_time']
        times['selection_time'] += drag_times['selection_time']
        times['refinement_time'] += drag_times['refinement_time']

        discords_count = len(drag_discords['indices'])
        if (discords_count < topK):
            r*=0.5
            continue
        else:
            discords['indices'] = drag_discords['indices'][0:topK]
            discords['distances'] = drag_discords['distances'][0:topK]
            discords['mp'][:(n-minL+1)] = drag_discords['mp']
    
    discords_set[str(minL)] = copy.deepcopy(discords)
    if (is_statistics):
        statistics_set[str(minL)] = copy.deepcopy(drag_statistics)

    for m in range(minL+1, minL+5):
        
        if (m > maxL):
            break

        discords['indices'] = (-np.ones((topK))).tolist()
        discords['distances'] = np.full((topK), -np.inf).tolist()
        discords['mp'] = np.full(len(ts), -np.inf, dtype=np.float64)

        r = 0.99 * discords_set[str(m-1)]['distances'][0]

        print(f"===== m = {m} =====")
        while (discords['distances'][topK-1] == -np.inf):
            print(f"r = {r}")
            if (is_statistics):
                drag_discords, drag_times, drag_statistics = DRAG(ts, m=m, r=r, is_statistics=is_statistics)
            else:
                drag_discords, drag_times = DRAG(ts, m=m, r=r)
            
            times['preprocessing_time'] += drag_times['preprocessing_time']
            times['selection_time'] += drag_times['selection_time']
            times['refinement_time'] += drag_times['refinement_time']
        
            discords_count = len(drag_discords['indices'])
            if (discords_count < topK):
                r = 0.99 * r
                continue
            else:
                discords['indices'] = drag_discords['indices'][0:topK]
                discords['distances'] = drag_discords['distances'][0:topK]
                discords['mp'][:(n-m+1)] = drag_discords['mp']

        discords_set[str(m)] = copy.deepcopy(discords)
        if (is_statistics):
            statistics_set[str(m)] = copy.deepcopy(drag_statistics)
    
    for m in range(minL+5, maxL+1):
            
        mu = np.mean([discords_set[str(m_i)]['distances'][0] for m_i in range(m-5, m)])
        sigma = np.std([discords_set[str(m_i)]['distances'][0] for m_i in range(m-5, m)])
        r = mu - 2 * sigma

        discords['indices'] = (-np.ones((topK))).tolist()
        discords['distances'] = np.full((topK), -np.inf).tolist()
        discords['mp'] = np.full(len(ts), -np.inf, dtype=np.float64)   

        print(f"===== m = {m} =====")
        while (discords['distances'][topK-1] == -np.inf):
            print(f"r = {r}")
            if (is_statistics):
                drag_discords, drag_times, drag_statistics = DRAG(ts, m=m, r=r, is_statistics=is_statistics)
            else:
                drag_discords, drag_times = DRAG(ts, m=m, r=r)

            times['preprocessing_time'] += drag_times['preprocessing_time']
            times['selection_time'] += drag_times['selection_time']
            times['refinement_time'] += drag_times['refinement_time']
            
            discords_count = len(drag_discords['indices'])
            if (discords_count < topK):
                r = r - sigma
                continue
            else:
                discords['indices'] = drag_discords['indices'][0:topK]
                discords['distances'] = drag_discords['distances'][0:topK]
                discords['mp'][:(n-m+1)] = drag_discords['mp']
            
        discords_set[str(m)] = copy.deepcopy(discords)
        if (is_statistics):
            statistics_set[str(m)] = copy.deepcopy(drag_statistics)
    
    print("Finish MERLIN")

    if (is_statistics):
        return discords_set, times, statistics_set
    else:
        return discords_set, times