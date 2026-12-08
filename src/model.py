"""Peak extraction, carrier eligibility and exact spectral multicast scheduling."""
from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

def resonances(power, wavelength, prominence=3):
    # All distances, widths and windows below refer to the common 10-pm grid.
    signal = median_filter(power,size=3,mode='nearest')
    locations,_ = find_peaks(-signal,prominence=prominence,wlen=201,
                             distance=200,width=(1,80))
    peaks = wavelength[locations]
    if peaks.size == 0:
        return peaks
    separation = np.abs(peaks[:,None]-peaks)
    supported = np.zeros_like(separation,dtype=bool)
    for order in range(1,5):
        supported |= (separation >= order*6300) & (separation <= order*7300)
    return peaks[supported.any(axis=1)]

def grid(spacing_ghz):
    freq = 193100 + spacing_ghz*np.arange(-200,201)
    waves = 299792458000 / freq  # picometres for GHz
    waves = waves[(waves>=1540000)&(waves<=1560000)]
    # Common priority for otherwise tied choices: nearest to 1550 nm, then shorter.
    return np.asarray(sorted(waves,key=lambda v:(abs(v-1550000),v)))

def margins(peaks, carriers, budget):
    if len(peaks)==0:
        return np.full(len(carriers),-np.inf)
    shift = carriers[None,:]-peaks[:,None]
    return np.minimum(shift,budget-shift).max(axis=0)

def masks(allowed):
    weights = 1 << np.arange(allowed.shape[0])
    return tuple(map(int,weights@allowed))

def cover(allowed):
    """Exact set cover; choose lexicographically earliest optimal carrier tuple."""
    cols=masks(allowed)
    all_rows=(1<<allowed.shape[0])-1
    if np.bitwise_or.reduce(cols)!=all_rows:
        return None
    # An identical mask at higher index cannot improve the fixed tie priority.
    unique={}
    for k,bits in enumerate(cols):
        if bits and bits not in unique: unique[bits]=k
    choices=[[ (b,k) for b,k in unique.items() if b&(1<<r)] for r in range(allowed.shape[0])]
    @lru_cache(None)
    def visit(left):
        if left==0: return ()
        pivot=min((r for r in range(allowed.shape[0]) if left&(1<<r)),key=lambda r:len(choices[r]))
        options=[]
        for bits,k in choices[pivot]:
            tail=visit(left & ~bits)
            options.append(tuple(sorted((k,)+tail)))
        return min(options,key=lambda seq:(len(seq),seq))
    return visit(all_rows)

def greedy(allowed):
    cols=masks(allowed)
    left=(1<<allowed.shape[0])-1
    selected=[]
    while left:
        k=max(range(len(cols)),key=lambda c:(left&cols[c]).bit_count())
        if not left&cols[k]:return None
        selected.append(k)
        left &= ~cols[k]
    return tuple(sorted(selected))

def safe_cover(m,base):
    if base is None: return None
    # Feasibility with |base| slots is monotone as the admissible margin rises.
    levels=np.unique(m[m>=0])
    lo,hi=0,len(levels)
    while lo+1<hi:
        mid=(lo+hi)//2
        schedule=cover(m>=levels[mid])
        if schedule is not None and len(schedule)<=len(base): lo=mid
        else: hi=mid
    schedule=cover(m>=levels[lo])
    assert len(schedule)==len(base)
    return schedule

def assignment(m,schedule):
    col=np.asarray(schedule,dtype=int)
    return col[np.argmax(m[:,col],axis=1)]

def brute(allowed):
    """Independent enumeration used for small-instance verification."""
    for size in range(1,min(allowed.shape)+1):
        for sel in combinations(range(allowed.shape[1]),size):
            if allowed[:,sel].any(axis=1).all(): return sel
    return None
