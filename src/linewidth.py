"""Evaluate centered finite-width windows on the measured through-port deficit."""
from itertools import combinations
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.io import loadmat
from analyze import D, R, groups
from frontier import get_peaks
from model import grid

C_PM_GHZ = 299792458000.
WIDTHS = [0, 5, 10, 15, 20, 25]
BRACKETS = ['inner', 'interpolated', 'outer']

def measure(wave, power, center):
    """Distances to the half-deficit crossings, with raw-sample brackets (pm)."""
    step = int(wave[1] - wave[0])
    i = int(np.searchsorted(wave, center))
    half = 550 // step
    if i < half or len(wave)-i <= half or wave[i] != center:
        return np.full(6, np.nan)
    offsets = wave[i-half:i+half+1]-center
    linear = 10**(power[i-half:i+half+1]/10)
    left = np.median(linear[(offsets>=-550)&(offsets<=-300)])
    right = np.median(linear[(offsets>=300)&(offsets<=550)])
    continuum = np.interp(offsets,[-425,425],[left,right])
    deficit = 1-linear/continuum
    target = deficit[half]/2
    if not np.isfinite(target) or target <= 0:
        return np.full(6,np.nan)
    result = []
    for side in [deficit[half::-1],deficit[half:]]:
        outside = np.flatnonzero(side[1:]<=target)
        if not len(outside):return np.full(6,np.nan)
        j=int(outside[0])
        fraction=(side[j]-target)/(side[j]-side[j+1])
        result.append(np.array([j,j+fraction,j+1])*step)
    return np.r_[result[0],result[1]]

def width_ghz(carrier, left, right):
    return 2*np.minimum(C_PM_GHZ/(carrier-left)-C_PM_GHZ/carrier,
                        C_PM_GHZ/carrier-C_PM_GHZ/(carrier+right))

def group_ranges(required_shifts, carrier_pairs):
    """Minimum tuning for one carrier or any two different carriers."""
    single = required_shifts.max(axis=0).min()
    demand = np.minimum(required_shifts[:, carrier_pairs[:, 0]],
                        required_shifts[:, carrier_pairs[:, 1]])
    pair = demand.max(axis=0).min()
    assert pair <= single
    return single, pair

def run():
    index = pd.read_csv(D/'spectra_index.csv',dtype={'site':str})
    data = np.load(D/'spectra.npz')
    wavelength,power=data['wavelength_pm'],data['power']
    peaks = get_peaks()
    carrier = grid(100)
    pairs = np.asarray(list(combinations(range(len(carrier)),2)))
    first = index[(index.platform=='A1')|((index.scan==1)&(index.scan_start_pm==1480000))]
    modal,summary,frontiers=[],[],[]
    crossing_frontiers = []
    for (platform,die),frame in first.groupby(['platform','die']):
        frame=frame.sort_values('site').reset_index(drop=True)
        members=groups(frame,8,'local')
        eligible=np.zeros((len(BRACKETS),len(WIDTHS),len(frame),len(carrier)),bool)
        required_shift=np.full((len(WIDTHS),len(frame),len(carrier)),np.inf)
        crossing_shifts = np.full((len(BRACKETS), len(frame), len(carrier)), np.inf)
        for i,row in enumerate(frame.itertuples()):
            for center in peaks[row.row]:
                shift=carrier-center
                can_tune=(shift>=0)&(shift<=1000)
                bounds=measure(wavelength,power[row.row],center)
                modal.append([platform,die,row.site,center,*bounds])
                red=np.where(shift>=0,shift,np.inf)
                required_shift[0,i]=np.minimum(required_shift[0,i],red)
                for j in range(len(BRACKETS)):
                    # The zero-width reference uses the original spectrum catalogue.
                    eligible[j,0,i]|=can_tune
                    widths=width_ghz(carrier,bounds[j],bounds[j+3])
                    crossing_shifts[j, i] = np.minimum(crossing_shifts[j, i],
                                                       np.where(widths >= 10, red, np.inf))
                    for k,required in enumerate(WIDTHS[1:],1):
                        eligible[j,k,i]|=can_tune&(widths>=required)
                        if j==1:
                            required_shift[k,i]=np.minimum(required_shift[k,i],np.where(widths>=required,red,np.inf))
        assert np.all(eligible[0]<=eligible[1]) and np.all(eligible[1]<=eligible[2])
        assert not (eligible[:,1:] & ~eligible[:,:-1]).any()
        for j,bracket in enumerate(BRACKETS):
            for k,required in enumerate(WIDTHS):
                mask=eligible[j,k][members]
                one=mask.all(axis=1).any(axis=1)
                any_schedule=mask.any(axis=2).all(axis=1)
                two=(mask[:,:,pairs[:,0]]|mask[:,:,pairs[:,1]]).all(axis=1).any(axis=1)
                assert np.all(one<=two) and np.all(two<=any_schedule)
                summary.append([platform,die,required,bracket,len(frame),
                                int(one.sum()),int(two.sum()),int(any_schedule.sum())])
        for k,required in enumerate(WIDTHS):
            for anchor,g in enumerate(members):
                need=required_shift[k,g]
                b1, b2 = group_ranges(need, pairs)
                frontiers.append([platform,die,anchor,required,b1,b2])
        np.testing.assert_array_equal(crossing_shifts[BRACKETS.index('interpolated')],
                                      required_shift[WIDTHS.index(10)])
        for j, crossing in enumerate(BRACKETS):
            for anchor, group in enumerate(members):
                single, pair = group_ranges(crossing_shifts[j, group], pairs)
                crossing_frontiers.append((platform, die, anchor, crossing, single, pair))
    crossing_columns = ['platform', 'die', 'anchor', 'crossing', 'one_pm', 'two_pm']
    pd.DataFrame(crossing_frontiers, columns=crossing_columns).to_csv(
        R / 'crossing_frontiers_10ghz.csv', index=False)
    frontier=pd.DataFrame(frontiers,columns=['platform','die','anchor','width_ghz','one_pm','two_pm'])
    frontier.to_csv(R/'width_frontiers.csv',index=False)
    primary=pd.read_csv(R/'inverse_budgets.csv').query("group=='local'")
    matched=frontier.query("width_ghz==0").merge(primary,on=['platform','die','anchor'],validate='one_to_one')
    np.testing.assert_allclose(matched[['one_pm_x','two_pm_x']],matched[['one_pm_y','two_pm_y']])
    cols=['left_inner','left_interpolated','left_outer','right_inner','right_interpolated','right_outer']
    pd.DataFrame(modal,columns=['platform','die','site','center_pm',*cols]).to_csv(R/'notch_half_widths.csv',index=False)
    outcomes=pd.DataFrame(summary,columns=['platform','die','width_ghz','crossing','requests','one','two','any_schedule'])
    outcomes.to_csv(R/'width_service.csv',index=False)
    base=pd.read_csv(R/'extraction_checks.csv').query("extractor=='reference'").sort_values(['platform','die'])
    origin=outcomes.query("crossing=='interpolated' and width_ghz==0").sort_values(['platform','die'])
    np.testing.assert_array_equal(base[['one','two','admitted']],origin[['one','two','any_schedule']])
    comparison=[]
    repeats=index[index.scan==2]
    with ZipFile(D/'raw'/repeats.archive.iloc[0]) as archive:
        for row in repeats.itertuples():
            native=loadmat(BytesIO(archive.read(row.member)),squeeze_me=True,struct_as_record=False)['scandata']
            wave=np.rint(native.wavelength*1e12).astype(int)
            assert np.all(np.diff(wave)==1)
            for center in peaks[row.row]:
                if not 1540000<=center<=1560000:continue
                pair=[]
                for w,p in [(wavelength,power[row.row]),(wave,native.power)]:
                    bounds=measure(w,p,center)
                    pair.append(width_ghz(center,bounds[1],bounds[4]))
                comparison.append([row.die,row.site,center,*pair])
    pd.DataFrame(comparison,columns=['die','site','center_pm','ten_pm_ghz','one_pm_ghz']).to_csv(R/'width_resolution.csv',index=False)

if __name__=='__main__':run()
