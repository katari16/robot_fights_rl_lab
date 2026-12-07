"""Paired contact-rate comparisons, with bout exposure included in resampling."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from compare import checkpoint_path


def paired_rates(baseline, candidate, samples=10000, seed=19002):
    """Arrays per seed: clusters x [left hits, right hits, seconds]."""
    rng=np.random.default_rng(seed)
    bs=np.zeros((samples,3));cs=np.zeros_like(bs)
    for b,c in zip(baseline,candidate):
        if b.shape!=c.shape or b.shape[1]!=3:
            raise ValueError('Paired clusters must have equal shape and three columns')
        draws=rng.integers(len(b),size=(samples,len(b)))
        bs+=b[draws].sum(1);cs+=c[draws].sum(1)
    if np.any(bs[:,2]<=0) or np.any(cs[:,2]<=0):
        raise ValueError('Every resample needs positive exposure')
    delta=cs[:,:2]/cs[:,2,None]-bs[:,:2]/bs[:,2,None]
    return np.quantile(delta,[.025,.975],axis=0).T.tolist()


def compare(folder, baseline):
    data=defaultdict(dict)
    for path in folder.glob('*/report.json'):
        report=json.loads(path.read_text())
        if report['censored']:raise ValueError('Do not compare censored first bouts')
        side=report['candidate_side'];name=checkpoint_path(report['checkpoint'])
        for bout in json.loads(path.with_name('first_bouts.json').read_text()):
            hand=bout['hand_sums'][side]
            key=(report['seed'],bout['env'],report['opponent'],side)
            if key in data[name]:raise ValueError('Duplicate matchup record')
            data[name][key]=np.array([hand[0][1],hand[1][1],bout['seconds']],dtype=float)
    baseline=checkpoint_path(baseline)
    control=data[baseline]
    output=[]
    for name,records in sorted(data.items()):
        if records.keys()!=control.keys():raise ValueError('Different starting scenarios')
        c=defaultdict(lambda:np.zeros(3));b=defaultdict(lambda:np.zeros(3))
        for key in sorted(control):
            c[key[:2]]+=records[key];b[key[:2]]+=control[key]
        seeds=sorted(set(k[0] for k in c))
        ba=[np.stack([b[k] for k in sorted(b) if k[0]==s]) for s in seeds]
        ca=[np.stack([c[k] for k in sorted(c) if k[0]==s]) for s in seeds]
        total=sum(c.values());ref=sum(b.values())
        bounds=paired_rates(ba,ca)
        output.append(dict(checkpoint=name,bouts=len(records),seconds=float(total[2]),
                           hands={hand:dict(landed=int(total[i]),landed_per_second=float(total[i]/total[2]),
                                            difference=float(total[i]/total[2]-ref[i]/ref[2]),difference_95=bounds[i])
                                  for i,hand in enumerate(('left','right'))}))
    return dict(baseline=baseline,method='10000 paired bootstrap draws within seeds. Each starting-environment cluster retains both opponents/sides. Resample contact counts and completed-bout durations together, then compute pooled contacts per second.',candidates=output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--baseline',type=Path,required=True)
    args=p.parse_args();result=compare(args.folder,args.baseline)
    (args.folder/'strikes.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
