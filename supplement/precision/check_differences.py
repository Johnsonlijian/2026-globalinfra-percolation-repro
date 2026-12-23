"""Reconstruct the original and higher-order peak-difference intervals from aggregate counts alone.

python check_differences.py --release path/to/R215/data --results path/to/derived
where the results directory contains high_order_estimates.csv and high_order_counts.csv.
An R215 ZIP containing a data/ directory can replace the --release directory argument.
Requires Python 3.10+ and NumPy; no raw network data.
"""
from pathlib import Path
import numpy as np, csv, zipfile, argparse, collections

def rows(path,filename):
    if path.is_dir():
        raw=(path/filename).read_bytes()
    else:
        with zipfile.ZipFile(path) as z:
            names=[n for n in z.namelist() if ('/'+n).endswith('/data/'+filename)]
            if len(names)!=1: raise ValueError('Missing or ambiguous release table: '+filename)
            raw=z.read(names[0])
    return list(csv.DictReader(raw.decode('utf-8-sig').splitlines()))

def count_table(rows,fields):
    d=collections.defaultdict(dict)
    for r in rows:
        key=tuple(r[k] for k in fields)
        g=int(r['grid_index'])
        assert g not in d[key] and 0<=g<=400 and int(r['count'])>0
        d[key][g]=int(r['count'])
    assert all(sum(v.values())==1000 for v in d.values())
    return {k:np.repeat(list(v.keys()),list(v.values())) for k,v in d.items()}

def quantiles(a,b):
    assert a.size==b.size==1000
    # Exact multiset of the 1,000 x 1,000 product of the two empirical distributions.
    q=np.quantile((np.subtract.outer(a,b)).ravel()/400,[.025,.975],method='linear')
    # Independent check via weighted integer-grid differences and a cumulative sum.
    qa=np.bincount(a,minlength=401)
    qb=np.bincount(b,minlength=401)
    weights=np.convolve(qa,qb[::-1])
    assert weights.sum()==1000000
    rank=np.array([.025,.975])*(weights.sum()-1)
    low=np.searchsorted(weights.cumsum(),np.floor(rank),side='right')
    high=np.searchsorted(weights.cumsum(),np.ceil(rank),side='right')
    confirm=((low-400)+(high-low)*(rank-np.floor(rank)))/400
    assert np.allclose(q,confirm,atol=1e-11,rtol=0)
    return q

def main():
    if not __debug__:raise SystemExit('Run without -O')
    p=argparse.ArgumentParser()
    p.add_argument('--release',type=Path,required=True)
    p.add_argument('--results',type=Path,required=True)
    args=p.parse_args()
    result=reconstruct(args.release,args.results)
    target=args.results/'precision_differences.csv'
    if target.exists():
        compare(result,rows(args.results,target.name))
    else:
        with target.open('x',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=result[0])
            w.writeheader()
            w.writerows(result)
    for row in result:print(row)
    print('Reconstructed 27 original and 9 higher-order intervals; checked by convolution.')

def compare(result, supplied):
    def index(row):return row['graph'],int(row['seed'])
    lookup={index(r):r for r in supplied}
    assert len(lookup)==len(supplied)==len(result)
    for row in result:
        other=lookup.pop(index(row))
        assert set(row)==set(other)
        for key,v in row.items():
            if key in ('graph','contains_zero'):
                assert str(v)==str(other[key]),(index(row),key)
            else:
                assert abs(float(v)-float(other[key]))<1e-11,(index(row),key)
    assert not lookup

def reconstruct(release,results):
    if not __debug__:raise SystemExit('Run without -O')
    old=rows(release,'length_control.csv')
    diffs=rows(release,'local_difference_ranges.csv')
    orig={(r['graph'],r['seed'],r['stage_index']):r for r in old}
    assert len(orig)==36 and len(diffs)==36
    c=count_table(rows(release,'local_bootstrap_peak_counts.csv'),('graph','seed','stage_index'))
    idx=lambda r:(r['graph'],r['seed'],r['stage_index'])
    assert len(old)==len(orig) and set(orig)==set(map(idx,diffs))==set(c)
    assert all({k[2] for k in orig if k[:2]==g}==set('0123') for g in {k[:2] for k in orig})
    ids={idx(r):r['stage_estimator_seed'] for r in diffs}
    assert len(set(ids.values()))==len(ids)
    for r in rows(release,'local_bootstrap_peak_counts.csv'):
        assert ids[idx(r)]==r['estimator_seed'] and abs(float(r['p'])-int(r['grid_index'])/400)<1e-11
    for r in diffs:
        assert ids[(*idx(r)[:2],'0')]==r['baseline_estimator_seed']
        assert np.allclose([float(r['pc']),float(r['baseline_pc'])],
                           [float(orig[k]['pc']) for k in (idx(r),(*idx(r)[:2],'0'))],rtol=0,atol=1e-11)
    old_endpoints={}
    for r in diffs:
        key=(r['graph'],r['seed'],r['stage_index'])
        base=(*key[:2],'0')
        if key==base:
            assert r['distribution']=='baseline_identity' and all(float(r[v])==0 for v in ['pc_shift','difference_low','difference_high'])
            continue
        assert r['distribution']=='empirical_independent_stage_product'
        low,high=quantiles(c[key],c[base])
        assert np.allclose([low,high],[float(r['difference_low']),float(r['difference_high'])],atol=1e-10,rtol=0)
        assert np.isclose(float(r['pc_shift']),float(orig[key]['pc'])-float(orig[base]['pc']))
        if key[-1]=='3':
            old_endpoints[key[:2]]=dict(original_shift=round(float(r['pc_shift']),10),original_low=low,original_high=high)
    assert len(old_endpoints)==9
    high=rows(results,'high_order_estimates.csv')
    high_c=count_table(rows(results,'high_order_counts.csv'),('estimator_seed',))
    assert len(high)==len(high_c)==12
    design=[]
    for city in sorted({k[0] for k in orig}):
        seeds=sorted({k[1] for k in orig if k[0]==city},key=int)
        assert len(seeds)==3
        design.append((city,seeds[0],'0'))
        design.extend((city,s,'3') for s in seeds)
    assert len(design)==len(high)==len({r['graph_sha256'] for r in high})
    key_of=lambda r:(r['graph'],r['seed'],r['stage_index'])
    assert {key_of(r):int(r['estimator_seed']) for r in high}=={k:2026121200+i for i,k in enumerate(design)}
    assert set(high_c)=={(r['estimator_seed'],) for r in high}
    result=[]
    for r in high:
        key=(r['graph'],r['seed'],r['stage_index'])
        assert r['graph_sha256']==orig[key]['graph_sha256']
        assert int(r['n_orders'])==8192 and int(r['n_bootstrap'])==1000 and float(r['p_step'])==.0025
        assert int(r['estimator_seed'])+7919==int(r['bootstrap_seed'])
        boot=high_c[(r['estimator_seed'],)]
        assert np.allclose(np.quantile(boot/400,[.025,.975]),[float(r['pc_low']),float(r['pc_high'])],atol=1e-10,rtol=0)
        if key[-1]=='0':
            continue
        assert key[-1]=='3'
        base,=[b for b in high if b['graph']==key[0] and b['stage_index']=='0']
        assert base['graph_sha256']==orig[(*key[:2],'0')]['graph_sha256']
        lo,hi=quantiles(boot,high_c[(base['estimator_seed'],)])
        delta=round(float(r['pc'])-float(base['pc']),10)
        result.append(dict(graph=key[0],seed=key[1],**old_endpoints[key[:2]],baseline_estimator_seed=base['estimator_seed'],
                           terminal_estimator_seed=r['estimator_seed'],baseline_peak=float(base['pc']),terminal_peak=float(r['pc']),
                           shift=delta,low=lo,high=hi,contains_zero=bool(lo<=0<=hi)))
    assert len(result)==9
    return result
if __name__=='__main__':
    main()

