"""Sensitivity of paired comparisons to fresh streams. No network requests.
From derived data: python independent_controls.py R215
From matching reference .npz snapshots: add --snapshots DIRECTORY --out NEW_PATH.csv
"""
import os
import tempfile
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ.setdefault("NUMBA_CACHE_DIR",os.path.join(tempfile.gettempdir(),"nz"))
import argparse, concurrent.futures, csv, hashlib, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
from paired_decisions import paired


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def seed(city,kind,j,role):
    key=f"road-pairs-v1|{city}|{kind}|{j}|{role}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8],"big")


def plan(release):
    d=release/"data"
    rows=[r for r in read(d/"source_registry.csv") if r["cohort"]=="reference" and r["domain"]=="road"]
    assert len(rows)==len(set(x['input_hash'] for x in rows))==71
    jobs=[]
    for r in sorted(rows,key=lambda x:x['instance']):
        for kind,m in [('degree',4),('connected',2)]:
            for j in range(m):
                city=r['instance']
                jobs.append(dict(instance=city,kind=kind,replicate=j,input_hash=r['input_hash'],
                    swap_seed=seed(city,kind,j,'swap'),repair_seed=seed(city,kind,j,'repair') if kind=='connected' else '',
                    seed=seed(city,kind,j,'order'),snapshot_name=r['snapshot_name'],snapshot_sha256=r['snapshot_sha256']))
    streams=[int(x[k]) for x in jobs for k in ['swap_seed','repair_seed','seed'] if x[k]!='']
    streams.extend(x['seed']+7919 for x in jobs)
    assert len(streams)==len(set(streams)) and min(streams)>2**32
    return jobs


def simulate(args):
    release,snapshots,j=args
    sys.path.insert(0,str(release/'scripts'))
    import networkx as nx
    from graph_helpers import graph_hash, connect_components_by_degree_preserving_switches
    from canonical_percolation import estimate
    p=snapshots/j['snapshot_name']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==j['snapshot_sha256']
    with np.load(p,allow_pickle=False) as a:
        n=int(a['n_nodes'])
        e=a['edges']
    assert graph_hash(n,e)==j['input_hash']
    g=nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(e)
    assert g.number_of_edges()==len(e)
    nx.double_edge_swap(g,nswap=2*len(e),max_tries=40*len(e),seed=j['swap_seed'])
    if j['kind']=='connected':
        connect_components_by_degree_preserving_switches(g,j['repair_seed'])
        assert nx.is_connected(g)
    rewired=np.array(list(g.edges()),dtype=np.int64)
    assert np.array_equal(np.bincount(e.ravel(),minlength=n),np.bincount(rewired.ravel(),minlength=n))
    vals,_=estimate(n,rewired,n_orders=256,n_bootstrap=1000,seed=j['seed'],step=.0025)
    return {**j,'realization_hash':graph_hash(n,rewired),'degree_sequence_exact':True,
            **{k:vals[k] for k in ['pc','pc_low','pc_high','n_orders','n_bootstrap','p_step']}}


def summarize(release,rows):
    d=release/'data'
    observe=read(d/'observed.csv')
    orig={r['input_hash']:r for r in observe if r['domain']=='road'}
    assert len(orig)==71
    lookup={(x['kind'],x['instance'],x['replicate']):x for x in plan(release)}
    assert len(rows)==len(lookup)
    tables={'observed':observe,'null_degree':[],'null_connected':[]}
    previous=[x for kind in ('degree','connected') for x in read(d/('null_'+kind+'.csv'))]
    known={x['realization_hash'] for x in previous}
    assert len(previous)==len(known) and known.isdisjoint(r['realization_hash'] for r in rows)
    for x in rows:
        job=lookup.pop((x['kind'],x['instance'],int(x['replicate'])))
        assert all(str(x[k])==str(v) for k,v in job.items())
        assert int(x['n_orders'])==256 and int(x['n_bootstrap'])==1000 and float(x['p_step'])==.0025
        # The new table contains only direct calculations. It has no predictor fields.
        assert orig[x['input_hash']]['instance']==x['instance']
        tables['null_'+x['kind']].append(x)
    out=paired(tables.__getitem__,predictor_columns=False)
    old=Counter(x['seed'] for x in previous)
    order_seeds=set(map(int,old))
    out['original_order_bootstrap_overlap']=sorted(order_seeds & {s+7919 for s in order_seeds})
    shared=set(old)&{r['seed'] for r in observe}
    out['original_control_seeds_also_in_reference']=[
        {'seed':v,'control':[x['instance'] for x in previous if x['seed']==v],
         'reference':[r['instance'] for r in observe if r['seed']==v]} for v in sorted(shared)]
    out['all_realizations_distinct']=True
    out['original_control_streams']={'jobs':len(previous),'distinct':len(old),'multiplicities':dict(Counter(old.values()))}
    return out


def main():
    if not __debug__: raise SystemExit("Run without -O")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('release',type=Path)
    parser.add_argument('--snapshots',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    opt=parser.parse_args()
    release=opt.release.resolve()
    if opt.snapshots:
        if not opt.out or opt.out.exists():raise ValueError("Specify a new CSV path")
        jobs=plan(release)
        with concurrent.futures.ProcessPoolExecutor(max_workers=opt.workers) as pool:
            pending=[pool.submit(simulate,(release,opt.snapshots,j)) for j in jobs]
            rows=[]
            for f in concurrent.futures.as_completed(pending):
                rows.append(f.result())
                if len(rows)%50==0:print(len(rows),"simulated",file=sys.stderr,flush=True)
        rows.sort(key=lambda r:(r['instance'],r['kind'],r['replicate']))
        summary=summarize(release,rows)
        with opt.out.open('x',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    else:
        if opt.out:raise ValueError("Output is only available for simulations")
        summary=summarize(release,read(Path(__file__).with_name('new_control_peaks.csv')))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
