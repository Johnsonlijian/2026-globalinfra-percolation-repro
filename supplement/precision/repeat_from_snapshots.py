"""Optional rerun from matching, locally held .npz graphs. See README.md."""
import os, tempfile
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(),"nz"))
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import sys,csv,zipfile,hashlib,json,platform,argparse,time,concurrent.futures
import numpy as np
from datetime import datetime,timezone
import scipy,networkx,numba

def hashbytes(b):
    return hashlib.sha256(b).hexdigest()
def array_hash(a):
    a=np.ascontiguousarray(a,dtype='<i8')
    return hashbytes(np.asarray(a.shape,dtype='<i8').tobytes()+a.tobytes())
def readcsv(b):
    return list(csv.DictReader(b.decode('utf-8-sig').splitlines()))
def savecsv(f,rows):
    with f.open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
def stamp():
    return datetime.now(timezone.utc).isoformat()
def graph(path,r,check=True):
    assert hashbytes(path.read_bytes())==r['stage_file_sha256']
    with np.load(path,allow_pickle=False) as z:
        n=int(z['n_nodes'])
        e=z['edges']
    assert (n,len(e))==(int(r['n_nodes']),int(r['n_edges']))
    assert e.ndim==2 and e.shape[1]==2 and e.min()>=0 and e.max()<n
    assert not np.any(e[:,0]==e[:,1])
    assert array_hash(e)==r['ordered_edges_sha256']
    if check:
        a=np.sort(e.astype('<i8'),axis=1)
        a=a[np.lexsort((a[:,1],a[:,0]))]
        assert np.all(np.any(a[1:]!=a[:-1],axis=1))
        assert hashbytes(np.asarray([n],dtype='<i8').tobytes()+a.tobytes())==r['graph_sha256']
    return n,e
def compute(job,out,norders=8192):
    sys.path.insert(0,str(out))
    import canonical_percolation as cp
    assert Path(cp.__file__).resolve()==(out/'canonical_percolation.py').resolve()
    seed=job['estimator_seed']
    cache=out/f'{seed}_{norders}.json'
    if cache.exists(): raise FileExistsError(cache)
    n,e=graph(Path(job['path']),job)
    started=stamp()
    t=time.perf_counter()
    values,arrays=cp.estimate(n,e,n_orders=norders,n_bootstrap=1000,seed=seed,step=.0025)
    elapsed=time.perf_counter()-t
    assert abs(float(job['exact_endpoint_slope'])-values['exact_endpoint_slope'])<1e-12
    assert int(job['largest_component_bridges'])==values['largest_component_bridges']
    assert len(arrays['grid'])==401 and values['n_orders']==norders and len(arrays['bootstrap_pc'])==1000
    draws,counts=np.unique(np.rint(arrays['bootstrap_pc']*400).astype(int),return_counts=True)
    assert np.allclose(arrays['bootstrap_pc']*400,np.rint(arrays['bootstrap_pc']*400))
    result={k:job[k] for k in ('graph','seed','stage_index','graph_sha256','estimator_seed')}
    result.update(bootstrap_seed=seed+7919,started_utc=started,elapsed_seconds=round(elapsed,3),**values,grid_counts=dict(zip(draws.tolist(),counts.tolist())))
    cache.write_text(json.dumps(result,indent=2,default=lambda x:x.item()),encoding='utf-8')
    print('complete',seed,norders,round(elapsed,2),'seconds',flush=True)
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--release',type=Path,required=True)
    ap.add_argument('--graphs',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--run',action='store_true',help='simulate after checking the inputs')
    ap.add_argument('--workers',type=int,default=4,help='number of simulation processes')
    args=ap.parse_args()
    if not __debug__: raise SystemExit('Keep Python assertions enabled.')
    out=args.out.resolve()
    out.mkdir(exist_ok=False,parents=True)
    here=Path(__file__).resolve().parent
    code=(args.release/'scripts/canonical_percolation.py').read_bytes()
    assert hashbytes(code)=='2a5869671fbab234b68d3537e2e0ce2b72eadfec085090ac29c7195fb8fa112c'
    (out/'canonical_percolation.py').write_bytes(code)
    audit=readcsv((here/'input_audit.csv').read_bytes())
    # Derive the design solely from snapshot metadata. Never read outcome tables.
    assert len(audit)==18
    design=[]
    for city in sorted({r['graph'] for r in audit}):
        rows=[r for r in audit if r['graph']==city]
        base,end=[sorted((r for r in rows if r['stage_index']==step),key=lambda r:int(r['seed'])) for step in ('0','3')]
        assert len(base)==len(end)==len({r['seed'] for r in base})==3
        assert [r['seed'] for r in base]==[r['seed'] for r in end]
        assert all(len({r[k] for r in base})==1 for k in ('stage_file_sha256','ordered_edges_sha256','graph_sha256'))
        design.extend([base[0],*end])
    assert len(design)==len({r['graph_sha256'] for r in design})==12
    need={r['stage_file_sha256']:r for r in audit}
    paths={}
    for p in args.graphs.resolve().rglob('*.npz'):
        h=hashbytes(p.read_bytes())
        if h in need: paths[h]=p.resolve()
    jobs=[]
    for i,row in enumerate(design):
        key=row['stage_file_sha256']
        if key not in paths: raise ValueError('Missing snapshot with SHA-256 '+key)
        graph(paths[key],row)
        jobs.append({**row,'estimator_seed':2026121200+i,'path':str(paths[key])})
    assert len(jobs)==12
    print('Validated 12 graph files, edge orders and topologies')
    if args.run:
        t=time.perf_counter()
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(compute,j,out) for j in jobs]
            records=[f.result() for f in futures]
        rows=[]
        for r in records:
            counts=r.pop('grid_counts')
            for g,c in counts.items():
                rows.append(dict(estimator_seed=r['estimator_seed'],grid_index=int(g),count=c))
        savecsv(out/'high_order_estimates.csv',records)
        savecsv(out/'high_order_counts.csv',rows)
        print('wall seconds',time.perf_counter()-t)
if __name__=='__main__':
    main()
