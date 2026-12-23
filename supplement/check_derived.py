"""Independent checks on the released scalar tables. Python 3.10+, NumPy.
Usage: python check_derived.py /path/to/reproduction-root > derived.json
No raw graphs or network connections required. No Monte Carlo runs here.
"""
from pathlib import Path
from statistics import mean
from collections import defaultdict, Counter
from math import ceil, comb, radians, cos, sin, asin, sqrt
from itertools import combinations
import csv, json, sys, platform
import numpy as np
from decision_weights import accepts
if not __debug__: raise SystemExit("Run without -O")

root = Path(sys.argv[1])
data = root / 'data'
out = {'python':platform.python_version(), 'numpy':np.__version__}
def get(name, folder=data):
    with (folder / (name+'.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))
def obj(name, folder=data):
    return json.loads((folder/(name+'.json')).read_text(encoding='utf-8-sig'))
def by(rows, key):
    d = defaultdict(list)
    for r in rows:
        d[r[key]].append(r)
    return dict(d)
def bounds(x):
    x=list(x)
    return [min(x), max(x)]
def each(rows, fn):
    return [fn(r) for r in rows]
def avg(rows, fn):
    return mean(each(rows, fn))
def val(r,key):
    return float(r[key])
def hat(r):
    return val(r,'pc_dimension')
def obs(r):
    return val(r,'pc')
def deg(r):
    return val(r,'pc_cebh')
def gap(r):
    return obs(r)-deg(r)
def abserr(r, fn=hat):
    return abs(obs(r)-fn(r))
def quantile(rows,k=None,fn=hat):
    if k is None: k = ceil((len(rows)+1)*.95)
    return sorted((abserr(r,fn),r['instance']) for r in rows)[k-1]
def decision(r, q, fn=hat, band=(.15,.55)):
    # Normalized length of the lower part of a band up to each cutoff.
    a,b=band
    def frac(x): return min(1.,max(0.,(x-a)/(b-a)))
    x,y=1-fn(r),1-obs(r)
    lo,hi=frac(x-q),frac(x+q)
    return dict(cover=int(abserr(r,fn)<=q), accept=lo, reject=1-hi, retain=lo+1-hi,
                fp=max(lo-frac(y),0.), ff=max(frac(y)-hi,0.),
                interior=int(a<=x-q and x+q<=b))
def summary(ds):
    m = {key:mean(d[key] for d in ds) for key in ds[0]}
    m.update(cover=sum(d['cover'] for d in ds), interior=sum(d['interior'] for d in ds),
             n=len(ds), conditional_fp=m['fp']/m['retain'],conditional_ff=m['ff']/m['retain'])
    return m
def report(rows,q,fn=hat,band=(.15,.55)):
    return summary([decision(r,q,fn,band) for r in rows])
ref,ext = get('observed'),get('external')
groups=by(ref,'domain')
roads=groups['road']
prior=[r for r in ext if r['instance'] in ['Stockholm','Cape Town']]
main=[r for r in ext if r not in prior]
q=quantile(roads)[0]
assert abs(q-obj('reference_calibration')['q95_rank'])<1.e-12
out['rank']=[]
for k in range(66,72):
    u,city=quantile(roads,k)
    out['rank'].append(dict(k=k,q=u,city=city,unclipped=1-2*u/.4,
                            primary=report(main,u),all21=report(ext,u),
                            outside=[r['instance'] for r in ext if abserr(r)>u]))
out['iid_illustrations']={'one_sided_upper_noncoverage':{n:1-.05**(1/n) for n in (19,21)},
  'tolerance_probability':sum(comb(71,k)*.95**k*.05**(71-k) for k in range(69))}
out['city']={r['instance']:dict(error=abserr(r),**decision(r,q)) for r in ext}
out['prior']=report(prior,q)
out['maximum_interval_distance_primary']=max(abs(val(r,key)-hat(r)) for r in main for key in ('pc_low','pc_high'))
out['regions']={reg:report(xs,q) for reg,xs in by(main,'macro_region').items()}
out['equal_region_primary_retention']=mean(m['retain'] for m in out['regions'].values())
if '--quick' in sys.argv: print(json.dumps(out, indent=2)); sys.exit(0)
# Macro-region and predictor checks use equal city weights except for
# power: within-family means first, then equal weight over source families.
regions={r['instance']:r['macro_region'] for r in get('road_regions')}
loo=[]; out['out_of_region']={}
for region in sorted(set(regions.values())):
    train=[r for r in roads if regions[r['instance']]!=region]
    held=[r for r in roads if regions[r['instance']]==region]
    u=quantile(train)[0]
    ds=[decision(r,u) for r in held]
    loo.extend(ds)
    out['out_of_region'][region]=dict(q=u,**summary(ds))
out['out_of_region']['total']=summary(loo)
offset=avg(roads,gap)
def shifted(r): return deg(r)+offset
out['offset']=dict(offset=offset,mae=avg(main,lambda r:abserr(r,shifted)),
    shared=report(main,q,shifted),own_q=quantile(roads,fn=shifted)[0],
    own=report(main,quantile(roads,fn=shifted)[0],shifted))
bands={'primary':(.15,.55),'lower':(.15,.35),'upper':(.35,.55),'full':(0.,1.)}
out['retention_bands']={tag:{n:report(xs,q,band=band) for n,xs in [('19',main),('21',ext)]}
                        for tag,band in bands.items()}
def junction(r): return val(r,'pc_junction_anchor')
def nb(r): return val(r,'pc_nonbacktracking')
def errors(xs,fn,band=(.15,.55)):
    ds=report(xs,0.,fn,band)
    return dict(mae=avg(xs,lambda r:abserr(r,fn)), signed=avg(xs,lambda r:obs(r)-fn(r)),
                fp=ds['fp'],ff=ds['ff'])
def famerr(families,fn,band=(.15,.55)):
    es=[errors(x,fn,band) for x in families]
    return {k:avg(es,lambda e:e[k]) for k in es[0]}
predictors={'CEBH':deg,'mean_degree':hat,'junction':junction,'leading_NB':nb}
families=by(groups['power'],'system_id')
out['domains']={}
for domain,xs in {**groups,'primary':main,'all21':ext}.items():
    us=list(families.values()) if domain=='power' else [[r] for r in xs]
    out['domains'][domain]=dict(n=len(xs),units=len(us),nodes=sum(int(r['n_nodes']) for r in xs),
        edges=sum(int(r['n_edges']) for r in xs),
        **{name:famerr(us,f) for name,f in predictors.items()})
def cost(xs,band):
    m,j=[famerr(xs,f,band) for f in [hat,junction]]
    num=m['ff']-j['ff'];den=j['fp']-m['fp']
    x=num/den if abs(den)>1.e-14 else None
    delta=num-den
    return dict(mean_degree=m,junction=j,delta_loss_at_one=delta,
                positive_crossover=x if x is not None and x>0 else None,
                preferred_at_one='tie' if abs(delta)<1.e-14 else
                ('mean_degree' if delta<0 else 'junction'))
out['power_cost']={k:cost(list(families.values()),band) for k,band in bands.items()}
out['power_loo']={fam:cost([rows for k,rows in families.items() if k!=fam],bands['primary'])
                  for fam in families}
out['reference']={'positive':sum(gap(r)>0 for r in ref),'min_gap':min(map(gap,ref)),
  'endpoint_count':sum(obs(r) in [0,1] for r in ref),
  'settings':sorted(set((r['n_orders'],r['p_step'],r['n_bootstrap']) for r in ref+ext)),
  'max_degree_prediction_diff':max(abs(hat(r)-int(r['n_nodes'])/int(r['n_edges'])) for r in ref+ext),
  'max_nb_prediction_diff':max(abs(nb(r)-1/val(r,'nb_spectral_radius')) for r in ref+ext)}
response=get('response_definition_check')
out['definitions']={}
for name in ['p_star_s1','p_peak_s2','p_peak_susceptibility','p_star_order_mean','p_star_order_median']:
    diffs=[val(r,name)-val(r,'h_deg') for r in response]
    out['definitions'][name]=dict(n=len(diffs),positive=sum(d>0 for d in diffs),
                                   min_gap=min(diffs),mean_gap=mean(diffs))
out['controls']={}
for kind in ['degree','connected']:
    xx=get('null_'+kind)
    averages={n:avg(rows,obs) for n,rows in by(xx,'instance').items()}
    changes=[obs(r)-averages[r['instance']] for r in roads]
    out['controls'][kind]=dict(n=len(xx),cities=len(averages),
       settings=dict(Counter(r['n_orders'] for r in xx)),
       meansigned=avg(roads,lambda r:averages[r['instance']]-deg(r)),
       meancontrast=mean(changes),mincontrast=min(changes),npositive=sum(c>0 for c in changes),
       endpoints=sum(obs(r) in [0,1] for r in xx),exact_deg=dict(Counter(r['degree_sequence_exact'] for r in xx)))
out['budgets']={}
for ladder,xs in by(get('control_ladders'),'ladder').items():
    out['budgets'][ladder]={}
    for key in ['orders','swap_multiplier']:
        for label,rows in by(xs,key).items():
            u=by(rows,'instance')
            out['budgets'][ladder][key+'_'+label]=dict(n=len(rows),cities=len(u),
                mean_signed=mean(avg(z,lambda r:val(r,'pc_control')-deg(r)) for z in u.values()))
# Exact convolution of the two empirical distributions on the integer grid.
def idx(r):
    return (r['graph'],r['seed'],int(r['stage_index']))
hist=defaultdict(lambda: np.zeros(401,dtype='int64'))
for r in get('local_bootstrap_peak_counts'):
    j=round(val(r,'p')*400)
    hist[idx(r)][j]+=int(r['count'])
given={idx(r):r for r in get('local_difference_ranges')}
def quant(cdf,u):
    x=u*(cdf[-1]-1)
    lo=int(x)
    a,b=cdf.searchsorted([lo,ceil(x)],side='right')
    return float((a+(x-lo)*(b-a)-400)/400)
stages=get('length_control')
stages_by_key={idx(r):r for r in stages}
local=[]; errors_max=0.
for r in stages:
    g,s,t=idx(r)
    if t==0: continue
    base=stages_by_key[g,s,0]
    cur,bas=hist[g,s,t],hist[g,s,0]
    assert cur.sum()==bas.sum()==1000
    cdf=np.convolve(cur,bas[::-1]).cumsum()
    low,high=quant(cdf,.025),quant(cdf,.975)
    table=given[g,s,t]
    errors_max=max(errors_max,abs(low-val(table,'difference_low')),abs(high-val(table,'difference_high')))
    local.append(dict(graph=g,seed=s,stage=t,base=obs(base),end=obs(r),change=obs(r)-obs(base),
        lo=low,hi=high,incl_zero=low<=0<=high,end_zero=high==0,
        attempts=int(r['attempts']),reached=r['target_reached'],
        delta_chi=val(r,'chi_added'),drift_pct=100*(val(r,'mean_length_ratio')-1),ks=val(r,'ks_length_statistic')))
out['local']={'delta_from_original_ranges':errors_max,'baseline_by_city':{
    g:dict(range=bounds(map(obs,xs)),hashes=len(set(r['graph_sha256'] for r in xs)))
    for g,xs in by([r for r in stages if int(r['stage_index'])==0],'graph').items()},
   'all_settings':sorted(set((r['n_orders'],r['p_step'],r['n_bootstrap']) for r in stages)),
   'all_invariants':dict(Counter(r['invariants_pass'] for r in stages))}
for t in range(1,4):
    v=[e for e in local if e['stage']==t]
    out['local'][str(t)]=dict(n=len(v),incl_zero=sum(e['incl_zero'] for e in v),
       hi_zero=sum(e['end_zero'] for e in v),n_positive=sum(e['change']>0 for e in v),
       n_zero=sum(e['change']==0 for e in v),target=dict(Counter(e['reached'] for e in v)),
       **{key:bounds(e[key] for e in v) for key in ['change','delta_chi','drift_pct','ks']})
out['local']['components_by_stage']={
    t:dict(n_components=bounds(int(r['connected_components']) for r in z),
           lcc_fraction=bounds(val(r,'largest_component_fraction') for r in z))
    for t,z in by(stages,'stage_index').items()}
out['local']['terminal']=[e for e in local if e['stage']==3]
# Distribution summaries and fixed-count scenario contrasts.
rw=get('windows')
diff=[(val(r,'pc_inner')-val(r,'pc_cebh_inner'))-(val(r,'pc_parent')-val(r,'pc_cebh_parent')) for r in rw]
out['windows']=dict(n=len(rw),n_pos=sum(val(r,'pc_inner')>val(r,'pc_cebh_inner') for r in rw),
    mean_absolute_change=mean(map(abs,diff)),maximum_absolute_change=max(map(abs,diff)))
radial=get('window_ring_diagnostic')
ri={(t['instance'],t['subset']):t for t in radial}
assert len(ri)==len(radial)==3*len(roads)
assert set(ri)=={(t['instance'],k) for t in roads for k in ('inner','annulus','outer_quartile')}
assert all(int(t['orders'])==2048 and abs(gap(t)-val(t,'gap_cebh'))<1.e-11 for t in radial)
assert len(rw)==len({t['instance'] for t in rw})==12
overlap=[]
for t in rw:
    z=ri[t['instance'],'inner']
    assert int(t['n_orders'])==int(z['orders']) and all(t[k]==z[k] for k in ('n_nodes','n_edges'))
    assert abs(val(t,'pc_cebh_inner')-deg(z))<1.e-11
    overlap.append(abs(val(t,'pc_inner')-obs(z)))
out['nested_overlap']=dict(n=len(overlap),different=sum(x>1.e-11 for x in overlap),
                           maximum_difference=max(overlap))
out['rings']={name:dict(n=len(z),signed=avg(z,gap),n_pos=sum(gap(r)>0 for r in z),
                        orders=sorted({int(t['orders']) for t in z}))
              for name,z in by(radial,'subset').items()}
sc=get('scenarios')
out['scenarios']={'graphs':len(set(r['input_hash'] for r in sc))}
for d,rows in by(sc,'domain').items():
    for name,z in by(rows,'scenario').items():
        values=[float(np.median([val(r,'auc_fractional')-val(r,'random_fixed_count_auc') for r in x]))
                for x in by(z,'instance').values()]
        out['scenarios'][d+'_'+name]=dict(n=len(values),median=float(np.median(values)),
                                         signed=mean(values),range=bounds(values))
out['additional_water']={r['instance']:dict(peak=obs(r),endpoint_count=int(r['bootstrap_endpoint_count']),
    nboots=int(r['n_bootstrap'])) for r in get('water_additional')}
out['spectral_max_difference']=max(val(r,'absolute_check_difference') for r in get('spectral_check'))
out['scigrid']=[dict(scope=r['scope'],crossing_pairs=int(r['crossing_pairs_chord']),
    cross_per_edge=int(r['crossing_pairs_chord'])/int(r['n_edges']),gap=gap(r),gap_mean=obs(r)-hat(r))
    for r in get('power_scigrid_de')]
def distribution(rows,key):
    xs=[val(r,key) for r in rows]
    return dict(n=len(xs),low=min(xs),median=float(np.median(xs)),high=max(xs))
rail,road=get('rail_geometry'),get('road_geometry')
out['geometry']=dict(rail_lcc_angle15=distribution(rail,'sensitivity_chi_lcc_angle15_projected'),
                     rail_angle15=distribution(rail,'sensitivity_chi_whole_angle15'),
                     rail=distribution(rail,'chi_whole_poly_projected'),
                     rail_lcc=distribution(rail,'sensitivity_chi_lcc_noangle'),
                     roads=distribution(road,'chi_poly'))
def ranks(xs):
    ar=np.array(xs)
    return (ar[:,None]>ar).sum(1)+.5*(ar[:,None]==ar).sum(1)+.5
def residual_rho(rows,x,controls):
    y='road_gap_fine'
    def finite(r):
        try: return all(np.isfinite(val(r,k)) for k in controls+[x,y])
        except ValueError: return False
    xs=[r for r in rows if finite(r)]
    def col(key): return ranks([val(r,key) for r in xs])
    Z=np.column_stack([np.ones(len(xs))]+[col(k) for k in controls])
    Q=np.eye(len(xs))-Z@np.linalg.pinv(Z)
    return dict(n=len(xs),rho=float(np.corrcoef(Q@col(x),Q@col(y))[0,1]))
controls=['mean_degree','log_edges','log_gdp']
out['geometry'].update(raw=residual_rho(road,'chi_poly',[]),adjusted=residual_rho(road,'chi_poly',controls),
   long=residual_rho(road,'chi_long',['chi_short']+controls),short=residual_rho(road,'chi_short',['chi_long']+controls))
out['geometry']['difference']=out['geometry']['long']['rho']-out['geometry']['short']['rho']
def distance(a,b):
    p,q=[radians(val(r,'geocode_lat')) for r in (a,b)]
    w=radians(val(a,'geocode_lon')-val(b,'geocode_lon'))
    return 2*6371.0088*asin(sqrt(sin((p-q)/2)**2+cos(p)*cos(q)*sin(w/2)**2))
prot=root/'protocol'
reg=[r for r in get('registry_public',prot) if r['selected'].lower()=='true']
out['protocol']=dict(frozen=obj('protocol_contract',prot)['frozen_utc'],
    lock=obj('calibration_lock',prot)['locked_utc'],n=len(reg),roles=dict(Counter(r['role'] for r in reg)),
    regions=dict(Counter(r['macro_region'] for r in reg)),start=min(r['started_utc'] for r in reg),
    completion=max(r['completed_utc'] for r in reg),base_timestamps=bounds(r['osm_base_timestamps_utc'] for r in reg),
    nearest_between_acquired=min((distance(a,b),a['city'],b['city']) for a,b in combinations(reg,2)))
out['protocol']['verification']=obj('verification',prot)
rts=obj('rts')
out['rts']=dict(peak=rts['pc'],mean_degree=rts['n_nodes']/rts['n_edges'],
                chi=rts['chi_chord'],crossing_pairs=round(rts['chi_chord']*rts['n_edges']))
# Verify design and data joins, independently of the signs of the results.
assert len(ref)==len({r['input_hash'] for r in ref})==91
assert len(roads)==71 and len(families)==6 and len(main)==19 and len(ext)==21
assert len({r['input_hash'] for r in ref+ext})==len(ref+ext)
assert all(m['n']==len(ref) for m in out['definitions'].values())
assert errors_max<1.e-10 and len(loo)==len(roads)
assert out['protocol']['frozen']<out['protocol']['start']<out['protocol']['completion']<out['protocol']['verification']['verified_utc']<out['protocol']['lock']
for r in get('scenario_instances'):
    z=[x for x in sc if (x['domain'],x['instance'],x['scenario'])==(r['domain'],r['instance'],r['scenario'])]
    assert abs(float(np.median([val(x,'auc_fractional')-val(x,'random_fixed_count_auc') for x in z]))-val(r,'auc_change'))<1e-10
targets = np.arange(6, 23, dtype=float) / 40
def grid17(case, fn):
    predicted, reference = 1-fn(case), 1-obs(case)
    inclusive = accepts(predicted, targets) & ~accepts(reference, targets)
    archived = (predicted-targets > 1e-12) & (reference-targets < -1e-12)
    # Equivalence is specific to the observed limits, not a general identity.
    assert np.array_equal(inclusive, archived), (case['instance'], fn.__name__)
    return float(np.mean(inclusive))

for r in get('domain_metrics'):
    key={'CEBH':'CEBH','2D':'mean_degree','junction':'junction','nonbacktracking':'leading_NB'}[r['predictor']]
    item=out['domains'][r['domain']][key]
    units=families.values() if r['domain']=='power' else [[case] for case in groups[r['domain']]]
    item['u17']=avg(units,lambda unit:avg(unit,lambda case:grid17(case,predictors[key])))
    for field,column in [('fp','unsafe_integrated'),('ff','safe_integrated'),('mae','absolute_error'),('u17','grid_unsafe')]:
        assert abs(val(r,column)-item[field])<1e-10
assert abs(out['power_cost']['primary']['positive_crossover']-obj('loss_tradeoff')['power_junction_2d_break_even_unsafe_cost'])<1.e-10
print(json.dumps(out, indent=2, allow_nan=False))

