import json,math,warnings
import numpy as np
from data import *
from models import LOSSES,SELECT
def vals(ds,k):return np.mean([d[k] for d in ds],axis=0)
def err(ds,k):return np.mean([np.abs(d[k]-d['ref']) for d in ds],axis=0)
def facterr(ds,k):return np.mean([np.abs(d[k]-d['y']) for d in ds],axis=0)
def aggregate(dslist,kind,shortcuts,B=10000,seed=20261121):
    # Build per-root numerator and denominator columns; avoid treating correlated directions as new roots.
    allcols={}; groups={}
    for h,panel in enumerate(dslist,1):
        if not panel:continue
        d=panel[0];N=len(d['ids'])
        for sub in ([0,1,2] if h in (3,4) and kind=='repair' else [None]):
            key=(h,sub); hit=np.ones(N,bool) if sub is None else d['sub']==sub;groups[key]=(np.where(hit)[0],N)
        def add(name,arr,mask,cell):
            elig=mask if arr.ndim==1 else mask.sum(1)
            if arr.ndim>1:
                avg=np.divide((arr*mask).sum(1),elig,out=np.zeros(N),where=elig>0);valid=elig>0
            else:avg=arr;valid=mask
            subs=[0,1,2] if h in (3,4) and kind=='repair' else [None]
            for sub in subs:
                keep=groups[h,sub][0];allcols.setdefault(name,[]).append(((h,sub),cell,avg[keep]*valid[keep],valid[keep].astype(float)))
        if kind=='diagnosis' and h<=2:
            ax=d['ax'];active=d['active']&(d['ident']==2); cf=err(panel,'swap_single')-vals(panel,'randerr_single')
            for m in range(3):
                mm=(ax==m)&active
                add('H1/all',cf,mm,str(m));add('H1/axis'+str(m),cf,mm,str(m))
                add('H2/null',np.abs(np.stack([o['swap_single'] for o in panel])).mean(0),d['nonbinding']&(ax==m),str(m))
            if h==2:
                wt=err(panel,'swap_mixed');wrong=err(panel,'wrong_mixed')
                comp=np.stack([np.abs(o[shortcuts[k]+'_mixed']-o['ref']) for k,o in enumerate(panel)]).mean(0)
                for m in range(3):
                    for n in range(3):
                        if m==n:continue
                        mm=d['cross']&(ax==m)&(np.flip(ax,axis=1)==n)
                        add('H2/wrong',wt-wrong,mm,str(m)+str(n))
                        add('H2/shortcut',wt-comp,mm,str(m)+str(n))
        elif kind=='repair':
            for hyp,cand,refs in [('H3L','R_MULTI_MECH',['R_CONTINUE_TAPER4D','R_PAIRED_ALL']),('H3S','S_DIAGNOSTIC',['S_RANDOM','S_ERROR','S_OBSERVABLE'])]:
                for ref in refs:
                    ar=facterr(panel,cand)-facterr(panel,ref)
                    add(hyp+'/'+('ID' if h==1 else 'OOD')+'/'+ref,ar,np.ones(N,bool),str(h))
    # Use separate strata for sampling; give T2,T3,T4 equal total weight before subpanel means.
    cols=[];spec={}
    for n,cs in allcols.items():
        panels=sorted(set(c[0][0] for c in cs));spec[n]=[]
        for item in cs:
            k,cell,num,den=item; w=1/len(panels)/sum(c[0][0]==k[0] for c in cs)
            spec[n].append((len(cols),w)); cols.append((k,num,den))
    matrix=np.zeros((B+1,len(cols)));counts=[];warnings.filterwarnings('ignore',category=RuntimeWarning)
    for k,(ix,N) in groups.items():
        ci=[i for i,c in enumerate(cols) if c[0]==k]
        if not ci:continue
        A=np.column_stack([v for i in ci for v in cols[i][1:]])
        sum0=A.sum(0);matrix[0,ci]=np.divide(sum0[::2],sum0[1::2],out=np.full(len(ci),np.nan),where=sum0[1::2]>0)
        rr=np.random.default_rng(seed+100*k[0]+(k[1] or 0))
        for start in range(0,B,80):
            m=min(80,B-start);ind=rr.integers(0,len(ix),(m,len(ix)))
            weights=np.zeros((m,len(ix)),np.int32)
            for l,idx in enumerate(ind):weights[l]=np.bincount(idx,minlength=len(ix))
            q=weights@A
            matrix[1+start:1+start+m,ci]=np.divide(q[:,::2],q[:,1::2],out=np.full((m,len(ci)),np.nan),where=q[:,1::2]>0)
    result={}
    for name,indices in spec.items():
        a=sum(matrix[:,i]*w for i,w in indices);nobs=[int(cols[i][2].sum()) for i,w in indices]
        finite=a[1:][np.isfinite(a[1:])];v=float(a[0]) if np.isfinite(a[0]) else None
        boundary=.25 if name=='H2/null' else -.05 if name=='H2/wrong' else .10 if '/ID/' in name else -.10 if name=='H1/all' or '/OOD/' in name else 0.
        ok=v is not None and len(finite)>=.99*B
        interval=np.percentile(finite,[2.5,97.5]).tolist() if ok else None
        se=float(np.std(finite,ddof=1)) if ok else None
        p=(1+int(np.sum(finite-v<=v-boundary)))/(1+len(finite)) if ok and se>1e-14 else None
        result[name]=dict(estimate=v,ci95=interval,se=se,p_one_sided=p,margin=boundary,min_eligible=min(nobs),cell_eligible=nobs)
    return result
def sample_plan(result):
    rows={};gridN=[256,512,1024,2048,4096]
    for name,x in result.items():
        choices=[n for n in gridN if x['se'] is not None and 2.24*x['se']*math.sqrt(128/n)<=.05 and n*x['min_eligible']/128>=64]
        rows[name]=min(choices) if choices else None
    N=max((v or 4096) for v in rows.values())
    return N,rows
def decisions(result,planned):
    out={}
    for family,hyps in [('diagnosis',['H1','H2']),('repair',['H3L','H3S'])]:
        cur={}
        for h in hyps:
            rr={k:x for k,x in result.items() if k.split('/')[0]==h}
            if not rr:continue
            bad=[k for k,x in rr.items() if planned.get(k) is None or x['min_eligible']<64 or x['p_one_sided'] is None]
            cur[h]=(max(x['p_one_sided'] for x in rr.values()) if not bad else 1.0,bad)
        if not cur: continue
        ordered=sorted(cur,key=lambda z:cur[z][0]);prev=0.
        for j,h in enumerate(ordered):
            p,bad=cur[h];adjusted=min(1.,max(prev,(len(ordered)-j)*p));prev=adjusted
            out[h]=dict(verdict='estimation_only' if bad else 'supported' if adjusted<=.025 else 'not_supported',p_raw=None if bad else p,p_holm_family=None if bad else adjusted,family_alpha=.025,underpowered_or_missing=bad)
    return out

