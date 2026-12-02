import json
import numpy as np,pandas as pd
from scipy.stats import beta
from data5 import ROOT,RES,savej
PRED=RES/'predictions';SEEDS=(17,43,97)
ARMS=('LegacyAllEdges','LegacyTaper','ParallelEdges','ParallelSwap','SharedEdges','SharedSwap')
PANELS=('final_T1','final_T2','final_T3','final_T4')
def load(roles,law,key):
    files=[PRED/f'{r}_{law}_{key}.npz' for r in roles]
    if not all(p.exists() for p in files):return None
    vals=[]
    for p in files:
        with np.load(p,allow_pickle=False) as f:vals.append({k:f[k] for k in f if k not in ('raw','seconds')})
    return {k:np.concatenate([v[k] for v in vals]) for k in vals[0]}
def bags(target,roles):
    panel=target['panel'];axes=target['ax'];pairs=np.min(axes,1)*3+np.max(axes,1)
    cls=panel*100+pairs*10+np.where(panel>=3,target['sub'],0)
    if roles==('internal',):cls=axes[:,0]*3+axes[:,1]
    n=len(cls);name='core' if len(roles)==4 else roles[0];f=ROOT/'logs'/('bootstrap_'+name+'.npy')
    if f.exists():return np.load(f,mmap_mode='r')
    a=np.lib.format.open_memmap(f,mode='w+',dtype='uint8',shape=(10000,n));r=np.random.default_rng(51027)
    for cl in np.unique(cls):
        ix=np.where(cls==cl)[0];k=len(ix)
        for start in range(0,10000,100):
            ns=100;sample=r.integers(0,k,(ns,k))+k*np.arange(ns)[:,None];counts=np.bincount(sample.ravel(),minlength=ns*k).reshape(ns,k);a[start:start+ns,ix]=counts
    a.flush();return a
class Family:
    def __init__(self,B):self.B=B;self.items=[]
    def add(self,name,v,conditions,threshold,side='greater',requires_direction=True):
        v=np.asarray(v);v=v[:,None] if v.ndim==1 else v
        point=np.mean([v[m].mean(0) for m in conditions],0) if all(np.any(m) for m in conditions) else np.full(v.shape[1],np.nan)
        self.items.append((name,v.mean(1),conditions,float(threshold),side,point,requires_direction))
    def finish(self):
        if not self.items:return []
        # Each column represents one masked mean. Reuse root draws jointly for all estimands.
        groups={}
        for idx,(_n,v,conds,*_) in enumerate(self.items):
            for j,m in enumerate(conds):
                key=np.packbits(m).tobytes()
                if key not in groups:groups[key]=(m,[])
                groups[key][1].append((idx,j,v))
        boot=[np.zeros(10000) for _ in self.items]
        for m,li in groups.values():
            if not m.any():
                for i,_,_ in li:boot[i][:]=np.nan
                continue
            ix=np.where(m)[0];V=np.column_stack([v[ix] for _,_,v in li]).astype('f'); z=np.empty((10000,len(li)))
            for start in range(0,10000,125):
                w=np.ascontiguousarray(self.B[start:start+125,ix],dtype='f')
                den=w.sum(1,keepdims=True);z[start:start+125]=np.divide(w@V,den,out=np.full((len(w),V.shape[1]),np.nan),where=den>0)
            for ci,(i,_,_) in enumerate(li):boot[i]+=z[:,ci]/len(self.items[i][2])
        output=[]
        for (name,_,conds,margin,side,by,dr),bb in zip(self.items,boot):
            finite=np.isfinite(bb)
            if not finite.all():output.append(dict(test=name,passed=None,reason='insufficient conditional support'));continue
            low,lcb,ucb,high=np.quantile(bb,[.025,.05,.95,.975]);point=float(by.mean())
            ok=lcb>margin if side=='greater' else ucb<margin
            if dr and len(by)>1:ok=ok and (by>0).sum()>=2
            output.append(dict(test=name,value=point,lo95=low,hi95=high,lcb95=lcb,ucb95=ucb,margin=margin,side=side,seed_values=by.tolist(),passed=bool(ok),n=sum(int(m.sum()) for m in conds)))
        return output
def stack(roles,law,arm,kind):
    out=[load(roles,law,f'{arm}_{s}_{kind}') for s in SEEDS] if arm in ARMS else [load(roles,law,arm)]*3
    return None if any(v is None for v in out) else {k:np.stack([v[k] for v in out],1) for k in out[0]}
def process(kind, metrics=None, joint_rows=None, slices=None):
    metrics = [] if metrics is None else metrics
    joint_rows = [] if joint_rows is None else joint_rows
    slices = [] if slices is None else slices
    tests=[];short=[];cal=json.loads((RES/'calibrators.json').read_text())
    methods=list(ARMS)+['physics256','inverse1096','inverseResidual','inverse4096','pairedObservation']
    for law in ('nom','alt'):
        tar=load(PANELS,law,'target');B=bags(tar,PANELS); fam=Family(B)
        y=tar['y'];truth=y[:,1:3]-y[:,:1];panel=tar['panel'];axes=tar['ax'];pair=axes[:,0]*3+axes[:,1];sub=tar['sub']
        ood=(panel>=2);oh=(truth.prod(1)<0)&(np.abs(truth).min(1)>=1)&ood
        groups=[oh&(pair==k) for k in np.unique(pair)];size=[int(m.sum()) for m in groups]
        viable=len(size)==3 and min(size)>=64;tests.append(dict(test=f'eligible_{law}',n=size,passed=viable))
        pred={k:stack(PANELS,law,k,kind) for k in methods};cand=pred['SharedSwap']
        def metric(arr):
            f=abs(arr['f']-y[:,:1]);e=abs(arr['d']-truth[:,None]).mean(2) if 'd' in arr else None
            sign=(np.sign(arr['d'])==np.sign(truth[:,None])).all(2).astype(float) if 'd' in arr else None
            return f,e,sign
        reused = {'SharedSwap'}
        if law == 'nom':
            reused.update(('LegacyAllEdges', 'LegacyTaper', 'ParallelSwap', 'SharedEdges'))
        if viable:
            reused.update(('ParallelSwap', 'SharedEdges', 'inverse1096', 'inverseResidual'))
        arm_metrics = {}
        for m,v in pred.items():
            if v is None:short.append(m);continue
            f,e,ss=metric(v)
            if cand is not None and m in reused:
                arm_metrics[m] = f, e, ss
            for j,s in enumerate(SEEDS if m in ARMS else ['physical']):
                for pp in (1,2,3,4):
                    mask=panel==pp;metrics.append(dict(budget=kind,law=law,arm=m,seed=s,panel='T'+str(pp),n=int(mask.sum()),mae=float(f[mask,j].mean()),effect_mae=None if e is None else float(e[mask,j].mean())))
                metrics.append(dict(budget=kind,law=law,arm=m,seed=s,panel='OOD',n=int(ood.sum()),mae=float(f[ood,j].mean()),effect_mae=None if e is None else float(e[ood,j].mean()),both_sign=None if ss is None else float(np.mean([ss[mask,j].mean() for mask in groups])),opposed_effect_mae=None if e is None else float(np.mean([e[mask,j].mean() for mask in groups]))))
            if m in ('SharedSwap','SharedEdges','ParallelSwap','inverse1096','physics256') and v is not None:
                for name,mask in [('release',tar['released']&ood),('steady',tar['steady']&ood),('other',~(tar['steady']|tar['released'])&ood)]:
                    if mask.any():slices.append(dict(budget=kind,law=law,arm=m,slice=name,roots=int(mask.sum()),mae=f[mask].mean(),both_sign=ss[mask&oh].mean() if ss is not None and np.any(mask&oh) else None))
        for pp in range(1,5):
            m=panel==pp;metrics.append(dict(budget=kind,law=law,arm='clippedPersistence',seed='rule',panel='T'+str(pp),n=int(m.sum()),mae=np.abs(tar['cap'][m]-y[m,0]).mean()))
        if cand is None:continue
        f0,e0,s0=arm_metrics['SharedSwap']
        if law=='nom':
            for base,margin in [('LegacyAllEdges',.10),('LegacyTaper',.10),('ParallelSwap',.02),('SharedEdges',.02)]:
                if pred[base] is None:continue
                f1,*_=arm_metrics[base];fam.add('F_OOD_'+base,f1-f0,[panel==p for p in [2,3,4]],margin)
                if base.startswith('Legacy'):fam.add('F_T1_'+base,f0-f1,[panel==1],.10,'less',False)
        if viable:
            for base in ('ParallelSwap','SharedEdges','inverse1096','inverseResidual'):
                if pred[base] is None:continue
                f1,e1,s1=arm_metrics[base];net=s0-s1;gain=f1-f0
                mod=base in ('ParallelSwap','SharedEdges')
                fam.add('D_sign_'+law+'_'+base,net,groups,.05 if mod else -.03,'greater',mod)
                if not mod:fam.add('superiority_'+law+'_'+base,net,groups,0)
                if base=='inverse1096':fam.add('D_size_'+law,e0-e1,groups,.1,'less',False)
                if mod:
                    joint=((net>0)&(gain>=.1)).astype(float)-((net<0)&(gain<=-.1)).astype(float)
                    fam.add('J_net_'+law+'_'+base,joint,groups,0);fam.add('J_forecast_'+law+'_'+base,gain,groups,0)
                    fc=np.where(gain>=.1,1,np.where(gain<=-.1,-1,0));sg=np.sign(net)
                    for dx in [-1,0,1]:
                        for fx in [-1,0,1]:joint_rows.append(dict(kind=kind,law=law,comparator=base,diagnostic=dx,forecast=fx,fraction=np.mean([((sg[m]==dx)&(fc[m]==fx)).mean() for m in groups]),n_root_seed=int(((sg[oh]==dx)&(fc[oh]==fx)).sum())))
        if law=='nom':
            active=np.abs(truth)>=1
            # Both requested directions share one root. Aggregate each target separately.
            gain=abs(cand['d'][:,:,::-1]-truth[:,None])-abs(cand['d']-truth[:,None])
            gt=[];conds=[]
            for k in range(3):
                mask=(axes==k)&active;conds.append(mask.any(1)&ood);gt.append((gain*mask[:,None,:]).sum(2))
            for k in range(3):fam.add('M_wrong_axis_'+str(k),gt[k],[conds[k]],.05)
            # The registered gate uses equally weighted target-axis effects, with correlated root draws.
            # Add this mixed-mask estimand via a per-root normalized coefficient plus a common-draw bootstrap.
            bvec=[];per=[]
            for k,m in enumerate(conds):
                ix=np.where(m)[0];per.append(gt[k][m].mean(0));bb=[];values=gt[k][m].mean(1).astype('f')
                for st in range(0,10000,200):
                    w=np.ascontiguousarray(B[st:st+200,ix],dtype='f');bb.extend((w@values)/w.sum(1))
                bvec.append(bb)
            bb=np.mean(bvec,0);sv=np.mean(per,0);lc=np.quantile(bb,.05)
            tests.append(dict(test='M_wrong_axis',value=sv.mean(),lcb95=lc,lo95=np.quantile(bb,.025),hi95=np.quantile(bb,.975),seed_values=sv.tolist(),passed=bool(lc>.05 and (sv>0).sum()>=2)))
        tests+=fam.finish()
    # Blind nulls have common roots across the three seeds.
    for law in ('nom','alt'):
        for role in ('identity','one','low'):
            v=stack((role,),law,'SharedSwap',kind)
            if v is None:continue
            d=load((role,),law,'target');ax=d['ax'];truth=d['y'][:,1:3]-d['y'][:,:1]
            for k in (np.unique(ax[:,0]*3+ax[:,1]) if role=='one' else [-1]):
                sel=ax[:,0]*3+ax[:,1]==k if k!=-1 else np.ones(len(ax),bool)
                if role=='low':continue
                err=(np.abs(v['d'][sel])>=1)
                flag=err.any((1,2)) if role=='identity' else err[:,:,0].any(1);count=int(flag.sum());n=len(flag)
                up=1 if count==n else beta.ppf(.95,count+1,n-count)
                tests.append(dict(test=f'N_{law}_{role}_{k}',n=n,events=count,value=count/n,ucb95=up,passed=bool(up<.05)))
    tar=load(('internal',),'nom','target');v=stack(('internal',),'nom','SharedSwap',kind);w=stack(('internal',),'nom','SharedEdges',kind)
    if v is not None and w is not None:
        B=bags(tar,('internal',)); y=tar['y'][:,:1];ax=tar['ax'];groups=[(ax[:,0]*3+ax[:,1])==k for k in np.unique(ax[:,0]*3+ax[:,1])];family=Family(B)
        get=lambda tag:abs(w[tag]-y)-abs(v[tag]-y)
        diff=get('drop1')-get('drop0');family.add('M_intact',get('f'),groups,.02);family.add('M_specific',diff,groups,0)
        for k in range(3):tests.append(dict(test='M_target_'+str(k),value=diff[ax[:,0]==k].mean(),passed=bool(diff[ax[:,0]==k].mean()>0)))
        tests+=family.finish()
    required={'F':6,'D':10,'N':14,'J':4,'M':6};gates={}
    for k,needed in required.items():
        rows=[v for v in tests if v['test'].startswith(k+'_') and (k!='J' or '_nom_' in v['test']) and not(k=='M' and v['test'].startswith('M_wrong_axis_'))]
        ok=[v['passed'] for v in rows];gates[k]=False if False in ok else (True if len(rows)==needed and all(ok) else None)
    return dict(tests=tests,gates=gates,missing_time_arms=sorted(set(short)),core=all(v is True for v in gates.values()))
if __name__=='__main__':
    METRICS=[];JOINT=[];SLICES=[];ans={k:process(k,METRICS,JOINT,SLICES) for k in ('fixed','time')};savej(RES/'decisions.json',ans)
    pd.DataFrame(METRICS).to_csv(RES/'metrics.csv',index=False);pd.DataFrame(JOINT).to_csv(RES/'same_root.csv',index=False);pd.DataFrame(SLICES).to_csv(RES/'transition_slices.csv',index=False)
