import copy,json,sys,time,resource,platform
import numpy as np,torch
from torch import nn
from data5 import *
from model5 import Net,prep,paired,BANK
SEEDS=(17,43,97); ARMS=('LegacyAllEdges','LegacyTaper','ParallelEdges','ParallelSwap','SharedEdges','SharedSwap')
def stage_loss(y,f,ax,taper):
    truth=y/32;pred=f/32;res=pred-truth
    ed=torch.stack([res[:,1]-res[:,0],res[:,2]-res[:,0],res[:,3]-res[:,1],res[:,3]-res[:,2]],1)
    if taper:
        keep=torch.stack([ax[:,0]==1,ax[:,1]==1,ax[:,1]==1,ax[:,0]==1],1)
        edges=(ed.square()*keep).sum()/keep.sum().clamp_min(1)
    else:edges=ed.square().mean()
    return res.square().mean()+edges
def fit(arm,seed,ds,cap=None,save=True):
    torch.manual_seed(seed);r=np.random.default_rng(seed);t=time.perf_counter();m=Net(arm); phys=not arm.startswith('Legacy')
    state=None;tc_step=0;fixed=None;tim=[];pre=0;costmain=None
    for main,(x,y,axes,cmd) in enumerate(ds):
        start=time.perf_counter()
        if phys:l,bank=prep(x.numpy())
        else:l=bank=None
        pre+=time.perf_counter()-start
        op=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01);step=0
        while step<200 or (main and cap is not None and time.perf_counter()-t<cap):
            idx=r.choice(len(y),64); yy=y[idx];aa=axes[idx];f,ss=m.states(x[idx],l[idx] if phys else None,bank[idx] if phys else None)
            taper=not main or arm=='LegacyTaper'
            loss=stage_loss(yy,f,aa,taper)
            if ss is not None and len(ss)==2:loss=(loss+stage_loss(yy,ss[1][3],aa,taper))*.5
            if main and arm.endswith('Swap'):
                effect,*_=paired(ss[-1],aa.numpy(),cmd[idx])
                loss=loss+((effect-(yy[:,1:3]-yy[:,:1]))/32).square().mean()
            op.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);op.step();step+=1;elapsed=time.perf_counter()-t
            if main:
                if cap is not None and elapsed<=cap:
                    state=copy.deepcopy(m.state_dict());tc_step=step
                if step==200:
                    fixed=copy.deepcopy(m.state_dict());costmain=elapsed
        tim.append(time.perf_counter()-t)
    if save:
        torch.save(fixed,MODELS/f'{arm}_{seed}_fixed.pt')
        if tc_step:torch.save(state,MODELS/f'{arm}_{seed}_time.pt')
    return dict(arm=arm,seed=seed,stageA_s=tim[0],fixed_s=costmain,preprocess_s=pre,time_cap_s=cap,time_updates=tc_step,params=sum(p.numel() for p in m.parameters()),peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
def main():
    ds=[]
    for role in ('init','train'):
        d=readset(role);x,y=materialize(d);ds.append((torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(d['ax']),d['cmd']))
    np.save(DATA/'candidate_bank.npy',BANK)
    ledgerfile=RES/'training.json';ledger=json.loads(ledgerfile.read_text()) if ledgerfile.exists() else {}
    capsfile=RES/'time_caps.json';caps=json.loads(capsfile.read_text()) if capsfile.exists() else {}
    # Exclude shared framework startup from all arms.
    dummy=Net('LegacyAllEdges'); opt=torch.optim.AdamW(dummy.parameters());dummy.head(dummy.encode(ds[0][0][:2,0])).sum().backward();opt.step()
    for seed in SEEDS:
        if str(seed) not in caps:
            tt=[fit('LegacyAllEdges',seed,ds,save=False)['fixed_s'] for _ in range(3)]
            caps[str(seed)]={'repeats_s':tt,'cap':float(np.median(tt))};savej(capsfile,caps)
        for arm in ARMS:
            key=f'{arm}_{seed}'
            if key in ledger and (MODELS/(key+'_fixed.pt')).exists():continue
            z=fit(arm,seed,ds,caps[str(seed)]['cap']);ledger[key]=z;savej(ledgerfile,ledger);print(key,z['fixed_s'],z['time_updates'],flush=True)
    savej(RES/'model_freeze.json',{p.name:sha(p.read_bytes()) for p in sorted(MODELS.glob('*.pt'))})
if __name__=='__main__':main()
