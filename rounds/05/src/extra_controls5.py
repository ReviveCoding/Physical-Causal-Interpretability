import numpy as np,pandas as pd,torch,json
from scipy.spatial import cKDTree
from data5 import *
from model5 import *
from score5 import predict
from train5 import SEEDS
def invalid_controls():
    out=[];d=readset('identity');rng=np.random.default_rng(510113)
    independent=rng.normal(0,.14,(len(d['cmd']),8))
    for law in ('nom','alt'):
        x,y=materialize(d,law=='alt');x=x[:,[0,3]].copy()
        y0=twoterm(d['q'][:,:1],d['cap'],d['cmd'])[:,0,:8] if law=='alt' else simulate(d['q'][:,:1],d['cap'][:,None],d['cmd'][:,None,:])[0][:,0,:8]
        x[:,1,:8,1]=np.maximum(0,y0+independent)/32;bank=prep(x)
        for a in ('SharedSwap','SharedEdges','ParallelSwap','ParallelEdges','physics256'):
            for s in (SEEDS if a!='physics256' else [17]):
                net=loadnet('SharedSwap' if a=='physics256' else a,s);p=predict(net,x,d['ax'],d['cmd'],bankdata=bank,no_tilt=a=='physics256')
                ef=p['d'];out.append(dict(control='identical_state_independent_meter',law=law,arm=a,seed=s,n=len(x),any_false_ge1=(abs(ef)>=1).any(1).mean(),mae=abs(ef).mean()))
        role='low';t=np.load(RES/'predictions'/f'{role}_{law}_target.npz');dy=t['y'][:,1:3]-t['y'][:,:1]
        for a in ('SharedSwap','SharedEdges','ParallelSwap','ParallelEdges','physics256'):
            for s in (SEEDS if a!='physics256' else [17]):
                key=a if a=='physics256' else f'{a}_{s}_fixed';v=np.load(RES/'predictions'/f'{role}_{law}_{key}.npz')
                weak=np.abs(dy)<=.25;out.append(dict(control='constant_8A_all',law=law,arm=a,seed=s,n=len(dy),near_zero_components=int(weak.sum()),true_nonzero_components=int((abs(dy)>.25).sum()),near_zero_false_ge1=(abs(v['d'][weak])>=1).mean() if weak.any() else None,mae=abs(v['d']-dy).mean()))
    pd.DataFrame(out).to_csv(RES/'extra_null_controls.csv',index=False)
@torch.inference_mode()
def distance_by_arm():
    tree=cKDTree(UNIT);rows=[]
    for arm in ('SharedSwap','SharedEdges'):
        for seed in SEEDS:
            bins={}
            for role in ['dev','internal']:
                d=readset(role);x,y=materialize(d);x=x[:,:1];li,b=prep(x);net=loadnet(arm,seed);a=d['ax'];recon=[];dist=[[],[]]
                for i in range(0,len(x),96):
                    sl=slice(i,i+96);u=d['cmd'][sl];s=len(u);_,ss=net.states(torch.tensor(x[sl]),li[sl],b[sl]);w=ss[0][0][:,0].numpy();ix=ss[0][1][:,0].numpy()
                    raw=replay(np.broadcast_to(BANK,(s,len(BANK),4)),u)
                    recon.extend(np.sqrt(((raw[:,:,:8]-x[sl,0,None,:8,1]*32)**2).mean(-1)).min(-1))
                    for pos in [0,1]:
                        z=np.repeat(UNIT[ix][:,:,None,:],8,axis=2)
                        for k in range(3):
                            m=a[sl,pos]==k;z[m,:,:,k]=(np.arange(8)+.5)/8
                        dt=tree.query(z.reshape(-1,4))[0].reshape(s,16,8);dist[pos].extend((w*dt.mean(2)).sum(1))
                if role=='dev':
                    bins['reconstruction']=np.quantile(recon,[1/3,2/3])
                    for pos in [0,1]:bins[f'patched{pos}']=np.quantile(dist[pos],[1/3,2/3])
                else:
                    p=np.load(RES/'predictions'/f'internal_nom_{arm}_{seed}_fixed.npz');yf=y[:,0]
                    for pos in [0,1]:
                        change=abs(p['drop'+str(pos)]-yf)-abs(p['f']-yf)
                        for name,vals in [('reconstruction',recon),(f'patched{pos}',dist[pos])]:
                            groups=np.digitize(vals,bins[name])
                            for level in range(3):
                                m=groups==level
                                rows.append(dict(arm=arm,seed=seed,changed='active' if pos==0 else 'inactive',distance=name,dev_breaks=str(bins[name].tolist()),tertile=level+1,n=m.sum(),mean_distance=np.mean(np.array(vals)[m]) if m.any() else None,MAE_change=np.mean(change[m]) if m.any() else None))
    pd.DataFrame(rows).to_csv(RES/'edit_distance_sensitivity.csv',index=False)
if __name__=='__main__':invalid_controls();distance_by_arm()
