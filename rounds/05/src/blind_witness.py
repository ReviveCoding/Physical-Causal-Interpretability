import json
import numpy as np,pandas as pd,torch
from data5 import *
from model5 import *
from anchors5 import make_pair,point_one
@torch.inference_mode()
def main():
    N=2048;rng=np.random.default_rng(54101);noise=rng.normal(0,.14,(N,16));err=rng.normal(0,1,(N,2));rows=[];diagnostic={}
    cal=json.loads((RES/'calibrators.json').read_text())
    for kind in ['legacy16','release8']:
        conds=['masked','sensor'] if kind=='legacy16' else ['masked','informative','sensor']
        for cond in conds:
            z,u,cur,yt,dy=make_pair(kind,cond,N);L=u.shape[1]-1; donor=z[0].copy();donor[1]=.78 if L==16 else .80;donor[2]=20
            if cond=='informative':
                from scipy.optimize import brentq
                def end(s):
                    temp=donor.copy();temp[0]=s;ac=replay(temp.reshape(1,1,4),u[:1])[0,0,:-1];return s+ac.sum()*K/temp[3]-.90
                donor[0]=brentq(end,.6,.90)
            dh=replay(donor.reshape(1,1,4),u[:1])[0,0]
            bf=replay(BANK[None],u[:1])[0]
            # Cache every physically admissible one-coordinate intervention under this anchor's command.
            base=np.broadcast_to(BANK[:,None,:],(256,256,4));table=[]
            for k in [2,1]:
                hy=base.copy();hy[:,:,k]=BANK[None,:,k]
                if L==16:
                    vv=replay(hy.reshape(256,256,4),np.repeat(u[:1],256,0))[:,:,-1]
                else:
                    hy[:,:,0]=(BANK[:,0]+bf[:,:-1].sum(1)*K/BANK[:,3])[:,None];vv=point_one(hy,32.)
                table.append(vv-bf[:,-1,None])
            table=np.stack(table,2);target=np.tile(dy,(N,1));urow=np.tile(u,(N,1));meter0=np.tile(cur[:,:-1],(N,1));meter1=np.tile(dh[:-1],(2*N,1));meas=np.stack([meter0,meter1],1)+np.repeat(noise[:,:L],2,0)[:,None,:];meas=np.maximum(meas,0)
            sensor=np.column_stack([np.tile(z[:,2],N),np.full(2*N,20.)])+np.repeat(err,2,axis=0)
            for seed in (17,43,97):
                net=loadnet('SharedSwap',seed);pred=[];lows=[];highs=[];fails=[]
                for st in range(0,len(meas),128):
                    v=meas[st:st+128];uu=urow[st:st+128];x=np.zeros((len(v),2,9,3),'f');x[:,:,:,0]=uu[:,None,-9:]/32;x[:,:,:8,1]=v[:,:,-8:]/32;x[:,:,8,2]=1
                    errp=abs(v[:,:,None,:]-bf[None,None,:,:-1])/.5;ell=-np.where(errp<1,.5*errp**2,errp-.5).mean(-1);sen=torch.tensor(sensor[st:st+128],dtype=torch.float32) if cond=='sensor' else None
                    _,ss=net.states(torch.tensor(x),torch.tensor(ell,dtype=torch.float32),torch.tensor(np.repeat(bf[None,:,-1],len(v),0),dtype=torch.float32),sen)
                    w,ix=ss[0][:2];ib=ix[:,0].numpy();id=ix[:,1].numpy();zb=UNIT[ib];zd=UNIT[id]
                    cost=((zb[:,:,None,0]-zd[:,None,:,0])**2+(zb[:,:,None,3]-zd[:,None,:,3])**2)*.5
                    mat,bad=Transport.apply(w[:,0].double(),w[:,1].double(),torch.tensor(cost));val=table[ib[:,:,None],id[:,None,:]];w=mat.numpy();pred.extend((w[:,:,:,None]*val).sum((1,2)));fails.extend(bad.numpy())
                    lows.extend(np.column_stack([quant(val[:,:,:,k],w,.05) for k in (0,1)]));highs.extend(np.column_stack([quant(val[:,:,:,k],w,.95) for k in (0,1)]))
                pr=np.array(pred);calq=cal[f'SharedSwap_{seed}_fixed']['d'];lo=np.array(lows)-calq;hi=np.array(highs)+calq;ok=(np.maximum(lo,-hi)>0).all(1)
                if cond=='masked':assert np.abs(pr[::2]-pr[1::2]).max()<1e-5
                bothtruth=((lo.reshape(N,2,2)<=np.min(dy,0))&(hi.reshape(N,2,2)>=np.max(dy,0))).all(2).mean()
                rows.append(dict(anchor=kind,observation=cond,seed=seed,noise_pairs=N,states=2,forced_both_sign=(np.sign(pr)==np.sign(target)).all(1).mean(),P_forced=(np.sign(pr[:,0])==np.sign(target[:,0])).mean(),effect_MAE=abs(pr-target).mean(),interval_both_truths=bothtruth,interval_width=(hi-lo).mean(),simultaneous_report_rate=ok.mean(),selective_errors=((np.sign(pr)!=np.sign(target)).any(1)&ok).sum(),fallback=np.mean(fails)))
    pd.DataFrame(rows).to_csv(RES/'blind_witness.csv',index=False)
if __name__=='__main__':main()
