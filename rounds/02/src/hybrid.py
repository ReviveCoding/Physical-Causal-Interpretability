import json
import numpy as np,pandas as pd,joblib
from followup_io import BASE,RES,save
from models import SEEDS,encode,read,proj
from mechanism_data import generate,integrate,PANELS
from mechanism import cont,physical,predict_latched
def encode_input(cmd,current):
    n=len(cmd);x=np.zeros((n,9,3),np.float32);x[:,:,0]=cmd[:,-9:]/32;x[:,:8,1]=current[:,-9:-1]/32;x[:,-1,2]=1
    return x
def main():
    bs=[joblib.load(BASE/'models'/f'main_{s}.pkl') for s in SEEDS];delta=json.loads((RES/'mechanism_calibration.json').read_text())['joint95_expansion']['long_continuous']
    summary=[]
    for pan in PANELS:
        d=generate('hybrid_final',pan,256);raw=predict_latched(d,bs);original=np.load(RES/f'mechanism_{pan}.npz');assert not set(d['ids'])&set(original['ids'])
        ph=physical(d)['long'];call=(ph[:,:,2]-delta>0)|(ph[:,:,3]+delta<0)
        accum=[]
        for start in range(0,len(raw),16):
            sl=slice(start,start+16);cmd=d['cmd'][sl];mask=d['mask'][sl];B=len(cmd);rr=np.arange(B);aa=d['axis'][sl]
            cur,_=integrate(np.broadcast_to(cont[None,:,:3],(B,len(cont),3)),cont[None,:,3],cont[None,:,4],cmd[:,None,:])
            ls=[np.sum(((cur[:,:,:16]-d['obs'][sl,j,None,:])/.45)**2*mask[:,None,:],axis=2) for j in [0,3]]
            ix=[np.argsort(l,kind='stable',axis=1)[:,:14] for l in ls]
            b=cont[ix[0]][:,:,None,:];don=cont[ix[1]][:,None,:,:]
            core=np.take_along_axis(ls[0],ix[0],1)[:,:,None]+np.take_along_axis(ls[1],ix[1],1)[:,None,:]+((b[:,:,:,3]-don[:,:,:,3])/6)**2+((b[:,:,:,4]-don[:,:,:,4])/.2)**2
            results=[]
            for orient in [0,1]:
                ax=aa[:,orient];other=aa[:,1-orient];diff=(b[:,:,:,:3]-don[:,:,:,:3])/np.array([.05,.05,3])
                dif=np.where(np.arange(3)[None,None,None,:]==ax[:,None,None,None],np.inf,diff**2).min(-1)
                win=(core+dif).reshape(B,-1).argmin(1);bi=ix[0][rr,win//14];di=ix[1][rr,win%14]
                base=cont[bi];goal=base[:,:3].copy();goal[rr,ax]=cont[di,ax]
                generated,_=integrate(goal,base[:,3],base[:,4],cmd)
                cur0=cur[rr,bi];p0=encode_input(cmd,cur0);p1=encode_input(cmd,generated)
                effects=[]
                for bundle in bs:
                    h0=encode(bundle['model'],p0);h1=encode(bundle['model'],p1);hd=h1-h0;z0=read(bundle['model'],h0)
                    effects.append(np.stack([read(bundle['model'],h1)-z0,read(bundle['model'],h0+proj(hd,bundle['U'][ax]))-z0,read(bundle['model'],h0+proj(hd,bundle['U'][other]))-z0],axis=1))
                results.append(np.column_stack([generated[:,-1]-cur0[:,-1],np.mean(effects,0)]))
            accum.append(np.stack(results,1))
        pred=np.concatenate(accum);y=d['truth'];arr=np.concatenate([raw[:,:,None],pred],2);names=['observed_mixed_axis','map_physics','reconstructed_full','reconstructed_axis','reconstructed_wrong_axis']
        np.savez_compressed(RES/f'hybrid_{pan}.npz',ids=d['ids'],truth=y,axis=d['axis'],call=call,**{n:arr[:,:,j] for j,n in enumerate(names)})
        for typ,mm in [('all',np.ones_like(call)),('called',call)]:
            for j,n in enumerate(names):
                e=abs(arr[:,:,j]-y);mat=mm&(abs(y)>=.5)
                score=np.mean([e[mm&(d['axis']==a)&(d['axis'][:,::-1]==b)].mean() for a in range(3) for b in range(3) if a!=b and (mm&(d['axis']==a)&(d['axis'][:,::-1]==b)).any()])
                summary.append(dict(panel=pan,selection=typ,method=n,n=int(mm.sum()),coverage=mm.mean(),mae=score,sign=float((np.sign(arr[:,:,j][mat])==np.sign(y[mat])).mean()) if mat.any() else None))
        print(pan,flush=True)
    pd.DataFrame(summary).to_csv(RES/'hybrid_metrics.csv',index=False)
if __name__=='__main__':main()
