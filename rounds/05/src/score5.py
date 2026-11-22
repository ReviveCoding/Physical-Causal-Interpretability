from pathlib import Path
import argparse,json,time
import numpy as np,torch
from scipy.stats import beta
from data5 import *
from model5 import *
from train5 import ARMS,SEEDS
OUT=RES/'predictions';OUT.mkdir(exist_ok=True)
def replace_axis(st,ax,cmd,matched=False):
    w,ix=st[0][:,0].numpy(),st[1][:,0].numpy();z=BANK[ix];N=len(z)
    if matched:
        from scipy.spatial import cKDTree
        tr=readset('train'); q=tr['q'].reshape(-1,3); cap=np.repeat(tr['cap'],4)
        prior=np.unique(np.c_[q,cap],axis=0);pred=np.empty_like(w);valid=np.zeros_like(w,bool)
        for k in range(3):
            maskroot=np.where(ax==k)[0]
            if len(maskroot)==0:continue
            use=[l for l in range(4) if l!=k];zz=z[maskroot].reshape(-1,4);uu=(zz-lo)/(hi-lo);pp=(prior-lo)/(hi-lo)
            # Match feasible true train states on the unchanged coordinates; abstain where none exist.
            tree=cKDTree(pp[:,use]);dist,ids=tree.query(uu[:,use],k=min(12,len(pp)),p=np.inf)
            m=(dist<=.100000001)&(np.abs(prior[ids,k]-zz[:,k,None])>1e-6)&(prior[ids,3]==zz[:,3,None]);j=m.argmax(1);good=m.any(1)
            zz=zz.copy();zz[:,k]=prior[ids[np.arange(len(ids)),j],k]
            curves=replay(zz.reshape(len(maskroot),-1,4),cmd[maskroot])[:,:,-1];pred[maskroot]=curves;valid[maskroot]=good.reshape(len(maskroot),-1)
        ww=w*valid;mass=ww.sum(1);return np.where(mass>0,(ww*pred).sum(1)/np.maximum(mass,1e-14),np.nan),mass
    expanded=np.repeat(z[:,:,None,:],8,axis=2)
    for k in range(3):
        im=ax==k;expanded[im,:,:,k]=lo[k]+(np.arange(8)+.5)*(hi[k]-lo[k])/8
    y=replay(expanded.reshape(N,-1,4),cmd)[:,:,-1].reshape(N,16,8).mean(2)
    return (w*y).sum(1)
@torch.inference_mode()
def predict(net,x,ax,cmd,role='',modes=False,rawsensor=None,bankdata=None,no_tilt=False):
    # Caller must supply exactly two histories; each transformer encodes one world independently.
    assert x.shape[1]==2
    phys=not net.arm.startswith('Legacy')
    l,bank=bankdata if bankdata is not None else prep(x) if phys else (None,None)
    out={};start=time.perf_counter()
    def add(k,v):out.setdefault(k,[]).append(np.asarray(v))
    for s in range(0,len(x),128):
        sl=slice(s,s+128);v=torch.as_tensor(x[sl]);a=ax[sl];u=cmd[sl];sen=None if rawsensor is None else torch.tensor(rawsensor[sl],dtype=torch.float)
        f,states=net.states(v,l[sl] if phys else None,bank[sl] if phys else None,sen,no_tilt);add('f',f[:,0])
        if not phys:continue
        sf,st=states[0],states[-1]
        d,w,e,bad=paired(st,a,u);add('d',d);add('bad',bad);add('top_mass',sf[4][:,0]);add('ess',1/sf[0][:,0].square().sum(1))
        vf=sf[2][:,0].numpy();wf=sf[0][:,0].numpy()
        add('flo',quant(vf,wf,.05));add('fhi',quant(vf,wf,.95))
        for prob,tag in [(.05,'dlo'),(.95,'dhi')]:add(tag,np.column_stack([quant(e[:,:,:,k],w,prob) for k in range(2)]))
        if modes:
            for mode in ['product','map']:
                preds,_,_,_=paired(st,a,u,mode);add(mode,preds)
        if role=='internal' and net.arm in ('SharedSwap','SharedEdges'):
            for k in [0,1]:
                add('drop'+str(k),replace_axis(sf,a[:,k],u));matched,mass=replace_axis(sf,a[:,k],u,True);add('match'+str(k),matched);add('matchmass'+str(k),mass)
    return {k:np.concatenate(v) for k,v in out.items()}
def calfit(p,y):
    dy=y[:,1:3]-y[:,:1]; n=len(y);idx=int(np.ceil((n+1)*.9))-1
    sf=np.maximum.reduce([p['flo']-y[:,0],y[:,0]-p['fhi'],np.zeros(n)])
    sd=np.maximum(np.maximum(p['dlo']-dy,dy-p['dhi']).max(1),0)
    qf=float(np.sort(sf)[idx]);qd=float(np.sort(sd)[idx]);lower=p['dlo']-qd;upper=p['dhi']+qd
    margin=np.maximum(lower,-upper).min(1);direction=np.where(lower>0,1,-1)
    threshold=None
    for t in (0,.5,1,2,4):
        ok=margin>t;n0=ok.sum();err=(direction[ok]!=np.sign(dy[ok])).any(1).sum()
        if n0 and err<n0 and beta.ppf(1-.05/5,err+1,n0-err)<=.05:threshold=t;break
    return dict(f=qf,d=qd,threshold=threshold)
def run(role,alt=False,calibrate=False):
    d=readset(role);xx,y=materialize(d,alt);x=xx[:,[0,3]].copy();xb=prep(x);family='alt' if alt else 'nom'; ax=d['ax'];u=d['cmd']
    cfile=RES/'calibrators.json';cal=json.loads(cfile.read_text()) if cfile.exists() else {}
    for kind in ('fixed','time'):
        for arm in ARMS:
            for seed in SEEDS:
                key=f'{arm}_{seed}_{kind}';pt=MODELS/(key+'.pt')
                if not pt.exists():continue
                path=OUT/f'{role}_{family}_{key}.npz'
                if path.exists():continue
                net=loadnet(arm,seed,kind);p=predict(net,x,ax,u,role,kind=='fixed' and arm=='SharedSwap',bankdata=xb)
                if calibrate and 'd' in p:cal[key]=calfit(p,y);savej(cfile,cal)
                np.savez_compressed(path,**p)
    refpath=OUT/f'{role}_{family}_physics256.npz'
    if not refpath.exists():
        net=loadnet('SharedSwap',17);p=predict(net,x,ax,u,role,False,bankdata=xb,no_tilt=True)
        np.savez_compressed(refpath,**p)
        if calibrate:cal['physics256']=calfit(p,y);savej(cfile,cal)
    py=OUT/f'{role}_{family}_target.npz';np.savez_compressed(py,y=y,ids=d['ids'],ax=ax,sub=d['sub'],panel=d['panel'],cap=np.minimum(xx[:,0,7,1]*32,u[:,8]),released=(u[:,8]-u[:,7]>=8)&(np.abs(xx[:,0,6:8,1]*32-u[:,6:8])<=1).all(1)&d['mask'][:,6:8].all(1),steady=abs(u[:,8]-u[:,7])<2)
    print(role,family,'complete',flush=True)
if __name__=='__main__':
    import sys
    if sys.argv[1]=='cal':run('cal',calibrate=True)
    else:
        assert (RES/'scoring_freeze.json').exists()
        run(sys.argv[1],len(sys.argv)>2 and sys.argv[2]=='alt')
