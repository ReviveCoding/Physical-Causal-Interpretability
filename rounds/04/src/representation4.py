"""Matched physical interventions, sharing an observed mixed donor for the two causes."""
import joblib,torch
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from pci4io import *
from altlaw import integrate2
from physics_core import BANKS,sim,observable,losses,solve
from mechanism_data import generate,integrate
from hybrid import encode_input
from models import encode,read,proj

def gather(role,family,n,control=''):
    out=RES/f'rep_inputs_{role}_{family}_{control or "ordinary"}.npz'
    if out.exists():return dict(np.load(out,allow_pickle=False))
    bundles=[joblib.load(BASE/'models'/f'main_{s}.pkl') for s in (17,43,97)]
    parts={};p=BANKS[0][:1096]
    for panel in ('T1','T2','T3','T4'):
        d=generate('pci4/rep/'+role+'/'+family,panel,n//4,control)
        rng=np.random.default_rng(int(sha('pci4_read_noise'+role+family+panel+control)[:14],16))
        if family=='two_term':
            current,st=integrate2(d['q'],d['cap'][:,None],d['cmd'][:,None,:])
            noise=np.where((panel=='T4')&(d['sub']==0),1.,.14)
            d['obs']=np.maximum(0,current[:,:,:16]+rng.normal(size=(len(current),4,16))*noise[:,None,None])
            d['truth']=current[:,1:3,-1]-current[:,0,None,-1]
            if control=='identity':d['obs'][:,3]=d['obs'][:,0]
        v=d['obs'][:,[0,3],:].copy()
        for j in range(16):v[:,:,j]=np.where(d['mask'][:,None,j],v[:,:,j],v[:,:,j-1] if j else 0)
        neurons=[]
        for bundle in bundles:
            model=bundle['model'];h0=encode(model,encode_input(d['cmd'],np.c_[v[:,0],np.zeros(len(v))]))
            h1=encode(model,encode_input(d['cmd'],np.c_[v[:,1],np.zeros(len(v))]));base=read(model,h0);diff=h1-h0
            effects=np.stack([read(model,h0+proj(diff,bundle['U'][k]))-base for k in range(3)],1)
            neurons.append(np.column_stack([read(model,h1)-base,effects]))
        nerve=np.mean(neurons,axis=0);phys=[]
        for i in range(len(d['ids'])):
            ob=observable(d,i);cur,st=sim(p,ob['cmd']);l,mis=losses(cur,st,p,ob,'short')
            arm=solve(p,cur,st,ob,l,14,mis);phys.append(arm)
        for k,value in dict(ids=d['ids'],axis=d['axis'],y=d['truth'],neurons=nerve,physical=phys,panel=np.repeat(panel,len(v))).items():
            parts.setdefault(k,[]).append(np.asarray(value))
    arrays={k:np.concatenate(val) for k,val in parts.items()};save_npz(out,**arrays);return arrays

def matrices(g):
    ax=g['axis'];i=np.arange(len(ax))[:,None];n=g['neurons'];full=np.broadcast_to(n[:,0,None],ax.shape);target=n[i,ax+1];wrong=n[i,ax[:,::-1]+1];perm=n[i,((ax+1)%3)+1];phys=g['physical']
    neural_x=np.concatenate([np.stack([full,target,wrong,perm,target-wrong,full-target],axis=2),np.eye(3)[ax],np.eye(3)[ax]*target[:,:,None]],axis=2)
    physical_x=np.concatenate([phys,np.eye(3)[ax],np.eye(3)[ax]*phys[:,:,:1]],axis=2)
    return dict(full=full,target=target,wrong=wrong,permuted=perm,physical=phys[:,:,0]),neural_x,physical_x

def paired_fit(x,y):
    # Apply the contrast after scaling, so the intercept cancels on differences.
    n,_,k=x.shape;scaler=StandardScaler().fit(x.reshape(-1,k));a=scaler.transform(x.reshape(-1,k)).reshape(n,2,k)
    a=np.concatenate([a,np.ones((n,2,1))],axis=-1)
    opp=(y.prod(1)<0)&(np.abs(y).min(1)>=1);train=np.r_[a.reshape(-1,k+1),a[opp,0]-a[opp,1]];lab=np.r_[y.reshape(-1),y[opp,0]-y[opp,1]]
    reg=Ridge(alpha=32,fit_intercept=False).fit(train,lab,sample_weight=np.r_[np.ones(2*n),np.full(opp.sum(),4)])
    return scaler,reg

def main():
    torch.set_num_threads(1)
    dev={f:gather('development',f,768) for f in ('nominal','two_term')}
    suite=[(f,c,gather('test',f,1536 if not c else 128,c)) for f in dev for c in ('','identity','nuisance')]
    base,xx,px=matrices(dev['nominal']);cy=dev['nominal']['y']
    scaler,model=paired_fit(xx,cy)
    lin=make_pipeline(StandardScaler(),Ridge(alpha=32)).fit(px.reshape(-1,px.shape[-1]),(cy-base['physical']).ravel())
    joblib.dump((scaler,model,lin),RES/'rep_readouts.joblib',compress=3)
    records=[];contrast=[]
    dev_ids=set(np.concatenate([g['ids'] for g in dev.values()]))
    for family,control,g in suite:
        assert not dev_ids.intersection(g['ids']);pred,x,p=matrices(g);n=len(x);a=scaler.transform(x.reshape(-1,x.shape[-1]))
        pred['contrastive']=model.predict(np.c_[a,np.ones(len(a))]).reshape(n,2)
        pred['physical_residual']=pred['physical']+lin.predict(p.reshape(-1,p.shape[-1])).reshape(n,2)
        y=g['y'];op=(y.prod(1)<0)&(abs(y).min(1)>=1)
        sel={'all':np.ones(len(y),bool),'opposite_at_least_1A':op}
        for name,prediction in pred.items():
            for subset,m in sel.items():
                if not m.any():continue
                t=y[m];vals=prediction[m];null=abs(t)<1e-8
                records.append(dict(family=family,control=control or 'ordinary',subset=subset,method=name,roots=int(m.sum()),
                       mae=abs(vals-t).mean(),both_sign=(np.sign(vals)==np.sign(t)).all(1).mean(),
                       ordering=(np.sign(vals[:,0]-vals[:,1])==np.sign(t[:,0]-t[:,1])).mean(),
                       null_effects=int(null.sum()),false_null_1A=(abs(vals[null])>=1).mean() if null.any() else np.nan))
                if subset=='opposite_at_least_1A':
                    delta=abs(vals-t).mean(1)-abs(pred['wrong'][m]-t).mean(1)
                    contrast.append(dict(family=family,method=name,delta=delta.mean(),ci=cluster_interval(delta)))
        save_npz(RES/f'rep_pred_{family}_{control or "ordinary"}.npz',**pred)
    pd.DataFrame(records).to_csv(RES/'rep_summary.csv',index=False);save_json(RES/'rep_contrasts.json',contrast)
if __name__=='__main__':main()
