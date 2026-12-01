from itertools import product
import numpy as np,joblib
from scipy.stats import qmc
from scipy.special import softmax
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from followup_io import BASE,RES,save,hashed
from mechanism_data import generate,integrate,validate_engine,STYLES,PANELS
from models import SEEDS,encode,read,proj
from data import BASE as LEVELS
disc=np.array(list(product(*LEVELS,[40.,64.],[1.])))
sob=qmc.Sobol(5,scramble=True,seed=29487).random_base2(10)
cont=np.vstack([disc,qmc.scale(sob,[.30,.45,8,32,.72],[.995,.94,44,84,1.42])])
index={tuple(a):i for i,a in enumerate(disc)}
replace=[]
for k,levels in enumerate(LEVELS):
    mat=[]
    for a in disc:
        line=[]
        for x in levels:
            v=a.copy();v[k]=x;line.append(index[tuple(v)])
        mat.append(line)
    replace.append(np.array(mat))

def unpack_features(d,sty):
    mask=d['mask'].copy()
    if sty=='short':mask[:,:8]=False
    cols=[d['cmd'],mask.astype(float)]
    for world in [0,3]:
        filled=np.zeros(len(mask));f=[]
        for j in range(16):
            filled=np.where(mask[:,j],d['obs'][:,world,j],filled);f.append(filled)
        cols.append(np.stack(f,1))
        if sty=='bms':cols.append(d['bms'][:,world,None])
    if sty=='bms':cols.append(d['capobs'][:,None])
    return np.column_stack(cols)

def ridge_fit(train):
    fits={}
    for sty in STYLES:
        xs=[];ys=[];axs=[]
        for d in train:
            xs.append(np.repeat(unpack_features(d,sty),2,axis=0));ys.append(d['truth'].ravel());axs.append(d['axis'].ravel())
        x=np.vstack(xs);y=np.concatenate(ys);a=np.concatenate(axs)
        fits[sty]=[make_pipeline(StandardScaler(),Ridge(alpha=8)).fit(x[a==k],y[a==k]) for k in range(3)]
    return fits

def predict_latched(d,bundles):
    x=np.zeros((len(d['ids']),2,9,3),np.float32);x[:,:,:,0]=d['cmd'][:,None,-9:]/32;x[:,:,-1,2]=1
    for k,world in enumerate((0,3)):
        last=np.zeros(len(x))
        for j in range(8):
            last=np.where(d['mask'][:,8+j],d['obs'][:,world,8+j],last);x[:,k,j,1]=last/32
    acc=[]
    for b in bundles:
        h=encode(b['model'],x);delta=h[:,1]-h[:,0]
        baseline=read(b['model'],h[:,0])
        acc.append(np.column_stack([read(b['model'],h[:,0]+proj(delta,b['U'][d['axis'][:,j]]))-baseline for j in (0,1)]))
    return np.mean(acc,axis=0)

def physical(d):
    n=len(d['ids']);out={key:[] for key in STYLES}
    for start in range(0,n,12):
        sl=slice(start,min(start+12,n));cmd=d['cmd'][sl];bs=len(cmd);k=14
        q=np.broadcast_to(cont[None,:,:3],(bs,len(cont),3))
        cur,state=integrate(q,cont[None,:,3],cont[None,:,4],cmd[:,None,:])
        for sty in STYLES:
            mask=d['mask'][sl].copy()
            if sty=='short':mask[:,:8]=False
            losses=[]
            for world in [0,3]:
                e=cur[:,:,:16]-d['obs'][sl,world,None,:]
                v=np.sum((e/.45)**2*mask[:,None,:],axis=2)
                if sty=='bms':
                    v+=((state[:,:,15]-d['bms'][sl,world,None])/.015)**2+((cont[None,:,3]-d['capobs'][sl,None])/1.5)**2
                losses.append(v)
            post=[softmax(-.5*l[:,:len(disc)],axis=1) for l in losses]
            YY=cur[:,:len(disc),-1];base=(post[0]*YY).sum(1)
            chosen=[np.argsort(l,kind='stable',axis=1)[:,:k] for l in losses]
            b=cont[chosen[0]][:,:,None,:];don=cont[chosen[1]][:,None,:,:];rr=np.arange(bs)
            loss0=np.take_along_axis(losses[0],chosen[0],axis=1)
            loss1=np.take_along_axis(losses[1],chosen[1],axis=1)
            nat=cur[rr[:,None],chosen[0],-1][:,:,None]
            core=loss0[:,:,None]+loss1[:,None,:]+((b[:,:,:,3]-don[:,:,:,3])/6)**2+((b[:,:,:,4]-don[:,:,:,4])/.20)**2
            result=[]
            for ax,levels in enumerate(LEVELS):
                prob=np.stack([post[1][:,disc[:,ax]==v].sum(1) for v in levels],axis=1)
                de=(post[0][:,:,None]*prob[:,None,:]*YY[:,replace[ax]]).sum((1,2))-base
                hybrid=np.broadcast_to(b[:,:,:,:3],(bs,k,k,3)).copy();hybrid[:,:,:,ax]=don[:,:,:,ax]
                pred,_=integrate(hybrid,b[:,:,:,3],b[:,:,:,4],cmd[:,None,None,:])
                effect=(pred[:,:,:,-1]-nat).reshape(bs,-1)
                other=[j for j in range(3) if j!=ax];scales=[.05,.05,3.]
                match=np.minimum.reduce([((b[:,:,:,j]-don[:,:,:,j])/scales[j])**2 for j in other])
                score=(core+match).reshape(bs,-1);ok=score<=score.min(1)[:,None]+9
                weights=softmax(-.5*(score-score.min(1)[:,None]),axis=1)
                ordering=np.argsort(effect,axis=1);cdf=np.take_along_axis(weights,ordering,axis=1).cumsum(1)
                point=effect[rr,ordering[rr,(cdf>=.5).argmax(1)]]
                lo=np.where(ok,effect,np.inf).min(1);hi=np.where(ok,effect,-np.inf).max(1)
                result.append(np.stack([de,np.clip(point,lo,hi),lo,hi],axis=1))
            all_axes=np.stack(result,axis=1);out[sty].append(all_axes[rr[:,None],d['axis'][sl]])
    return {s:np.concatenate(v) for s,v in out.items()}

def run_panel(d,fits,bundles):
    ph=physical(d);swap=predict_latched(d,bundles);result={}
    for sty in STYLES:
        x=unpack_features(d,sty);a=d['axis'];ix=np.arange(len(x))[:,None]
        ridge=np.stack([m.predict(x) for m in fits[sty]],axis=1)[ix,a]
        for name,point in [('ridge',ridge),('axis',swap),('discrete',ph[sty][:,:,0])]:
            result[sty+'_'+name]=np.stack([point,point,point],axis=-1)
        result[sty+'_continuous']=ph[sty][:,:,1:]
    return result

def main():
    engine=validate_engine();bundles=[joblib.load(BASE/'models'/f'main_{s}.pkl') for s in SEEDS]
    train=[generate('fit',p,1024) for p in ['T1','continuous']];fits=ridge_fit(train)
    calsets=[generate('cal',p,256) for p in ['T1','continuous','T4']]
    allids=set();delta={};cal={}
    for d in train+calsets:
        ids=set(d['ids']);assert not ids&allids;allids|=ids
    for d in calsets:
        pred=run_panel(d,fits,bundles)
        for name,v in pred.items():
            miss=np.maximum.reduce([v[:,:,1]-d['truth'],d['truth']-v[:,:,2],np.zeros_like(d['truth'])]).max(1)
            cal.setdefault(name,[]).extend(miss)
    for name,s in cal.items():
        scores=np.sort(s);delta[name]=float(scores[min(len(s)-1,math_ceil(.95*(len(s)+1))-1)])
    save('mechanism_calibration.json',{'fit_ids':[x['ids'].tolist() for x in train],'cal_ids':[x['ids'].tolist() for x in calsets],'joint95_expansion':delta,'engine_max_A':engine,'particle_count':len(cont)})
    for panel,control,n in [(p,'',512) for p in PANELS]+[('T1','identity',128),('T1','nuisance',128)]:
        d=generate('test',panel,n,control)
        ids=set(d['ids']);assert not ids&allids;allids|=ids
        pred=run_panel(d,fits,bundles)
        np.savez_compressed(RES/('mechanism_'+(control or panel)+'.npz'),ids=d['ids'],truth=d['truth'],axis=d['axis'],sub=d['sub'],**pred)
        print('mechanism complete',panel,control,flush=True)
    # Validate the constructed pair through exactly the same estimator at the 16-window horizon.
    d=generate('witness','T1',2);d['axis'][:]=[2,1];d['cmd'][:]=32;d['mask'][:]=True;d['cap'][:]=64
    b=np.array([[.90,.80,16.],[.90,.70,24.]])
    donor=np.repeat([[.90,.78,20.]],2,axis=0);q=np.repeat(b[:,None,:],4,axis=1);q[:,3]=donor;q[:,1,2]=20;q[:,2,1]=.78
    cur,state=integrate(q,np.full((2,1),64.),np.ones((2,1)),d['cmd'][:,None,:])
    d['obs']=cur[:,:,:16];d['bms']=state[:,:,15];d['capobs'][:]=64;d['truth']=cur[:,1:3,-1]-cur[:,0,None,-1]
    assert np.max(abs(d['obs'][0,[0,3]]-d['obs'][1,[0,3]]))<1e-10
    pred=run_panel(d,fits,bundles);w={}
    for key,v in pred.items():
        w[key]={'estimate':v[:,0,0].tolist(),'raw':v[0,0,1:].tolist(),'calibrated':[float(v[0,0,1]-delta[key]),float(v[0,0,2]+delta[key])]}
    save('mechanism_witness.json',{'P_effect_A':d['truth'][:,0].tolist(),'T_effect_A':d['truth'][:,1].tolist(),'inputs_match_A':float(np.max(abs(d['obs'][0,[0,3]]-d['obs'][1,[0,3]]))),'outputs':w})
def math_ceil(x):return int(np.ceil(x))
if __name__=='__main__':main()
