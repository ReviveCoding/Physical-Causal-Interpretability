from pathlib import Path
import hashlib, json, os
import numpy as np
from legacy_data import choices,COMB,setup,simulate,K
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data';RES=ROOT/'results';MODELS=ROOT/'models'
PROT='PCI-R5-SHARED-STATE-1.0'
def sha(v):return hashlib.sha256(v).hexdigest()
def token(*v):return sha('|'.join(map(str,v)).encode())
def savej(p,d):
    path=Path(p); tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)));tmp.replace(path)
def readset(role):
    with np.load(DATA/(role+'.npz'),allow_pickle=False) as d:return {k:d[k] for k in d}
def signature(q,cap,cmd):return sha(np.r_[cap,cmd,np.asarray(q).ravel()].astype('<f8').tobytes())
def twoterm(q,cap,cmd):
    s,t,p=np.moveaxis(q,-1,0);s=s.copy(); ys=[]
    for u in cmd.T:
        original=s.copy()
        for _ in range(10):
            f=np.clip((1-s)/(1-t),0,1); rate=np.minimum(u[:,None],p*(.45*f+.55*f*f))
            m=s+.5*K*rate/(cap[:,None]*10);f=np.clip((1-m)/(1-t),0,1);s=np.minimum(1,s+K*np.minimum(u[:,None],p*(.45*f+.55*f*f))/(cap[:,None]*10))
        ys.append((s-original)*cap[:,None]/K)
    return np.stack(ys,-1)
def materialize(d,alt=False):
    clean=twoterm(d['q'],d['cap'],d['cmd']) if alt else simulate(d['q'],d['cap'][:,None],d['cmd'][:,None,:])[0]
    meter=np.maximum(0,clean[:,:,:8]+d['noise'][:,None,:]);mask=d['mask'];cmd=d['cmd'];p=DATA/'imputation.json'
    if not p.exists():raise RuntimeError('initializer imputation missing')
    med=json.loads(p.read_text())
    for j in range(8):
        prev=meter[:,:,j-1] if j else np.array([med.get(str(int(v)),med['global']) for v in cmd[:,0]])[:,None]
        meter[:,:,j]=np.where(mask[:,None,j],meter[:,:,j],prev)
    x=np.zeros((len(cmd),4,9,3),'f');x[:,:,:,0]=cmd[:,None,:]/32;x[:,:,:8,1]=meter/32;x[:,:,8,2]=1
    return x,clean[:,:,-1].astype('f')
def make():
    with np.load(DATA/'prior40_catalog.npz') as catalog:
        seen=set(catalog['signature']);histobs=set(catalog['observed'])
    historical_n=len(seen); obsseen=set(); used_raw=set()
    previous=DATA/'first_attempt_signatures.npz'
    if not previous.exists():
        source=ROOT.parent/'Physical_Causal_R5/data'; prior=[];observed=[]
        for p in sorted(source.glob('*.npz')):
            with np.load(p) as f:
                if not {'signature','q','cmd','mask','noise','cap'}<=set(f.files):continue
                previous_data={k:f[k] for k in f};prior.extend(f['signature'])
            observed.extend(observation_fingerprints(previous_data))
        np.savez_compressed(previous,signature=np.unique(prior),observed=np.unique(observed))
    with np.load(previous) as prev:seen.update(prev['signature']);histobs.update(prev['observed'])
    exclusions=set(seen)
    old=[('main/'+s,'T1',n,s=='initial','ordinary') for s,n in [('initial',3072),('discover',2048),('loss',4096),('pool',4096),('dev',512),('cal',512)]]
    for role in ['diagnostic_test','repair_test']:
        for p in ['T1','T2','T3','T4']:
            old.extend((role,p,n,False,kind) for kind,n in [('ordinary',4096),('identity',512),('low',512)])
    for role,p,n,init,kind in old:
        o=setup(role,p,n,kind,initializer=init)
        for q,c,u in zip(o['q'],o['cap'],o['cmd']):seen.add(signature(q,c,u))
    lineage={'historic_40min_quartets':historical_n,'combined_exclusions':len(exclusions),'historical_observations_and_initial_attempt':len(histobs),'other_releases':'16-bin paths have a different complete grid. Proxy grid disjoint. Newly scored single-world coincidences audited separately. Within-template equivalences retained for controls.','splits':{}}
    def build(role,p,N,kind='ordinary'):
        rows=[];drops=0;tries=np.zeros(6,int);counts=np.zeros(6,int)
        for i in range(N):
            pair=i%3;sub=(i//3)%3; orient=(i//3)%2; m,n=COMB[pair];m,n=(n,m) if kind in ('internal','one') and orient else (m,n)
            cell=pair*2+orient;attempt=0
            while True:
                rid=token(PROT,'provenance-complete',role,kind,p,i,attempt);r=np.random.default_rng(int(rid[:16],16));attempt+=1;tries[cell]+=1
                if kind=='internal' and tries[cell]>50000:raise RuntimeError('internal proposal budget '+str(cell))
                _,opts=choices(p,sub,m,n); g=opts[r.integers(len(opts))];q=np.array(g[r.integers(len(g))])
                cap=float(r.choice([40,64]));cmd=r.choice([8.,16.,24.,32.],size=9,p=[.08,.20,.32,.40])
                if kind=='identity':q[:]=q[0]
                if kind=='one':q[1]=q[0];q[3]=q[2]
                if kind=='low':cmd[:]=8.
                if kind=='internal':
                    if r.random()<.5:cmd[:8]=6.;cmd[8]=32.
                    y=simulate(q,cap,cmd)[0][:,-1]
                    if abs(y[1]-y[0])<1 or abs(y[2]-y[0])>.25:continue
                sig=signature(q,cap,cmd)
                if kind=='ordinary' and sig in seen:drops+=1;continue
                noise=r.normal(0,1 if p=='T4' and sub==0 else .14,8);mask=np.ones(8,bool)
                if p=='T4' and sub==1:mask[3:5]=False
                if p=='T4' and sub==2:mask[::2]=False
                if kind=='ordinary':seen.add(sig)
                rows.append((rid,q,cap,cmd,noise,mask,(m,n),sub,int(p[-1]),sig));counts[cell]+=1;break
        keys=['ids','q','cap','cmd','noise','mask','ax','sub','panel','signature']
        d={k:np.array(v) for k,v in zip(keys,zip(*rows))};o=role if role!='final' else 'final_'+p
        if role=='init':
            curr=simulate(d['q'][:,:1],d['cap'][:,None],d['cmd'][:,None,:])[0][:,0,:8]+d['noise'];vals={str(j):float(np.median(np.maximum(0,curr[d['cmd'][:,:8]==j]))) for j in (8,16,24,32)};vals['global']=float(np.median(np.maximum(0,curr)));savej(DATA/'imputation.json',vals)
        if kind=='ordinary':
            x,_=materialize(d); obs=[sha(np.ascontiguousarray(z).tobytes()) for z in x]
            assert not obsseen.intersection(obs) and len(set(obs))==len(obs);obsseen.update(obs)
            rawobs=observation_fingerprints(d)
            assert not histobs.intersection(rawobs) and not used_raw.intersection(rawobs) and len(set(rawobs))==len(rawobs)
            assert not exclusions.intersection(d['signature'])
            used_raw.update(rawobs)
        np.savez_compressed(DATA/(o+'.npz'),**d)
        lineage['splits'][o]={'n':len(rows),'collisions_skipped':drops,'ordinary_verified_legacy_and_first_attempt_overlap':0 if kind=='ordinary' else None,'attempts':tries.tolist(),'sha256':sha((DATA/(o+'.npz')).read_bytes())}
        savej(RES/'lineage.json',lineage)
    for role,n in [('init',3072),('train',4096),('dev',512),('cal',1152)]:build(role,'T1',n)
    for p in ['T1','T2','T3','T4']:build('final',p,3456)
    for kind,n in [('identity',512),('one',3072),('low',512),('internal',1536)]:build(kind,'T1',n,kind)
def observation_fingerprints(d):
    clean=simulate(d['q'],d['cap'][:,None],d['cmd'][:,None,:])[0]
    meter=np.maximum(0,clean[:,:,:8]+d['noise'][:,None,:]);out=[]
    for i,m in enumerate(meter):
        arr=np.where(d['mask'][i][None,:],m,-999.).astype('<f4')
        out.append(sha(d['cmd'][i].astype('<f8').tobytes()+arr.tobytes()))
    return out
if __name__=='__main__':make()
