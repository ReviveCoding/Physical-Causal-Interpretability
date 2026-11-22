import json,time,sys,joblib
from data import *
from models import *
from evaluation import diagnose,correction,cost_models
from analysis import aggregate,sample_plan
def controls_check():
    from patching import Linear2StageBattery
    d=setup('parity','T1',128)
    yy,sl=simulate(d['q'],d['cap'][:,None],d['cmd'][:,None])
    discrepancy=0.
    for i,q in enumerate(d['q']):
        for w,(s,t,p) in enumerate(q):
            b=Linear2StageBattery(d['cap'][i],s*d['cap'][i],p*.208,noise_level=0,transition_soc=t)
            rates=np.array([b.charge(c,208,5) for c in d['cmd'][i]])
            discrepancy=max(discrepancy,float(np.max(np.abs(yy[i,w]-rates))))
    assert discrepancy<1e-5
    return dict(root_count=128,worlds=512,periods=4608,max_error_A=discrepancy)
def choose(P):
    a={}
    for seed,d in zip(SEEDS,P):
        scores={n:float(np.abs(d[n+'_mixed']-d['ref']).mean()) for n in SIMPLE}
        a[str(seed)]=dict(original=min(SIMPLE[:3],key=scores.get),amended=min(SIMPLE,key=scores.get),scores=scores)
    return a
def main():
    t=time.perf_counter();pilot_diag=[];pilot_rep=[];bases=[joblib.load(ROOT/'models'/f'proxy_{s}.pkl') for s in SEEDS]
    print("pilot models loaded",flush=True);check=controls_check()
    for no in range(1,5):
        print('pilot panel',no,flush=True);d=realize(setup('planner','D'+str(no),128));d['_ident']=ident(d)
        pilot_diag.append([diagnose(d,b) for b in bases] if no<=2 else [])
        pilot_rep.append([correction(d,b) for b in bases])
    print("bootstrapping development",flush=True);com=choose(pilot_diag[1]); rr=aggregate(pilot_diag,'diagnosis',[com[str(s)]['amended'] for s in SEEDS]);qq=aggregate(pilot_rep,'repair',[],10000)
    dn,dp=sample_plan(rr);rn,rp=sample_plan(qq)
    print("main comparator",flush=True);bases=[joblib.load(ROOT/'models'/f'main_{s}.pkl') for s in SEEDS]
    proxy=realize(setup('dev_main_comparator','D2',512));proxy['_ident']=ident(proxy)
    choice=choose([diagnose(proxy,b) for b in bases])
    write_json(OUT/'planning.json',dict(diagnostic_N=dn,repair_N=rn,diagnostic_component_N=dp,repair_component_N=rp,diagnostic_pilot=rr,repair_pilot=qq,proxy_shortcuts=com,main_shortcuts=choice,simulator_parity=check,elapsed_s=time.perf_counter()-t))
    print('sizing published',dn,rn,flush=True)
if __name__=='__main__':main()

