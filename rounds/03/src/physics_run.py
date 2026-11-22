import argparse
from collections import defaultdict
import numpy as np
from pci3_io import RES,sha
from physics_core import BANKS,check_engine,sim,dataset,observable,available,losses,solve,integrate
import query

ARMS={
 "short":(False,1024,14,"short","none"),"long":(False,1024,14,"long","none"),
 "bms_base":(False,1024,14,"long","fixed"),"more_states":(False,4096,14,"long","fixed"),
 "more_top":(False,1024,28,"long","fixed"),"wide_law":(True,1024,14,"long","fixed"),
 "robust":(False,1024,14,"long","robust"),"adaptive":(False,1024,14,"long","adaptive"),
 "combined":(True,4096,28,"long","adaptive")}

def make_witness():
    d=dataset("witness","T1",2)
    d["axis"][:]=[2,1];d["cmd"][:]=32;d["mask"][:]=True;d["cap"][:]=64;d["gamma"][:]=1
    b=np.array([[.90,.80,16.],[.90,.70,24.]])
    q=np.repeat(b[:,None],4,axis=1);q[:,3]=[.90,.78,20];q[:,1,2]=20;q[:,2,1]=.78
    cur,st=integrate(q,d["cap"][:,None],d["gamma"][:,None],d["cmd"][:,None,:])
    d["obs"]=cur[:,:,:16];d["bms"]=st[:,:,15];d["capobs"]=d["cap"];d["truth"]=cur[:,1:3,-1]-cur[:,0,None,-1]
    d["event"]=cur[:,[0,3],:8]
    for k in ["obs","bms"]:
        assert np.allclose(d[k][0,[0,3]],d[k][1,[0,3]],atol=1e-9)
        d[k][1,[0,3]]=d[k][0,[0,3]]
    d["event"][1]=d["event"][0]
    return d

def main(role,panel,n):
    check_engine()
    control=panel if panel in ("identity","nuisance") else ""
    d=make_witness() if panel=="witness" else dataset(role,"T1" if control else panel,n,control)
    values=defaultdict(list);acts=[];scores=[]
    for i in range(len(d["ids"])):
        v=observable(d,i);banks=[sim(p,v["cmd"]) for p in BANKS]
        for name,(wide,num,k,mode,noisetype) in ARMS.items():
            size=72+num;p=BANKS[int(wide)][:size];cur,st=(t[:size] for t in banks[int(wide)])
            bms=available(d,i,"bms") if noisetype!="none" else None
            fit,mis=losses(cur,st,p,v,mode,bms,noisetype)
            values["phys_"+name].append(solve(p,cur,st,v,fit,k,mis))
        p=BANKS[1][:1096];cur,st=(t[:1096] for t in banks[1])
        rng=np.random.default_rng(61898 if panel=="witness" else int(sha("measurement|"+str(d["ids"][i]))[:13],16))
        pred,action,s=query.run(d,i,v,p,cur,st,rng)
        for name,arr in pred.items():values["query_"+name].append(arr)
        acts.append(action);scores.append(s)
    np.savez_compressed(RES/f"physics_{role}_{panel}.npz",ids=d["ids"],truth=d["truth"],axis=d["axis"],
        actions=np.array(acts),action_scores=np.array(scores),**{k:np.stack(v) for k,v in values.items()})
    print(role,panel,len(d["ids"]),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("role");p.add_argument("panel");p.add_argument("count",type=int)
    a=p.parse_args();main(a.role,a.panel,a.count)
