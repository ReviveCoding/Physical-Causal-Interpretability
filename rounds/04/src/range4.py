"""Factorial sensitivity of inverse estimation to candidate count, exponent bounds and BMS loss."""
from pci4io import *
from physical4 import build_data,observable,available,sim,losses,solve,BANKS,DISC
from physical_stats import radius,joint_q
def panel(role,name):
    z=np.load(RES/f'physics_{role}_{name}.npz');d=build_data(role,name,len(z['ids']))
    np.testing.assert_array_equal(d['ids'],z['ids'])
    out={'ids':z['ids'],'truth':z['truth']}
    for count,standard,robust in [(1024,'coarse','robust'),(4096,'dense','dense_robust')]:
        out[f'narrow_{count}_fixed']=z['phys_'+standard];out[f'narrow_{count}_robust']=z['phys_'+robust]
    p=BANKS[1];rows={}
    for i,_ in enumerate(d['ids']):
        v=observable(d,i);bms=available(d,i,'bms');cur,st=sim(p,v['cmd'])
        for count in [1024,4096]:
            n=len(DISC)+count
            for loss in ['fixed','robust']:
                cost,mis=losses(cur[:n],st[:n],p[:n],v,'long',bms,loss)
                x=solve(p[:n],cur[:n],st[:n],v,cost,14,mis)
                rows.setdefault(f'wide_{count}_{loss}',[]).append(x)
    out.update(rows);save_npz(RES/f'range_{role}_{name}.npz',**out);return out
def main():
    items={}
    for role in ['development','test']:
        for name in PANELS:
            f=RES/f'range_{role}_{name}.npz'
            if not f.exists():panel(role,name)
            with np.load(f) as z:items[role,name]=dict(z)
    arms=[k for k in items['test','T1'] if k not in ['truth','ids']];rows=[]
    for arm in arms:
        ds=[radius(items['development',p][arm],items['development',p]['truth']) for p in PANELS]
        pooled=joint_q(np.concatenate(ds));worst=max(map(joint_q,ds))
        for part in ['all',*PANELS]:
            use=PANELS if part=='all' else (part,)
            cat=lambda k:np.concatenate([items['test',p][k] for p in use])
            a=cat(arm);y=cat('truth');ref=cat(arm.replace('wide','narrow'))
            error=abs(a[:,:,0]-y).mean(1);gap=error-abs(ref[:,:,0]-y).mean(1)
            for name,pad in [('pooled',pooled),('worst_dev',worst)]:
                ok=((a[:,:,1]-pad<=y+1e-8)&(a[:,:,2]+pad>=y-1e-8)).all(1)
                lo,hi=cluster_interval(gap)
                rows.append(dict(panel=part,method=arm,calibration=name,roots=len(y),mae=error.mean(),delta_vs_matched_narrow=gap.mean(),
                     lo=lo,hi=hi,joint=ok.mean(),width=(a[:,:,2]-a[:,:,1]+2*pad).mean()))
    pd.DataFrame(rows).to_csv(RES/'range_factorial.csv',index=False)
if __name__=='__main__':main()
