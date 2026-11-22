"""Enumerate all retrievable historical 40-minute generators before confirming a fresh release."""
import json,sys
import numpy as np
from data5 import ROOT,DATA,RES,savej,signature,sha
from legacy_data import setup,simulate
def roles():
    out=[('parity','T1',128,False,'ordinary')]
    for name,n in [('initial',3072),('discover',2048),('loss',4096),('pool',4096),('dev',512),('cal',512)]:
        out.append(('main/'+name,'T1',n,name=='initial','ordinary'))
    for p in ('T1','T2','T3','T4'):
        for mode in ('diagnostic_test','repair_test'):
            out.extend((mode,p,n,False,k) for k,n in [('ordinary',4096),('identity',512),('low',512)])
        for mode in ('diagnostic','repair'):out.append(('gru_transfer_'+mode+'_v1',p,512,False,'ordinary'))
        for pre,n in [('pci_v2/acq',1024),('pci3/labels',1024),('pci4/labels',768)]:out.append((pre+'/final',p,n,False,'ordinary'))
    for pre in ['pci_v2/acq/pool','pci3/labels/pool','pci4/labels/pool','pci3/labels/meta_pool']:
        for i in range(4 if 'meta' in pre else 6):out.append((pre+'/'+str(i),'T1',4096,False,'ordinary'))
    out.extend([('pci3/labels/meta_eval','T1',256,False,'ordinary'),('pci4/cost_warmup','T1',144,False,'ordinary')])
    return out
def catalog(path):
    known=set();ob=set();rs=roles()
    for role,p,n,ini,kind in rs:
        o=setup(role,p,n,kind,initializer=ini); known.update(signature(q,c,u) for q,c,u in zip(o['q'],o['cap'],o['cmd']))
        clean=simulate(o['q'],o['cap'][:,None],o['cmd'][:,None,:])[0];meter=np.maximum(0,clean[:,:,:8]+o['noise'][:,None,:])
        # Pre-imputation signature retains the missing-value indicator and physical time grid.
        for i in range(n):
            arr=np.where(o['mask'][i][None,:],meter[i],-999.).astype('<f4')
            ob.add(sha(o['cmd'][i].astype('<f8').tobytes()+arr.tobytes()))
    np.savez_compressed(path,signature=sorted(known),observed=sorted(ob))
    return known,ob
def main():
    path=DATA/'prior40_catalog.npz'; known,ob=catalog(path);cnt={}
    for n in ['init','train','dev','cal']+['final_T'+str(i) for i in range(1,5)]:
        with np.load(DATA/(n+'.npz')) as f:cnt[n]=int(np.isin(f['signature'],list(known)).sum())
    savej(RES/'extended_history_audit.json',dict(sources=len(roles()),physical_signatures=len(known),observed_signatures=len(ob),overlap=cnt))
if __name__=='__main__':main()
