from data6 import *
def donors(d):
 record=[]; coverage=[];other=[];choices=[]
 for i in range(len(d['c'])):
  rid=d['ids'][i]; fam=d['f'][i]; low=int(np.argmin(d['q'][i,:,2]));anchor=d['q'][i,low];last=d['obs'][i,low,-1]
  opts=[]
  for mode in ['signal','nuisance']:
   rng=np.random.default_rng(int(token(pid,'donor',rid,mode)[:16],16));a=rng.random((200,32));h,hk=history(np.full(200,fam),a);t=.65+.22*a[:,0];s=t+.02-.12*a[:,1];c=36+34*a[:,2];p0,p1=d['q'][i,:,2]
   q=np.stack([np.column_stack([s,t,np.full(200,p)]) for p in [p0,p1]],1)
   if mode=='nuisance':
    q[:,:,2]=min(p0,p1);j=1-low;change=a[:,3]<.5;q[:,j,0]=np.where(change,.5+.4*a[:,4],s);q[:,j,1]=np.where(change,t,.65+.22*a[:,5])
   noise=np.broadcast_to(rng.normal(0,.14,(200,1,8)),(200,2,8));obs,y,av,clean=render(q,c,h,noise)
   ok=hk&(s>=.5)&(s<=.9)&(np.floor(c/10)==int(d['c'][i]/10))&(abs(s-anchor[0])<=.10)&(abs(t-anchor[1])<=.08)&(abs(obs[:,low,-1]-last)<=2)
   if mode=='nuisance':ok&=np.abs(q[:,1,:2]-q[:,0,:2]).sum(1)>=.04
   hit=np.flatnonzero(ok);j=int(hit[0]) if len(hit) else 0
   opts.append((len(hit)>0,j,dict(ids=np.array([token(pid,'donor',rid,mode,j)]),q=q[j:j+1],h=h[j:j+1],obs=obs[j:j+1],y=y[j:j+1],noise=noise[j:j+1],c=c[j:j+1],av=av[j:j+1],u=np.array([32]),g=np.array([mode]),f=np.array([fam]))))
  coverage.append(all(v[0] for v in opts));choices.append([a[1] if a[0] else -1 for a in opts]);record.append(opts[0][2]);other.append(opts[1][2])
 return join(record),join(other),np.array(coverage),np.array(choices)
if __name__=='__main__':
 for name in ['calibration','final_A','final_B']:
  d=load(name);a,b,covered,choices=donors(d);save(a,'donor_'+name);save(b,'null_'+name);np.savez(ROOT/'data'/('donormeta_'+name),ok=covered,attempt=choices)

