#include <algorithm>
#include <cmath>
#include <cstdint>
// Exact uniform-pilot step of the archived linear taper integrator.
static inline double step(double s,double t,double p,double c,double u) {
    const double limit=std::min(u,p), k=208./12000., ds=limit*k/c, crossing=1.-limit/p*(1.-t);
    if(limit<=0) return s;
    if(s>=crossing) return 1.-(1.-s)*std::exp(-p*k/(c*(1.-t)));
    if(s+ds<=crossing) return s+ds;
    return 1.-(1.-crossing)*std::exp(-(s+ds-crossing)*p/(limit*(1.-t)));
}
extern "C" void replay(int n,int k,int len,const double* theta,const double* cmd,double* out){
 for(int i=0;i<n;i++) for(int j=0;j<k;j++){
    const double* z=theta+(i*k+j)*4;double s=z[0];
    for(int b=0;b<len;b++){double t=step(s,z[1],z[2],z[3],cmd[i*len+b]);out[(i*k+j)*len+b]=(t-s)*z[3]/(208./12000.);s=t;}
 }
}
extern "C" void crossed(int n,int k,const double* bank,const int64_t* ib,const int64_t* id,
    const int64_t* axes,const double* cmd,double* out){
 for(int i=0;i<n;i++)for(int j=0;j<k;j++)for(int l=0;l<k;l++){
    const double* base=bank+4*ib[i*k+j];const double* donor=bank+4*id[i*k+l];
    for(int a=0;a<2;a++){int m=axes[i*2+a];double z[4]={base[0],base[1],base[2],base[3]};z[m]=donor[m];double s=z[0],prev=s;
        for(int b=0;b<9;b++){prev=s;s=step(s,z[1],z[2],z[3],cmd[i*9+b]);}
        out[((i*k+j)*k+l)*2+a]=(s-prev)*z[3]/(208./12000.);
    }
 }
}
