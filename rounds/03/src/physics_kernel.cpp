#include <algorithm>
#include <cmath>
extern "C" void simulate_many(int n, int steps, double k, const double* pars,
                              const double* cmd, double* currents, double* states) {
  for (int i=0;i<n;++i) {
    const double* v=pars+5*i;
    double u=1-v[0], t=v[1], p=v[2], cap=v[3], g=v[4], exponent=g-1;
    const double rate=k*p/(cap*std::pow(1-t,g));
    for (int j=0;j<steps;++j) {
      const double limit=std::min(cmd[j],p);
      double end=u;
      if(limit>0 && u>0) {
        const double cross=(1-t)*std::pow(limit/p,1/g);
        const double dt=std::clamp((u-cross)*cap/(limit*k),0.,1.);
        const double mid=std::max(0.,u-dt*limit*k/cap),remain=1-dt;
        if(remain==0 || mid==0) end=mid;
        else if(std::abs(exponent)<1e-7) end=mid*std::exp(-rate*remain);
        else {
          double term=1+exponent*rate*remain*std::pow(std::max(mid,1e-20),exponent);
          end=term<=0?0.:mid*std::exp(std::clamp(-std::log(term)/exponent,-600.,600.));
        }
        end=std::clamp(end,0.,u);
      }
      currents[i*steps+j]=(u-end)*cap/k;states[i*steps+j]=1-end;u=end;
    }
  }
}
