// Damped geometric Jacobian IK, followed by a full MuJoCo collision and FK pass.
// All joints in this benchmark's isolated models are scalar and independent.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <array>
#include <vector>
#include <cstring>
extern "C" int version(){return mj_version();}
extern "C" int project(mjModel *m,int n,int na,int nj,const int *sites,const int *idx,
    const double *goal,const double *axes,double *q,double *xyz,double *rot,double *gap,
    int mode,int steps,double ptol,double atol) {
  if (m->nv!=m->nq || nj>7 || na>2) return 1;
  mjData *d=mj_makeData(m);
  const int nq=m->nq;
  std::vector<double> jp(3*nq),jr(3*nq);
  for(int frame=0;frame<n;++frame){
    auto start=q+frame*nq;
    std::memcpy(d->qpos,start,nq*sizeof(double));
    for(int a=0;a<na&&mode;a++) {
      int site=sites[a],body=m->site_bodyid[site],h=frame*na+a;
      const int *active=idx+a*nj;
      if(mode==2 && frame) for(int k=0;k<nj;++k) d->qpos[active[k]]=start[active[k]-nq];
      for(int it=0;it<steps;++it) {
        mj_kinematics(m,d);mj_comPos(m,d);
        double x[3],R[9],ro[9],w[4],dx[6],ident[4]={1,0,0,0};
        mj_local2Global(d,x,R,m->site_pos+3*site,m->site_quat+4*site,body,0);
        mju_sub3(dx,goal+h*3,x);
        mju_mulMatMatT(ro,axes+h*9,R,3,3,3);
        mju_mat2Quat(w,ro);mju_subQuat(dx+3,w,ident);
        if(mju_norm3(dx)<=ptol && mju_norm3(dx+3)<=atol)break;
        mj_jac(m,d,jp.data(),jr.data(),x,body);
        double weight=.22;
        double J[6][7]={},A[36]={},z[6]={},dq[7]={};
        for(int k=0;k<3;++k) {
          dx[3+k]*=weight;
          for (int j=0;j<nj;++j){
            J[k][j]=jp[k*nq+active[j]];
            J[3+k][j]=weight*jr[k*nq+active[j]];
          }
        }
        for (int k=0;k<6;++k){
          for (int j=0;j<6;++j)
            for(int u=0;u<nj;++u)A[6*k+j]+=J[k][u]*J[j][u];
          A[6*k+k]+=.012*.012;
        }
        if(mju_cholFactor(A,6,1e-12)<6){mj_deleteData(d);return 2;}
        mju_cholSolve(z,A,dx,6);
        double peak=.18;
        for(int k=0;k<nj;k++){
          for(int j=0;j<6;++j)dq[k]+=J[j][k]*z[j];
          peak=std::max(peak,std::abs(dq[k]));
        }
        for(int k=0;k<nj;++k){
          int j=active[k];
          double v=d->qpos[j]+dq[k]*.18/peak;
          if(m->jnt_limited[j]) v=std::max(m->jnt_range[2*j],std::min(v,m->jnt_range[2*j+1]));
          d->qpos[j]=v;
        }
      }
    }
    mj_fwdPosition(m,d);
    std::memcpy(start,d->qpos,nq*sizeof(double));
    for(int a=0;a<na;a++){
      int site=sites[a],h=frame*na+a;
      std::memcpy(xyz+h*3,d->site_xpos+3*site,3*sizeof(double));
      std::memcpy(rot+h*9,d->site_xmat+9*site,9*sizeof(double));
    }
    double overlap=0;
    for(int k=0;k<d->ncon;++k)overlap=std::max(overlap,-d->contact[k].dist);
    gap[frame]=overlap;
  }
  mj_deleteData(d);return 0;
}
