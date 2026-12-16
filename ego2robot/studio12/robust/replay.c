/* Replica of the prescribed-arm MuJoCo loop used to generate the expanded set.
   The jaws remain force-limited and all payload DOFs remain free. */
#include <mujoco/mujoco.h>
#include <math.h>
#include <string.h>
int run(mjModel *m,mjData *d,const double *x,const double *v,const double *acc,
 const int *pads,const int *target,const int *obj,int arms,int steps,int count,
 double *poses,double *vel,double *force,double *stats,int *support){
 const int width=8*arms;
 double a[64]={0},effort[64]={0},f[6];
 if(m->nv>64 || arms<1 || arms>2 || count>3)return -1;
 for(int j=0;j<steps;++j,x+=width,v+=width,acc+=width){
   if(arms==1){
     for(int g=0;g<7;g++)a[g]=acc[g];
     mj_mulM(m,d,effort,a);
   }
   for(int k=0;k<arms;++k){
     int off=k*9,c=k*7;
     for(int g=0;g<7;g++){
       d->qpos[off+g]=x[c+g];d->qvel[off+g]=v[c+g];
       d->qfrc_applied[off+g]=d->qfrc_bias[off+g];
       if(arms==1)d->qfrc_applied[g]+=effort[g]-d->qfrc_passive[g]-d->qfrc_constraint[g];
     }
     for(int g=off+7;g<off+9;g++){
       int l=7*arms+k;
       double u=8500*(.5*x[l]-d->qpos[g])+34*(.5*v[l]-d->qvel[g]);
       d->qfrc_applied[g]=fmin(14.,fmax(-14.,u));
     }
   }
   int sample=j%32==0;
   if(sample){
     memcpy(poses+(j/32)*m->nq,d->qpos,m->nq*sizeof(double));
     memcpy(vel+(j/32)*m->nv,d->qvel,m->nv*sizeof(double));
   }
   mj_step(m,d);
   for(int i=0;i<d->ncon;++i){
     const mjContact *ct=d->contact+i;
     int g=ct->geom[0],h=ct->geom[1],a=m->geom_bodyid[g],b=m->geom_bodyid[h];
     if(-ct->dist>stats[0])stats[0]=-ct->dist;
     if((a>0&&a<=11*arms)||(b>0&&b<=11*arms)){
       int id=-1;
       for(int k=0;k<2*arms;k++){
         if((g==pads[k]&&b==target[k/2])||(h==pads[k]&&a==target[k/2])){id=k;break;}
       }
       if(id<0){stats[1]++;continue;}
       mj_contactForce(m,d,i,f);force[j*2*arms+id]+=fmax(f[0],0.);
       if(-ct->dist>stats[2])stats[2]=-ct->dist;
     }else if(sample){
       for(int k=0;k<count;++k){
         int mask=0;
         if((a==obj[k]&&b==obj[count])||(b==obj[k]&&a==obj[count]))mask|=1;
         if((a==obj[k]&&!b)||(b==obj[k]&&!a))mask|=2;
         if((a==obj[k]&&b==obj[0])||(b==obj[k]&&a==obj[0]))mask|=4;
         support[(j/32)*count+k]|=mask;
       }
     }
   }
 }
 for(int k=0;k<mjNWARNING;k++)if(d->warning[k].number)return k+1;
 return 0;
}
