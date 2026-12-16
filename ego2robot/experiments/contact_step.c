/* MuJoCo substeps for rollout-only evaluations. The registered Python
 * controller provides the IK pose, start control and feedback on each knot.
 * Scalar flag buffers describe the compiled scene, with no task-specific ids.
 */
#include <math.h>
#include <mujoco/mujoco.h>

int abi_version(void) { return mj_version(); }

int advance(const mjModel *m, mjData *d, const int *shape, const int *flags,
            const double *params, const double *u0, const double *du,
            int frames, double *xyz, double *zaxis, double *summary) {
    const int ramp=shape[0], arms=shape[1], mobile=shape[2], tray=shape[3];
    const int subject=shape[4], workspace=shape[5], npairs=shape[6];
    const int *arm=flags;
    const int *robot=arm+m->nbody;
    const int *payload=robot+m->nbody;
    const int *rim=payload+m->nbody;
    const int *site=rim+m->ngeom;
    const int *pair=site+arms;
    const int *base=pair+npairs*2;
    const double *wheels=params+6;
    int contact=0, held=0, violations=0, self_hits=0;
    double loadmax=0.,clearance=INFINITY, minheight=INFINITY;
    for (int step=0;step<frames;step++){
        if (step<ramp) {
            const double k=(double)(step+1)/ramp;
            for(int i=0;i<m->nu;i++) d->ctrl[i]=u0[i]+du[i]*k;
        }
        if(mobile){
            const double x=d->qvel[base[0]], y=d->qvel[base[1]], w=d->qvel[base[2]];
            const double yaw=d->qpos[base[3]], c=cos(yaw), s=sin(yaw);
            const double vx=c*x+s*y,vy=-s*x+c*y;
            for(int i=0;i<4;i++){
                const double *j=wheels+3*i;
                d->ctrl[base[4+i]]=fma(w,j[2],vx*j[0])+vy*j[1];
            }
        }
        mj_step(m,d);
        int bad=0, touched=0;
        for(int a=0;a<arms;a++){
            for(int k=0;k<3;k++){
                const double x=d->site_xpos[3*site[a]+k];
                xyz[(step*arms+a)*3+k]=x;
                if(workspace && (x<params[k] || x>params[3+k]))bad=1;
                else if(!workspace && !mobile && k==2 && x<params[2])bad=1;
            }
        }
        violations+=bad;
        double load=0.;
        for(int j=0;j<d->ncon;j++){
            const mjContact *t=d->contact+j;
            const int g=t->geom[0], h=t->geom[1];
            if(g<0 || h<0)return 1;
            int a=m->geom_bodyid[g], b=m->geom_bodyid[h];
            self_hits+=robot[a] && robot[b] && t->dist < -1.e-6;
            if(payload[a]){int k=a;a=b;b=k;}
            if(!robot[a] || !payload[b])continue;
            double f[6]={0.};
            mj_contactForce(m,d,j,f);
            if((rim[g] || rim[h]) && f[0]>0.)load+=f[0];
            if(f[0]>.001 && arm[a]>=0) touched |= 1<<arm[a];
        }
        contact+=touched!=0;
        held+=touched==((1<<arms)-1);
        if(load>loadmax)loadmax=load;
        if(tray){
            double height=d->xpos[3*subject+2];
            if(height<minheight)minheight=height;
            zaxis[step]=d->xmat[9*subject+8];
        }
        for(int i=0;i<npairs;i++){
            const double dist=mj_geomDistance(m,d,pair[2*i],pair[2*i+1],100.,NULL);
            if(dist<clearance)clearance=dist;
        }
    }
    summary[0]=contact; summary[1]=held; summary[2]=violations;
    summary[3]=self_hits; summary[4]=loadmax; summary[5]=clearance;
    summary[6]=minheight;
    return 0;
}
