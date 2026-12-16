// CPU z-buffer for machines without an offscreen GL context. Coordinates are in metres.
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdint>
using namespace std;
struct Vec {
    double x,y,z;
    Vec operator+(Vec a)const{return {x+a.x,y+a.y,z+a.z};}
    Vec operator-(Vec a)const{return {x-a.x,y-a.y,z-a.z};}
    Vec operator*(double s)const{return {s*x,s*y,s*z};}
    double dot(Vec a)const{return x*a.x+y*a.y+z*a.z;}
    Vec unit()const{return *this*(1/sqrt(max(dot(*this),1.e-18)));}
};
struct Mat {
    Vec a,b,c;
    Vec mul(Vec p)const{return {a.dot(p),b.dot(p),c.dot(p)};}
};
struct Vertex {Vec p; double light;};
struct Buffer {
    int w,h;
    double f;
    float* depth;
    uint8_t* rgb;
    uint8_t* mask;
    uint8_t* shadow;
    const double* color;
    uint8_t active;
    Vertex project(Vertex a)const{
        double z=1/a.p.z;
        return {{w*.5+f*a.p.x*z,h*.5+f*a.p.y*z,z},a.light*z};
    }
    void triangle(Vertex a,Vertex b,Vertex c,bool shade){
        a=project(a);b=project(b);c=project(c);
        Vec p=a.p, u=b.p-p,v=c.p-p;
        double det=u.x*v.y-u.y*v.x;
        if(abs(det)<1e-9)return;
        int l=max(0,(int)ceil(min({p.x,b.p.x,c.p.x})-.5));
        int r=min(w-1,(int)floor(max({p.x,b.p.x,c.p.x})-.5));
        int t=max(0,(int)ceil(min({p.y,b.p.y,c.p.y})-.5));
        int bot=min(h-1,(int)floor(max({p.y,b.p.y,c.p.y})-.5));
        if(l>r || t>bot)return;
        for(int y=t;y<=bot;y++)for(int x=l;x<=r;x++){
            double dx=x+.5-p.x,dy=y+.5-p.y;
            double s=(dx*v.y-dy*v.x)/det,k=(dy*u.x-dx*u.y)/det;
            if(s<0||k<0||s+k>1) continue;
            int i=y*w+x;
            double z=1/(p.z+s*u.z+k*v.z);
            if(shade){shadow[i]=255;continue;}
            if(z>=depth[i])continue;
            depth[i]=z;mask[i]=active;
            if(!rgb)continue;
            double value=z*((1-s-k)*a.light+s*b.light+k*c.light);
            for(int j=0;j<3;j++){
                double col=min(255.,color[j]*value*255.+3.);
                rgb[i*3+j]=col*color[3]+(1.-color[3])*rgb[i*3+j];
            }
        }
    }
    void clip(Vertex* a,bool shade){
        Vertex b[5];int n=0;
        for(int j=0;j<3;j++){
            Vertex v=a[j],u=a[(j+1)%3];
            if(v.p.z>=.015)b[n++]=v;
            if((v.p.z>=.015)!=(u.p.z>=.015)){
                double t=(.015-v.p.z)/(u.p.z-v.p.z);
                b[n++]={v.p+(u.p-v.p)*t,v.light+t*(u.light-v.light)};
            }
        }
        for(int j=2;j<n;j++)triangle(b[0],b[j-1],b[j],shade);
    }
};
extern "C" void draw(int w,int h,double f,float* depth,uint8_t* rgb,uint8_t* mask,
                     uint8_t* shadow,const double* color,int group,int nf,
                     const float* vertices,const int* faces,const float* normals,const int* ni,
                     const Mat* R,const Vec* pos,const Mat* view,const Vec* eye,double floor){
    Buffer out={w,h,f,depth,rgb,mask,shadow,color,(uint8_t)group};
    // Mask passes use the same triangles, near-plane clipping, depth and
    // pixel-center rules as RGB. Lighting and shadow layers have no effect.
    if(!rgb){
        for(int i=0;i<nf;i++){
            Vertex a[3];
            for(int j=0;j<3;j++){
                auto v=vertices+3*faces[3*i+j];
                Vec p=R->mul({v[0],v[1],v[2]})+*pos;
                a[j]={view->mul(p-*eye),0};
            }
            if(a[0].p.z>=.015 && a[1].p.z>=.015 && a[2].p.z>=.015)
                out.triangle(a[0],a[1],a[2],false);
            else out.clip(a,false);
        }
        return;
    }
    const Vec key=Vec{.35,-.42,1}.unit(),fill=Vec{-.65,.65,.3}.unit();
    // Memoize the last normal at each vertex. Keep the split normals at creases.
    struct Sample { Vertex a,s; int normal; unsigned generation; };
    static thread_local vector<Sample> memory;
    static thread_local unsigned gen=0;
    ++gen;
    const int count=1+*max_element(faces,faces+nf*3);
    if ((int)memory.size()<count) memory.resize(count+128);
    for(int i=0;i<nf;i++){
        Vertex a[3],s[3];
        for(int j=0;j<3;j++){
            const int k=faces[3*i+j], l=ni[3*i+j];
            Sample &e=memory[k];
            if(e.generation!=gen || e.normal!=l){
                auto v=vertices+3*k, n=normals+3*l;
                Vec p=R->mul({v[0],v[1],v[2]})+*pos;
                Vec N=R->mul({n[0],n[1],n[2]}).unit();
                double spec=max(0.,N.dot((key+(*eye-p).unit()).unit()));for(int m=0;m<5;m++)spec*=spec;
                double light=.56+.45*max(0.,N.dot(key))+.23*max(0.,N.dot(fill))+.20*spec;
                e.a={view->mul(p-*eye),light};
                e.s={view->mul(p-key*((p.z-floor)/key.z)-*eye),1};
                e.normal=l;e.generation=gen;
            }
            a[j]=e.a;s[j]=e.s;
        }
        if(a[0].p.z>=.015 && a[1].p.z>=.015 && a[2].p.z>=.015)out.triangle(a[0],a[1],a[2],false);
        else out.clip(a,false);
        if(group){
            if(s[0].p.z>=.015 && s[1].p.z>=.015 && s[2].p.z>=.015)out.triangle(s[0],s[1],s[2],true);
            else out.clip(s,true);
        }
    }
}
