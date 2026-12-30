// One small step of cloth, in Metal and in C++. Threads keep their length, bending costs what the cloth says, weight
// pulls, skin pushes and holds. A step is short, so one pass over the threads in each is enough.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define CALL kernel void
#define AT uint i [[thread_position_in_grid]]
#else
#include <cmath>
#include <algorithm>
using namespace std;
typedef float float4 __attribute__((vector_size(16)));
typedef int int4 __attribute__((vector_size(16)));
#define device
#define constant const
#define CALL static void
#define AT int i
#endif
#define SHEET device float4 *state, device const int4 *beside, device const float4 *yarn, device const int4 *seam, \
    device int *at, device const float4 *skin, device const int *ring, device const float4 *home, device float4 *film, \
    constant float4 *load, constant int4 *tick, AT
// home: where each point is held and how firmly, at every key. At the first one the place on the table
// state: where the points are, now and next in turn, where they came from, likewise, and how far skin or a fold pushed them
// at: what each point touches of the skin, of the head and of the cloth, as it was and as it becomes, in turn
// load: how far the wind goes in a step and how much of the way out of the skin cloth goes in a step, bend smooth press drag, gap friction
// how far out of the skin at most and give, points of the cloth and of the skin, room between folds and the square of how close on the table two points
// still count as one place, what a change of pace of the place all is measured from does and how high the floor is there, weight
// tick: offsets of this and the next state, the first of a list and the count of steps or what to do in a square, the two keys and the steps between them,
// what an earlier round came to at those keys and how much of that to follow, in thousandths

inline float dot3(float4 a,float4 b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }

inline float floorHeight(constant float4 *load,constant int4 *tick) {
    return load[4][3]+load[0][2]*float(tick[1][2]);
}

// How far cloth is bent beyond what was pressed into it, which is given in micrometres.
inline float4 bent(float4 d,int4 pressed,int axis,float stiffness) {
    float rest=float(pressed[axis])*1.e-6f;
    d[3]=0;
    // In a tube a sharp fold takes up its own room. Resist doubling back before the rows exchange sides.
    if (pressed[3]) stiffness+=min(.032f,100.f*dot3(d,d));
    return d*(1-rest/max(sqrt(dot3(d,d)+1.e-16f),.5f*rest+1.e-8f))*min(.1f,stiffness);
}

CALL fall(SHEET) {
    int n=load[3][0], C=tick[0][0], N=tick[0][1], P=2*n+C;
    float4 p=state[C+i], vel=p-state[P+i], mean=vel*0.f, push=mean, out_=state[4*n+i];
    // What had to be pushed out takes no speed along. Where a seam or a thread held against that, there is none.
    vel-=out_*clamp(dot3(vel,out_)/(dot3(out_,out_)+1.e-16f),0.f,1.f);
    out_*=0.f;
    int sides=0;
    // A fold pushes the three points it runs through with one stiffness, that of its middle, so all pushes add up to
    // none. The fourth number of a point says how much stiffer than the cloth alone it is, where that lies double.
    float bend=load[1][0];
    // The first row has the four beside a point, the second those behind them, also across a seam, and the third how far it
    // was pressed out of the line between the ones to its sides and between those above and below, its place in the pile
    // and the offset of the limb inside it, if any.
    for (int j=0;j<4;j+=2) {
        int l=beside[3*i][j], r=beside[3*i][j+1], ll=beside[3*i+1][j], rr=beside[3*i+1][j+1];
        if (l>=0) { mean+=state[C+l]-state[P+l]; ++sides; }
        if (r>=0) { mean+=state[C+r]-state[P+r]; ++sides; }
        if (l>=0 && r>=0) push+=bent(state[C+l]+state[C+r]-p*2.f,beside[3*i+2],j/2,bend*(1+p[3]))*2.f;
        if (ll>=0) push-=bent(state[C+ll]+p-state[C+l]*2.f,beside[3*l+2],j/2,bend*(1+state[C+l][3]));
        if (rr>=0) push-=bent(state[C+rr]+p-state[C+r]*2.f,beside[3*r+2],j/2,bend*(1+state[C+r][3]));
    }
    vel+=(mean/float(max(1,sides))-vel)*load[1][1];
    if (tick[1][2]==1) { vel+=load[4]; vel[3]=0; }
    // Air presses on the face of cloth and slips along it.
    float4 wind=load[0]-vel, face=wind*0.f, q, old=p;
    {
        int4 by=beside[3*i];
        float4 x=(by[1]<0 ? p : state[C+by[1]])-(by[0]<0 ? p : state[C+by[0]]), y=(by[3]<0 ? p : state[C+by[3]])-(by[2]<0 ? p : state[C+by[2]]);
        face[0]=x[1]*y[2]-x[2]*y[1]; face[1]=x[2]*y[0]-x[0]*y[2]; face[2]=x[0]*y[1]-x[1]*y[0];
        face/=sqrt(dot3(face,face)+1.e-20f);
    }
    float drag=load[1][3], limit=load[1][2];
    vel+=wind*(.15f*drag)+face*(.85f*drag*dot3(wind,face))+push;
    vel[2]-=load[5][0];
    vel[3]=0;
    float speed=sqrt(dot3(vel,vel)+1.e-20f);
    q=p+vel*min(1.f,limit/speed);
    // Cloth meets itself. Each point keeps an eye on the nearest one that is not beside it on the table. It looks around
    // that one, asks its neighbours for theirs and tries two at random, so a meeting found once spreads along the fold.
    int pace=tick[0][3], was=3*n*(pace%2), new_=3*n*((pace+1)%2), own=was+2*n, mate=at[own+i], best=-1;
    float4 table=home[i], away=vel*0.f;
    float near=1.6e-3f, gap=load[3][2];
    for (int j=0;j<11;++j) {
        int k;
        if (j<1) k=mate;
        else if (j<5) k=mate<0 ? -1 : beside[3*mate][j-1];
        else if (j<9) {
            int b=beside[3*i][j-5];
            k=b<0 ? -1 : at[own+b];
            if (k>=0) k=beside[3*k][(j-5)^1];
        }
        else k=int(((unsigned int)(i)*2654435761u+(unsigned int)(pace*2+j)*1597334677u)>>7)%n;
        if (k<0) continue;
        float4 d=p-state[C+k];
        float r=dot3(d,d);
        if (r>=near) continue;
        float4 t=table-home[k];
        if (dot3(t,t)<load[3][3]) continue;
        near=r; best=k; away=d;
    }
    at[new_+2*n+i]=best;
    int pile=best<0 ? 0 : beside[3*i+2][2]-beside[3*best+2][2];
    if (pile) {
        // A collar lies on what it is folded over, whichever way they met.
        int s=at[was+i], t=at[was+best];
        if (s<0) s=at[was+n+i];
        if (t<0) t=at[was+n+best];
        device const float4 *on=skin+2*int(load[3][1])*tick[1][0];
        // Both of a pair go by one direction, and only where they lie on something. What hangs has no outer side.
        float4 up=s<0 || t<0 ? p*0.f : (on[2*s+1]+on[2*t+1])*(pile>0 ? 1.f : -1.f), far=s<0 ? p : p-on[2*s];
        up[3]=0;
        float long_=sqrt(dot3(up,up)+1.e-14f);
        up/=long_;
        float high=dot3(away,up);
        // Only where one is over the other, not beside it.
        if (long_>1 && dot3(far,far)<3.6e-3f && near-high*high<gap*gap) {
            near=max(0.f,high);
            near*=near;
            away=up;
        }
    }
    if (best>=0 && near<gap*gap) {
        near=sqrt(near+1.e-14f);
        away/=sqrt(dot3(away,away)+1.e-14f);
        float out=.3f*(gap-near);
        // It holds on to itself as it does to what it lies on.
        float4 slide=p-state[P+i]-state[C+best]+state[P+best];
        slide-=away*dot3(slide,away);
        slide[3]=0; away[3]=0;
        q+=away*out-slide*min(.4f,load[2][1]*out/sqrt(dot3(slide,slide)+1.e-16f));
        out_+=away*out;
    }
    int m=load[3][1];
    float u=float(tick[1][2])/float(tick[1][3]);
    device const float4 *A=skin+2*m*tick[1][0], *B=skin+2*m*tick[1][1];
    // The waistband is a ring that sits on the hips. It gives a little when the seat is under strain.
    float4 stay=home[n*tick[1][0]+i], next=home[n*tick[1][1]+i];
    float hold=stay[3];
    if (hold>0) q+=(stay+(next-stay)*u-q)*hold;
    if (tick[2][0]>=0) {
        // End the round where it began, without a jump.
        stay=film[tick[2][0]+i]+(film[tick[2][1]+i]-film[tick[2][0]+i])*u;
        // It takes over the speed of the other way first. A push that only moved the place would be a blow.
        float nearer=(tick[2][2]+(tick[2][3]-tick[2][2])*u)*1.e-6f;
        q+=(p+(film[tick[2][1]+i]-film[tick[2][0]+i])*(1.f/tick[1][3])+(stay-p)*nearer-q)*min(1.f,40*nearer);
    }
    // It follows what it is worn on, and the head on its own, which a raised shoulder comes close to.
    for (int who=0;who<2;++who) {
        int s=at[was+who*n+i], close=s;
        at[new_+who*n+i]=s;
        if (s<0) continue;
        float4 normal=q*0.f, moved=normal, off=normal;
        float sum=0, depth=0, best=1.e9f;
        // A rigid head has neighbours at most 4 cm apart. Beyond twice that
        // distance only the walk to the nearest point matters.
        if (who) {
            float4 d=q-A[2*s]-(B[2*s]-A[2*s])*u;
            best=dot3(d,d);
            if (best>6.4e-3f) {
                for (int j=0;j<8;++j) {
                    int k=ring[8*s+j];
                    if (k<0) break;
                    d=q-A[2*k]-(B[2*k]-A[2*k])*u;
                    float r=dot3(d,d);
                    if (r<best) { best=r; close=k; }
                }
                at[new_+n+i]=close;
                continue;
            }
        }
        for (int j=-1;j<8;++j) {
            int k=j<0 ? s : ring[8*s+j];
            if (k<0) break;
            float4 move=A==B ? q*0.f : B[2*k]-A[2*k];
            float4 d=q-A[2*k]-move*u;
            float r=dot3(d,d), w=1/((r+4.e-5f)*(r+4.e-5f));
            if (r<best) { best=r; close=k; }
            float4 up=A[2*k+1];
            if (A!=B) up+=(B[2*k+1]-up)*u;
            sum+=w;
            depth+=w*dot3(d,up);
            normal+=up*w;
            off+=d*w;
            moved+=move*w;
        }
        at[new_+who*n+i]=close;
        if (best>1.6e-3f) continue;
        normal[3]=0;
        float push_=sqrt(dot3(normal,normal)+1.e-14f);
        normal/=push_;
        // Flesh that is folded into itself pushes nowhere. What it squeezes lies flat on it and goes along.
        float flat=max(0.f,.8f-push_/sum)*max(0.f,1-best/6.e-4f);
        q-=(q-old-moved/(sum*float(tick[1][3])))*(.5f*flat);
        q-=off*=.05f*flat/sum;
        out_-=off;
        // Flesh gives way a little, and nothing is thrown out at once.
        depth=min((load[2][0]-depth/sum)*load[0][3],load[2][2]);
        if (depth<=0) continue;
        q+=normal*depth;
        out_+=normal*depth;
        float4 slide=q-old-moved/(sum*float(tick[1][3]));
        slide[3]=0;
        slide-=normal*dot3(slide,normal);
        float len=sqrt(dot3(slide,slide)+1.e-16f);
        q-=slide*min(1.f,load[2][1]*(tick[2][0]<0 && tick[2][1] ? .1f : 1.f)*depth/len);
    }
    q[2]=max(q[2],floorHeight(load,tick));
    q[3]=p[3];
    state[N+i]=q;
    state[2*n+N+i]=old;
    state[4*n+i]=out_;
}

// How far a thread moves the points at its ends, to have the length it was cut to. It gives a little when pulled.
inline float4 taut(float4 d,float rest,float give) {
    d[3]=0;
    float len=sqrt(dot3(d,d)+1.e-14f), over=len-rest;
    return d*(.5f*(over>0 ? max(0.f,over-rest*give) : over)/len);
}

// One square of the weave: its two slants, its four threads or both. At an edge it may have only two points.
CALL pull(SHEET) {
    int k=2*(tick[0][2]+i), N=tick[0][1], what=tick[0][3];
    float4 at_=yarn[k], rest=yarn[k+1];
    int a=int(at_[0]), b=int(at_[1]), c=a+int(at_[2]), d=b+int(at_[2]);
    float give=load[2][3], soft=at_[3], slant=sqrt((rest[0]+rest[1])*(rest[0]+rest[1])+(rest[2]+rest[3])*(rest[2]+rest[3]))*.5f;
    device float4 *p=state+N;
    float4 A=p[a], B=p[b], C=p[c], D=p[d], t;
    if (soft>0 && what&1) {
        t=taut(D-A,slant,give)*soft; A+=t; D-=t;
        t=taut(C-B,slant,give)*soft; B+=t; C-=t;
    }
    if (c!=a && what&2) {
        t=taut(C-A,rest[2],give); A+=t; C-=t;
        if (b!=a) { t=taut(D-B,rest[3],give); B+=t; D-=t; }
    }
    if (b!=a && what&2) {
        t=taut(B-A,rest[0],give); A+=t; B-=t;
        if (c!=a) { t=taut(D-C,rest[1],give); C+=t; D-=t; }
    }
    p[a]=A;
    if (b!=a) p[b]=B;
    if (c!=a) p[c]=C;
    if (b!=a && c!=a) p[d]=D;
}

CALL sew(SHEET) {
    int n=load[3][0], N=tick[0][1], many=0;
    int4 s=seam[i], limbs=s;
    float4 mean=load[0]*0.f;
    for (int j=0;j<4 && s[j]>=0;++j) {
        mean+=state[N+s[j]];
        // One point per limb. At the fork both trouser legs meet here.
        limbs[j]=beside[3*s[j]+2][3];
        for (int k=0;k<j;++k) if (limbs[k]==limbs[j]) limbs[k]=0;
        ++many;
    }
    float4 sewn=mean/float(many), q=sewn;
    // Test the sewn position. A thread pulled after contact can go through
    // the limb, especially where there is little flesh between it and bone.
    for (int l=0;l<many;++l) {
        int limb=limbs[l], point=s[l];
        if (!limb) continue;
        int m=load[3][1];
        float u=float(tick[1][2])/float(tick[1][3]);
        device const float4 *A=skin+2*m*tick[1][0], *B=skin+2*m*tick[1][1];
        float4 joint=A[limb+1]+(B[limb+1]-A[limb+1])*u;
        // Two tapers meet at the elbow or knee. They widen past the ends,
        // where a hand or shoulder stops a cuff that is free to slip and turn.
        for (int k=limb;k<=limb+2;k+=2) {
            float4 axis=A[k]+(B[k]-A[k])*u-joint, d=q-joint;
            float length2=dot3(axis,axis)+1.e-16f, along=max(0.f,dot3(d,axis)/length2);
            float radius=joint[3]+min(1.f,along)*axis[3];
            if (along>1) radius+=(along-1)*sqrt(length2);
            d-=axis*along;
            if (dot3(d,d)>2*radius*radius) continue;
            // Both ends of a thread stay outside the same plane, taken from
            // its last midpoint. Otherwise the thread can cut across the bone.
            int C=tick[0][0];
            float slope=along>1 ? sqrt(length2) : axis[3];
            for (int j=0;j<2;++j) {
                int other=beside[3*point][j];
                if (other<0) continue;
                float4 out=(state[C+point]+state[C+other])*.5f-joint;
                out-=axis*max(0.f,dot3(out,axis)/length2);
                out/=sqrt(dot3(out,out)+1.e-16f);
                float depth=radius-dot3(out,d);
                if (depth<=0) continue;
                float4 push=(out-axis*(slope/length2))*(depth*length2/(length2+slope*slope));
                push[3]=0;
                q+=push;
                d+=push;
            }
        }
    }
    q[2]=max(q[2],floorHeight(load,tick));
    for (int j=0;j<many;++j) {
        state[N+s[j]]=q;
        state[4*n+s[j]]+=q-sewn;
    }
}

CALL keep(SHEET) { film[int(load[3][0])*tick[0][2]+i]=state[tick[0][1]+i]; }
#ifndef __METAL_VERSION__
#undef device
#undef constant
#endif
