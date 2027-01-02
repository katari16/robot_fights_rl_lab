// The AGILE group delays and torque envelope match fighter/actuators.py.
// One thread per motor. All delays are in physical substeps.
extern "C" __global__ void motors(
    const float* q, const float* v, const float* target, const int* delay,
    const float* params, float* history, const int* tick, float* ctrl, int n, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int a = i / 29, j = i % 29;
    int t = tick[0];
    history[(t % depth)*n+i] = target[i];
    int prev = max(0, t-delay[i]) % depth;
    float speed = params[3*29+j], effort = params[2*29+j], sat = params[4*29+j];
    float dq = v[35*a+6+j];
    float tau = params[j]*(history[prev*n+i]-q[36*a+7+j])-params[29+j]*dq;
    float corner = 1.f + effort / sat;
    float rel = fmaxf(-corner, fminf(corner,dq/speed));
    float lo = fmaxf(-effort, sat*(-1.f-rel));
    float hi = fminf(effort, sat*(1.f-rel));
    ctrl[i] = fminf(hi,fmaxf(lo,tau));
}

// For the elliptic cone the first three constraint rows are normal and
// tangential force. Contact frame rows are expressed in world coordinates.
// Signed role per seat. Targets 1, gloves 2/3, feet 4/5, shins 7/8.
// Legacy rings use 4 for both right shin and foot and leave the left uncoded.
extern "C" __global__ void contacts(const int* count, const int* world,
    const int* geom, const int* dim, const int* adr, const float* frame,
    const float* efc, const int* codes, const long long* skill,
    const float* pos, const float* body, int knee, int body_stride, int nbody,
    float* samples, int capacity, int stride, int njmax) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= capacity || k >= count[0]) return;
    int a = codes[geom[k*2]], b = codes[geom[k*2+1]];
    if (a*b >= 0) return;
    int sign = 1;
    if (abs(a)==1) { int tmp=a; a=b; b=tmp; sign=-1; }
    int w=world[k], side=2*w+(a<0);
    if (abs(b)!=1 || abs(a)<2) return;
    // New repertoire separates the two shins and feet. A knee must contact
    // through the proximal part of the actual shin shell, never through a foot.
    int limb = abs(a), move = (int)skill[side];
    if (move == 6) {
        if (limb != 7) return;
        int offset = 3*(w*nbody + knee + (side%2)*body_stride);
        float dx=pos[3*k]-body[offset], dy=pos[3*k+1]-body[offset+1], dz=pos[3*k+2]-body[offset+2];
        if (dx*dx+dy*dy+dz*dz > .11f*.11f) return;
    } else if (limb!=move && !(move==4 && limb==7) && !(move==5 && limb==8)) return;
    int first = adr[stride*k];
    if (first < 0 || first >= njmax) return;
    float normal=efc[njmax*w+first];
    if (fabsf(normal)<=0.1f) return;
    float* dst = samples+side*4;
    if (fabsf(normal)>=10.f) atomicExch(dst+3,1.f);
    for (int j=0;j<3;j++) {
        float net=0.f;
        for (int i=0;i<min(3,dim[k]);i++) {
            int idx=adr[stride*k+i];
            if (idx>=0 && idx<njmax) net += efc[njmax*w+idx]*frame[k*9+3*i+j];
        }
        atomicAdd(dst+j,sign*net);
    }
}

// One row per robot. Lane columns: points, cumulative forward impulse, peak,
// strike age in ticks (-1 before scoring), axis XY, current impulse,
// bounded reward, max torque fraction, invalid flag, consecutive low ticks,
// min height and worst tilt cosine. Reset strike age on a new command.
extern "C" __global__ void measure(
    const float* q, const float* v, const float* samples, const bool* active,
    float* lane, const int* ncon, const int* nefc, const float* ctrl,
    const float* params, int* tick, int cap, int njmax, int agents, int substeps,
    const float* limits, float* safety) {
    int a=blockIdx.x*blockDim.x+threadIdx.x;
    if(a>=agents) return;
    float* r=lane+13*a;
    const float* f=samples+4*a;

    if(ncon[0]>cap || nefc[a/2]>njmax) r[9]=1.f;
    float max_tau=0;
    float* stats=safety+a*5;
    for(int j=0;j<29;j++) {
        float angle=q[36*a+7+j],speed=fabsf(v[35*a+6+j]);
        stats[0]=fmaxf(stats[0],speed);
        stats[1]=fmaxf(stats[1],speed/params[3*29+j]);
        stats[2]=fmaxf(stats[2],fmaxf(limits[2*j]-angle,angle-limits[2*j+1]));
        if(fabsf(ctrl[29*a+j])>=.999f*params[58+j]) stats[3]+=1.f;
        if(!isfinite(ctrl[29*a+j])) r[9]=1.f;
        max_tau=fmaxf(max_tau,fabsf(ctrl[29*a+j])/params[58+j]);
    }
    r[8]=fmaxf(r[8],max_tau);
    if (max_tau>1.00001f) r[9]=1.f;
    if (r[3]<0 && active[a] && f[3]) {
        r[0]+=1.f;
        r[3]=0.f;
        float dx=q[36*(a^1)]-q[36*a],dy=q[36*(a^1)+1]-q[36*a+1];
        float inv=rsqrtf(fmaxf(1e-18f,dx*dx+dy*dy));
        r[4]=dx*inv; r[5]=dy*inv;
    }
    if (r[3]>=0 && r[3]<5*substeps) {
        if(f[3]) stats[4]+=.02f/substeps;
        float delta=(0.02f/substeps)*(r[4]*f[0]+r[5]*f[1]);
        float prev=tanhf(fmaxf(r[6],0.f)*0.2f);
        r[6]+=delta;
        r[7]+=tanhf(fmaxf(r[6],0.f)*0.2f)-prev;
        r[1]+=delta;
        r[2]=fmaxf(r[2],sqrtf(f[0]*f[0]+f[1]*f[1]+f[2]*f[2]));
        r[3]+=1.f;
    }
    const float* p=q+a*36;
    float up=1.f-2.f*(p[4]*p[4]+p[5]*p[5]);
    r[11]=fminf(r[11],p[2]);
    r[12]=fminf(r[12],up);
    if(a==0) tick[0]++;
    r[10]=(p[2]>.55f && up>.7f) ? 0.f : r[10]+1.f/substeps;
    for(int j=0;j<36;j++)
        if (!isfinite(p[j]) || (j<35 && !isfinite(v[a*35+j]))) r[9]=1.f;
}

// Restore just the finished worlds, including attention history, in place.
extern "C" __global__ void restore(float* dst, const float* src, const bool* reset,
                                   int count, int width, int worlds) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count && reset[(i/width)%worlds]) dst[i]=src[i];
}

// For single-strike trials only. geom_xpos describes the pre-integration pose
// used by the contact solver. Sample every substep, including outside the window,
// so the first eligible sample has a real preceding position.
extern "C" __global__ void velocity(
    const float* geom, const long long* ids, const long long* role,
    const float* lane, const float* q, const int* tick, float* last,
    float* out, int ngeom, int agents, int hz) {
    int a=blockIdx.x*blockDim.x+threadIdx.x;
    if(a>=agents) return;
    const float* r=lane+13*a;
    float* stats=out+4*a;
    for(int j=0;j<3;j++) {
        const float* p=geom+3*(ngeom*(a/2)+ids[3*(a%2)+j]);
        float* prev=last+9*a+3*j;
        if(role[a]==j+2 && r[3]<=1.f) {
            float vx=(p[0]-prev[0])*hz, vy=(p[1]-prev[1])*hz, vz=(p[2]-prev[2])*hz;
            float dx=q[36*(a^1)]-q[36*a], dy=q[36*(a^1)+1]-q[36*a+1];
            float forward=(vx*dx+vy*dy)*rsqrtf(fmaxf(1e-18f,dx*dx+dy*dy));
            stats[0]=fmaxf(stats[0],forward);
            if(r[3]==1.f) {
                stats[1]=forward;
                stats[2]=sqrtf(vx*vx+vy*vy+vz*vz);
                stats[3]=(tick[0]-1.f)/hz;
            }
        }
        for(int k=0;k<3;k++) prev[k]=p[k];
    }
}

// Optional read-only diagnostic. Run after measure, so tick is the completed
// physical substep. Keep both the first >=.02 rad event and the worst event.
// Contact forces describe eligible outgoing limb/target contacts, not all contacts.
extern "C" __global__ void joint_events(
    const float* q, const float* v, const float* target, const float* history,
    const int* delay, const float* ctrl, const float* params, const float* limits,
    const int* tick, const long long* skill, const long long* frame,
    const bool* active, const float* samples, const int* nefc,
    float* events, int agents, int depth) {
    int a=blockIdx.x*blockDim.x+threadIdx.x;
    if(a>=agents) return;
    for(int j=0;j<29;j++) {
        float angle=q[36*a+7+j], lo=limits[2*j], hi=limits[2*j+1];
        float excess=fmaxf(lo-angle,angle-hi);
        if(excess<.02f) continue;
        for(int kind=0;kind<2;kind++) {
            float* out=events+(2*a+kind)*20;
            if(out[1]>=0 && (kind==0 || excess<=out[0])) continue;
            int prev=max(0,tick[0]-1-delay[29*a+j])%depth;
            out[0]=excess; out[1]=j; out[2]=tick[0];
            out[3]=(angle<lo)?-1.f:1.f; out[4]=angle;
            out[5]=lo; out[6]=hi; out[7]=target[29*a+j];
            out[8]=history[prev*agents*29+29*a+j];
            out[9]=v[35*a+6+j]; out[10]=ctrl[29*a+j];
            out[11]=fabsf(ctrl[29*a+j])/params[58+j];
            out[12]=(float)skill[a]; out[13]=(float)frame[a];
            out[14]=active[a]?1.f:0.f;
            for(int k=0;k<4;k++) out[15+k]=samples[4*a+k];
            out[19]=(float)nefc[a/2];
        }
    }
}
