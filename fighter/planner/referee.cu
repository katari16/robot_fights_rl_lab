// Compile the pinned sources together. Rename three colliding static helpers
// in this translation unit without modifying upstream files.
#define REK_G1_CUDA_DEVICE 1
#include "g1_combat_tick.h"
#include "native5/normalized_reward.h"
#define valid_flag fall_flag
#define validate_state fall_state_valid
#include "g1_fall_state.c"
#undef valid_flag
#undef validate_state
#include "g1_fight_state.c"
#define binary_flag hit_flag
#include "g1_hit_detector.c"
#undef binary_flag
#include "g1_combat_tick.c"

struct State {
    RekG1CombatArenaState arena;
    RekG1FallState fall[2];
    int move[2];
};
static_assert(sizeof(State) <= 512);
constexpr int CAP = 16;
struct Facts {
    unsigned feet[2], nonfeet[2];
    int count, pairs[CAP];
};
static_assert(sizeof(Facts) == (5+CAP)*4);
struct Tag { int seat, body, slot, zone, floor; };
struct Clip { float apex, lead, release, limb; };

extern "C" __global__ void gather(
    const int* count, const int* world, const int* geom, const Tag* tags,
    int* seen, Facts* facts, const int* tick, int ng, int capacity) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= capacity || k >= *count) return;
    int a = geom[2*k], b = geom[2*k+1], w=world[k];
    if (a>b) { int tmp=a; a=b; b=tmp; }
    Tag x=tags[a], y=tags[b];
    Facts& f=facts[w];
    if (x.floor || y.floor) {
        Tag z=x.floor ? y:x;
        if (z.seat<0) return;
        if (z.slot==2 || z.slot==3) atomicOr(&f.feet[z.seat],1u);
        else atomicOr(&f.nonfeet[z.seat],1u<<((z.body-1)%30));
        return;
    }
    if (x.seat<0 || y.seat<0 || x.seat==y.seat || (x.slot<0 && y.slot<0)) return;
    int prev=atomicExch(&seen[(w*ng+a)*ng+b], *tick);
    if (prev>=*tick-1) return;
    for (int j=0; j<2; ++j) {
        if ((j ? y:x).slot<0) continue;
        int idx=atomicAdd(&f.count,1);
        if (idx<CAP) f.pairs[idx]=j ? b*ng+a : a*ng+b;
    }
}

extern "C" __global__ void judge(
    char* states, const Facts* facts, const Tag* tags, const Clip* clips,
    const float* q, const float* pos, const float* cvel,
    const long long* skill, const long long* frame, const bool* active,
    const int* tick, float* totals, bool* ended, int* errors,
    int n, int ng, int nb, int warmup, float standing) {
    int w=blockIdx.x*blockDim.x+threadIdx.x;
    if (w>=n || ended[w] || *tick<=warmup || errors[w]) return;
    int step=*tick-warmup;
    State& s=*reinterpret_cast<State*>(states+512*w);
    const Facts& f=facts[w];
    if (step==1) {
        if (rek_g1_combat_arena_init(&s.arena)) { errors[w]=1; return; }
        for (int j=0;j<2;j++) {
            s.move[j]=0;
            if (rek_g1_fall_state_init(&REK_G1_FALL_CONFIG_F84F1874,&s.fall[j])) {
                errors[w]=2; return;
            }
        }
    }
    if (f.count>CAP) { errors[w]=3; return; }
    RekG1CombatSubstepInput in={};
    in.delta_seconds=.002f;
    in.time_remaining_seconds=fmaxf(0.f,s.arena.fight.time_remaining_seconds-.002f);
    RekG1FallStepResult falls[2]={};
    for (int j=0;j<2;j++) {
        int row=2*w+j;
        if (frame[row]==1 && (step-1)%10==0) ++s.move[j];
        const float* p=q+36*row;
        float up=1.f-2.f*(p[4]*p[4]+p[5]*p[5]);
        RekG1FallSample sample={};
        sample.tracking_active=1;
        sample.tilt_degrees=acosf(fminf(1.f,fmaxf(-1.f,up)))*57.2957795f;
        sample.pelvis_height_ratio=p[2]/standing;
        sample.has_foot_body_contact=f.feet[j]!=0;
        sample.both_feet_off_floor=!f.feet[j];
        sample.distinct_nonfoot_body_contact_count=__popc(f.nonfeet[j]);
        sample.fixed_delta_seconds=.002f;
        if (rek_g1_fall_state_step(&REK_G1_FALL_CONFIG_F84F1874,&s.fall[j],&sample,&falls[j])) {
            errors[w]=4; return;
        }
        in.fall_phase[j]=falls[j].next_state.phase;
        in.fall_events[j]=falls[j].events;
    }
    RekG1ImpactEvent events[2]={};
    RekG1HitContact hits[CAP];
    in.contact_count=f.count;
    in.contacts=hits;
    int previous=-1;
    for (int i=0;i<f.count;i++) {
        // Canonical order even if Warp's pooled contact indices change.
        int key=INT_MAX;
        for (int j=0;j<f.count;j++)
            if (f.pairs[j]>previous) key=min(key,f.pairs[j]);
        previous=key;
        Tag x=tags[key/ng], y=tags[key%ng];
        int j=x.seat, row=2*w+j, u=w*nb+x.body, v=w*nb+y.body;
        RekG1HitContact& h=hits[i];
        h={};
        float speed2=0.f;
        for (int k=0;k<3;k++) {
            h.striker_body_position_world[k]=pos[3*u+k];
            h.target_body_position_world[k]=pos[3*v+k];
            // Public native5/measurement.cu uses the raw COM-reference triplet.
            float a=cvel[6*u+3+k], b=cvel[6*v+3+k];
            h.striker_body_linear_velocity_world[k]=a;
            h.target_body_linear_velocity_world[k]=b;
            speed2+=(a-b)*(a-b);
        }
        h.relative_speed_mps=sqrtf(speed2);
        h.time_seconds=step*.002f;
        h.striker_part=x.slot<2 ? REK_G1_BODY_PART_HAND :
            x.slot<4 ? REK_G1_BODY_PART_FOOT : REK_G1_BODY_PART_SHIN;
        h.striker_side=RekG1HandSide(x.slot%2);
        h.target_zone=RekG1BodyZone(y.zone);
        h.striker_fighter=j; h.target_fighter=1-j; h.striker_body_slot=x.slot;
        h.is_enter=1; h.round_active=s.arena.fight.phase==REK_G1_FIGHT_ROUND_ACTIVE;
        h.striker_upright=s.fall[j].phase!=REK_G1_FALL_FALLEN;
        h.target_standing=h.target_upright=s.fall[1-j].phase!=REK_G1_FALL_FALLEN;
        Clip clip=clips[skill[row]];
        if (active[row] && clip.limb) {
            events[j]={clip.apex/50.f,clip.lead/50.f,clip.release/50.f,1.f,RekG1AimLimb(int(clip.limb))};
            h.strike_intent={&events[j],1,float(frame[row]),50.f,s.move[j],1,1,0};
        }
    }
    auto config=rek_g1_current_build_hit_detector_config();
    RekG1CombatSubstepResult out={};
    auto rc=rek_g1_combat_arena_substep(&s.arena,&config,&in,&out);
    if (rc) { errors[w]=10+int(rc); return; }
    s.arena=out.next_state;
    for (int j=0;j<2;j++) {
        s.fall[j]=falls[j].next_state;
        float* t=totals+8*(2*w+j);
        t[0]+=out.score_delta[j];
        t[1]+=(in.fall_events[j]&REK_G1_FALL_EVENT_BECAME_FALLEN)!=0;
        t[2]=in.fall_phase[j]==REK_G1_FALL_FALLEN;
        t[3]+=out.score_delta[j]==1;
        t[4]+=out.score_delta[j]==2;
        t[5]+=out.score_delta[j]>=3 ? out.score_delta[j]:0;
        t[6]=step;
        t[7]=s.arena.fight.count_active[j];
    }
    // One segment stops at a physical respawn request or a round boundary.
    ended[w]=(out.signals & (REK_G1_FIGHT_SIGNAL_RESET_BOTH_TO_SPAWN |
        REK_G1_FIGHT_SIGNAL_ROUND_ENDED | REK_G1_FIGHT_SIGNAL_FIGHT_ENDED))!=0;
}

extern "C" __global__ void normalized(const float* delta, const float* falls, float* reward, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) reward[i]=rek5_normalized_reward::value(
        int(delta[i]),int(delta[i^1]),falls[i]>0 ? REK_G1_FALL_EVENT_BECAME_FALLEN:0).reward;
}
