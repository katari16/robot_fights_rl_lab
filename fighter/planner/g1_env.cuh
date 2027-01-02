// Warp owns stepping and resets. The shared trainer owns its GPU IO buffers.
#define PUF_BACKEND PUF_GPU
#define OBS_SIZE 223
#define NUM_ATNS 1
#define ACT_SIZES {33}
typedef float obs_t;
#include "pufferenv.h"
struct Log { float n; };
struct Env { Log log; int num_agents, rng, tag, boundary_reached; Agent agents[1]; };
void puf_init(Env*, Dict*) { abort(); }
void puf_step(Env*) { abort(); }
void puf_render(Env*) { abort(); }
void puf_reset(Env*) {}
void puf_log(Log*, Dict*) {}
void puf_bind_stream(cudaStream_t) {}
Env* puf_vec_create(int n, Dict*, obs_t*, float*, float*, float*) {
    Env* env = nullptr;
    cudaMalloc(&env, n*sizeof(Env));
    cudaMemset(env, 0, n*sizeof(Env));
    return env;
}
void puf_close(Env* env) { cudaFree(env); }
