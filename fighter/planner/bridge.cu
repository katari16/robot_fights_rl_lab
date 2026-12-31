// Single GPU, one PufferLib trainer per process. Warp advances between policy calls.
#define ENV_HEADER "g1_env.cuh"
#define PUFFER_ENV_NAME "g1"
#define PRECISION_FLOAT
#include "pufferl.cu"

static cudaEvent_t ready;
static void wait_for(cudaStream_t src, cudaStream_t dst) {
    cudaEventRecord(ready, src);
    cudaStreamWaitEvent(dst, ready);
}

extern "C" PuffeRL* g1_create(const char* config, int n, int horizon, int seed, int epochs) {
    Ini ini = {};
    puf_ini_load_file(&ini, config);
    auto set = [&](const char* key, int value) {
        char buf[64]; snprintf(buf, sizeof buf, "%d", value);
        puf_ini_put(&ini, key, buf);
    };
    set("base.seed", seed);
    set("base.async", 0);
    set("base.cudagraphs", -1);
    set("base.reset_every_horizon", 0);
    set("vec.total_agents", n);
    set("vec.num_buffers", 1);
    set("policy.num_layers", 2);
    set("policy.hidden_size", 256);
    set("train.horizon", horizon);
    set("train.minibatch_size", n*horizon < 8192 ? n*horizon : 8192);
    set("train.total_timesteps", n*horizon*epochs);
    set("train.replay_ratio", 1);
    set("train.anneal_lr", 1);
    puf_ini_put(&ini, "train.learning_rate", "0.0001");
    puf_ini_put(&ini, "train.ent_coef", "0.001");
    puf_ini_put(&ini, "train.gamma", "0.9998844821426083");
    puf_ini_put(&ini, "train.gae_lambda", "0.9978673240629938");
    TrainContext ctx = {};
    ctx.world_size = 1;
    auto* p = create_pufferl(&ini, &ctx);
    puf_ini_free(&ini);
    cudaEventCreateWithFlags(&ready, cudaEventDisableTiming);
    return p;
}

// Override only the starting rate of the native cosine schedule.
extern "C" int g1_learning_rate(PuffeRL* p, float rate) {
    p->hypers.lr = rate;
    return cudaMemcpy(p->muon.lr, &rate, sizeof(rate), cudaMemcpyHostToDevice);
}

extern "C" int g1_forward(PuffeRL* p, int t, const float* obs, const float* reward,
        const float* done, const unsigned char* mask, float* actions, float* outputs,
        cudaStream_t caller) {
    auto stream = p->streams[0];
    wait_for(caller, stream);
    int n = p->hypers.total_agents;
    auto copy = [&](void* dst, const void* src, size_t bytes) {
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream);
    };
    copy(p->env.obs.data, obs, n*OBS_SIZE*sizeof(float));
    copy(p->env.rewards.data, reward, n*sizeof(float));
    copy(p->env.terminals.data, done, n*sizeof(float));
    copy(p->env.action_mask.data, mask, n*33);
    pufferl_forward_step(p, 0, t, stream);
    copy(actions, p->env.actions.data, n*sizeof(float));
    auto* dec = (DecoderActivations*)p->policies[0].buf_acts[0].decoder;
    copy(outputs, dec->out.data, n*34*sizeof(float));
    wait_for(stream, caller);
    return cudaGetLastError();
}

extern "C" int g1_train(PuffeRL* p, float* metrics) {
    wait_for(p->streams[0], p->train_stream);
    train_impl(p, nullptr);
    float losses[NUM_LOSSES];
    cudaMemcpyAsync(losses, p->losses, sizeof losses, cudaMemcpyDeviceToHost, p->train_stream);
    cudaMemsetAsync(p->losses, 0, sizeof losses, p->train_stream);
    cudaError_t status = cudaStreamSynchronize(p->train_stream);
    if (status != cudaSuccess) return status;
    if (!(losses[LOSS_N] > 0)) return -1;
    static_assert(LOSS_N == 8);
    for(int i=0; i<LOSS_N; i++) metrics[i] = losses[i]/losses[LOSS_N];
    return cudaGetLastError();
}

// Preserve recurrent state across rollout boundaries and temporary evaluations.
extern "C" size_t g1_state(PuffeRL* p, int part, void* host, int load, int epoch) {
    Float w = p->policies[0].master_weights;
    void* data[] = {w.data, p->muon.mb.data, p->rng_states[0], p->rng_offset, p->policies[0].buffer_states[0].data};
    size_t sizes[] = {numel(w.shape)*sizeof(float), numel(p->muon.mb.shape)*sizeof(float),
        p->hypers.total_agents*sizeof(*p->rng_states[0]), 2*sizeof(long), numel(p->policies[0].buffer_states[0].shape)*sizeof(float)};
    if (!host) return sizes[part];
    if (cudaDeviceSynchronize() != cudaSuccess) return 0;
    if (load) p->epoch = epoch;
    auto status = load ? cudaMemcpy(data[part],host,sizes[part],cudaMemcpyHostToDevice)
                       : cudaMemcpy(host,data[part],sizes[part],cudaMemcpyDeviceToHost);
    return status == cudaSuccess ? sizes[part] : 0;
}
