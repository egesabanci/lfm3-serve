// Feed fixed token ids to llama.cpp and write the raw logits at fixed positions.
// usage: dump_logits model.gguf tokens.i32 positions.i32 out.f32 [ubatch]
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>

static std::vector<int32_t> read_i32(const char * p) {
    FILE * f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f) / 4; rewind(f);
    std::vector<int32_t> v(n);
    if (fread(v.data(), 4, n, f) != (size_t) n) exit(1);
    fclose(f); return v;
}

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s model tokens positions out [ubatch]\n", argv[0]); return 1; }
    auto toks = read_i32(argv[2]); auto pos = read_i32(argv[3]);
    std::set<int32_t> want(pos.begin(), pos.end());
    const int ub = argc > 5 ? atoi(argv[5]) : 512;
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 999;
    auto * model = llama_model_load_from_file(argv[1], mp); if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = toks.size() + 64; cp.n_batch = ub; cp.n_ubatch = ub;
    auto * ctx = llama_init_from_model(model, cp); if (!ctx) return 1;
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    FILE * out = fopen(argv[4], "wb");
    auto b = llama_batch_init(ub, 0, 1);
    for (size_t i = 0; i < toks.size(); i += ub) {
        b.n_tokens = 0;
        for (size_t j = i; j < toks.size() && j < i + ub; j++) {
            int k = b.n_tokens++;
            b.token[k] = toks[j]; b.pos[k] = j; b.n_seq_id[k] = 1; b.seq_id[k][0] = 0;
            b.logits[k] = want.count(j) ? 1 : 0;
        }
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed at %zu\n", i); return 1; }
        for (int k = 0; k < b.n_tokens; k++)
            if (b.logits[k]) fwrite(llama_get_logits_ith(ctx, k), 4, nv, out);
    }
    fclose(out); fprintf(stderr, "wrote %zu positions x %d\n", want.size(), nv);
}
