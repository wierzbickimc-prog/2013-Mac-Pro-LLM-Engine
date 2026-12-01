// Record MoE routing: for every layer and token, the selected expert ids.
// Usage: route-trace OUT.bin TEXT_FILE [MAX_TOKENS] -- <llama common flags: -m, -ot, --device, ...>
// OUT.bin records: int32 layer, int32 n_tokens, int32 n_used, then n_tokens * n_used int32 ids.
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static FILE * g_out;

static bool cb_eval(struct ggml_tensor * t, bool ask, void *) {
    const char * pfx = "ffn_moe_topk-";
    if (strncmp(t->name, pfx, strlen(pfx)) != 0) {
        return ask ? false : true;
    }
    if (ask) {
        return true;
    }
    const int layer = atoi(t->name + strlen(pfx));
    const int n_used = (int) t->ne[0];
    const int n_tok = (int) t->ne[1];
    std::vector<int32_t> ids((size_t) n_used * n_tok);
    if (t->nb[1] == (size_t) n_used * sizeof(int32_t)) {
        ggml_backend_tensor_get(t, ids.data(), 0, ids.size() * sizeof(int32_t));
    } else {
        for (int i = 0; i < n_tok; i++) {
            ggml_backend_tensor_get(t, ids.data() + (size_t) i * n_used, i * t->nb[1], n_used * sizeof(int32_t));
        }
    }
    const int32_t hdr[3] = { layer, n_tok, n_used };
    fwrite(hdr, sizeof(hdr), 1, g_out);
    fwrite(ids.data(), sizeof(int32_t), ids.size(), g_out);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s OUT.bin TEXT_FILE [MAX_TOKENS] -- flags\n", argv[0]);
        return 1;
    }
    const char * out_path = argv[1];
    const char * text_path = argv[2];
    int max_tokens = 8192;
    int a = 3;
    if (a < argc && strcmp(argv[a], "--") != 0) {
        max_tokens = atoi(argv[a++]);
    }
    if (a < argc && strcmp(argv[a], "--") == 0) {
        a++;
    }
    std::vector<char *> args = { argv[0] };
    for (int i = a; i < argc; i++) {
        args.push_back(argv[i]);
    }

    common_params params;
    if (!common_params_parse((int) args.size(), args.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    params.cb_eval = cb_eval;
    params.cb_eval_user_data = nullptr;
    params.warmup = false;

    g_out = fopen(out_path, "wb");
    if (!g_out) {
        perror(out_path);
        return 1;
    }

    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_context * ctx = init->context();
    const llama_model * model = init->model();
    if (!ctx) {
        return 1;
    }

    std::ifstream f(text_path);
    std::stringstream ss;
    ss << f.rdbuf();
    std::vector<llama_token> toks = common_tokenize(ctx, ss.str(), true, false);
    if ((int) toks.size() > max_tokens) {
        toks.resize(max_tokens);
    }
    const int n_ctx = (int) llama_n_ctx(ctx);
    const int n_batch = (int) llama_n_batch(ctx);
    if ((int) toks.size() > n_ctx) {
        toks.resize(n_ctx);
    }
    fprintf(stderr, "route-trace: %zu tokens\n", toks.size());
    (void) model;

    for (size_t i = 0; i < toks.size(); i += n_batch) {
        const int n = (int) std::min<size_t>(n_batch, toks.size() - i);
        if (llama_decode(ctx, llama_batch_get_one(toks.data() + i, n)) != 0) {
            fprintf(stderr, "decode failed at %zu\n", i);
            return 1;
        }
    }
    fclose(g_out);
    llama_backend_free();
    return 0;
}
