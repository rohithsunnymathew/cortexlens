// cortexlens-llama: stream per-token activations from any llama.cpp model.
//
// Uses llama.cpp's graph evaluation callback (cb_eval) to read, for the last token
// of every forward pass:
//   l_out-<il>              residual stream after each layer slot
//   ffn[_moe]_<act>-<il>    MLP / expert activations (the "neurons")
//   ffn_moe_topk-<il>       experts chosen by the router
//   ffn_moe_weights-<il>    their routing weights
// Looped models (e.g. inkling2_loop) map extra cache slots back to physical
// layers using <arch>.loop.{start,end,count}; other models detect reuse by
// counting repeated layer ids.
//
// Protocol (stdout: one JSON object per line):
//   startup → {"type":"info",...}
//   stdin "GEN <max_tokens> <temperature> <add_bos 0|1> <n_bytes>\n<prompt bytes>"
//     → {"type":"step",...} per token, then {"type":"done"}
//   stdin "STOP\n" during generation ends it early.
//   stdin "QUIT\n" exits.
//
// Build: see native/build.sh

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

static const std::set<std::string> ACTS = {
    "swiglu", "swiglu_oai", "swiglu_limited", "geglu", "geglu_erf", "geglu_quick", "reglu", "relu", "sqr_relu",
    "gelu", "gelu_erf", "gelu_quick", "silu", "situ", "gate_par",
};

struct Capture {
    bool active = false;
    bool list = false;
    int64_t n_tokens = 1;
    std::vector<int> visits;                       // layer slots in execution order (from l_out)
    std::map<int, std::vector<float>> resid;       // il -> last-token residual
    std::map<int, std::vector<float>> act;         // il -> last-token activations [n_ff * k]
    std::map<int, int64_t> act_ff;                 // il -> n_ff (ne0)
    std::map<int, std::vector<int32_t>> topk;      // il -> chosen experts
    std::map<int, std::vector<float>> weights;     // il -> their weights
    std::set<std::string> names;                   // --list-tensors

    void clear() {
        visits.clear(); resid.clear(); act.clear(); act_ff.clear(); topk.clear(); weights.clear();
    }
};

// "ffn_moe_topk-12" -> ("ffn_moe_topk", 12)
static bool split_name(const char * name, std::string & base, int & il) {
    const char * dash = strrchr(name, '-');
    if (!dash || !dash[1]) return false;
    char * end = nullptr;
    long v = strtol(dash + 1, &end, 10);
    if (*end != '\0') return false;
    base.assign(name, dash - name);
    il = (int) v;
    return true;
}

enum Kind { K_NONE, K_RESID, K_ACT, K_TOPK, K_WEIGHTS };

static Kind kind_of(const std::string & base) {
    if (base == "l_out") return K_RESID;
    if (base == "ffn_moe_topk") return K_TOPK;
    if (base == "ffn_moe_weights") return K_WEIGHTS;
    if (base.rfind("ffn_moe_", 0) == 0 && ACTS.count(base.substr(8))) return K_ACT;
    if (base.rfind("ffn_", 0) == 0 && ACTS.count(base.substr(4))) return K_ACT;
    return K_NONE;
}

// copy the last token's slice of a tensor (token dimension is outermost)
template <typename T>
static bool last_token(const ggml_tensor * t, int64_t n_tokens, std::vector<T> & out) {
    const int64_t n = ggml_nelements(t);
    if (n_tokens <= 0 || n % n_tokens) return false;
    const int64_t per = n / n_tokens;
    const size_t esz = ggml_type_size(t->type);
    std::vector<uint8_t> raw(per * esz);
    if (ggml_is_contiguous(t)) {
        ggml_backend_tensor_get(t, raw.data(), (n - per) * esz, per * esz);
    } else {
        // views such as ffn_moe_topk (first k columns of an argsort) are strided:
        // read the last token's rows one by one. Token dim is the outermost non-1 dim.
        int td = 3;
        while (td > 0 && t->ne[td] == 1) td--;
        if (t->ne[td] != n_tokens || t->nb[0] != esz || td > 2) return false;
        const size_t base = (size_t) (n_tokens - 1) * t->nb[td];
        const int64_t rows = td == 2 ? t->ne[1] : 1;
        for (int64_t r = 0; r < rows; r++) {
            ggml_backend_tensor_get(t, raw.data() + r * t->ne[0] * esz, base + r * (td == 2 ? t->nb[1] : 0), t->ne[0] * esz);
        }
    }
    out.resize(per);
    if (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_I32) {
        memcpy(out.data(), raw.data(), per * esz);
    } else if (t->type == GGML_TYPE_F16) {
        const ggml_fp16_t * h = (const ggml_fp16_t *) raw.data();
        for (int64_t i = 0; i < per; i++) out[i] = (T) ggml_fp16_to_fp32(h[i]);
    } else {
        return false;
    }
    return true;
}

static bool eval_cb(struct ggml_tensor * t, bool ask, void * ud) {
    Capture * cap = (Capture *) ud;
    if (!cap->active) return ask ? false : true;
    std::string base;
    int il;
    if (!split_name(t->name, base, il)) return ask ? false : true;
    if (cap->list) {
        if (ask) cap->names.insert(base);
        return ask ? false : true;
    }
    const Kind k = kind_of(base);
    if (ask) return k != K_NONE;
    switch (k) {
        case K_RESID: {
            std::vector<float> v;
            if (last_token(t, cap->n_tokens, v)) { cap->resid[il] = std::move(v); cap->visits.push_back(il); }
        } break;
        case K_ACT: {
            std::vector<float> v;
            if (last_token(t, cap->n_tokens, v)) { cap->act[il] = std::move(v); cap->act_ff[il] = t->ne[0]; }
        } break;
        case K_TOPK: {
            std::vector<int32_t> v;
            if (last_token(t, cap->n_tokens, v)) cap->topk[il] = std::move(v);
        } break;
        case K_WEIGHTS: {
            std::vector<float> v;
            if (last_token(t, cap->n_tokens, v)) cap->weights[il] = std::move(v);
        } break;
        default: break;
    }
    return true;
}

static std::string jstr(const std::string & s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
                else o += (char) c;
        }
    }
    return o + "\"";
}

static std::string meta(const llama_model * m, const std::string & key) {
    char buf[512];
    int n = llama_model_meta_val_str(m, key.c_str(), buf, sizeof buf);
    return n < 0 ? "" : std::string(buf);
}

static std::string token_piece(const llama_vocab * vocab, llama_token tok) {
    char buf[256];
    // special=true: keep control tokens (e.g. <|content_thinking|>) visible so chat structure shows up
    int n = llama_token_to_piece(vocab, tok, buf, sizeof buf, 0, true);
    if (n < 0) {
        std::vector<char> big(-n);
        n = llama_token_to_piece(vocab, tok, big.data(), (int) big.size(), 0, true);
        return std::string(big.data(), n);
    }
    return std::string(buf, n);
}

struct Layout {
    int n_phys = 0, loop_start = -1, loop_end = -1, loop_count = 1;
    // slot -> (physical layer, pass)
    std::pair<int, int> map(int il, std::map<int, int> & seen) const {
        if (loop_start >= 0 && loop_end > loop_start && il >= n_phys) {
            const int span = loop_end - loop_start;
            return {loop_start + (il - n_phys) % span, 1 + (il - n_phys) / span};
        }
        return {il, seen[il]++};  // generic: repeated ids are repeated passes
    }
};

struct Opts {
    std::string model;
    int n_ctx = 4096, ngl = 99, top_k = 48;
    bool residual = false, list = false, verbose = false;
};

static void usage() {
    fprintf(stderr,
            "usage: cortexlens-llama -m model.gguf [-c ctx] [-ngl layers] [--top-k N] [--neurons auto|residual] "
            "[--list-tensors] [-v]\n");
}

int main(int argc, char ** argv) {
    Opts o;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { usage(); exit(2); } return argv[++i]; };
        if (a == "-m") o.model = next();
        else if (a == "-c") o.n_ctx = std::stoi(next());
        else if (a == "-ngl") o.ngl = std::stoi(next());
        else if (a == "--top-k") o.top_k = std::stoi(next());
        else if (a == "--neurons") o.residual = next() == "residual";
        else if (a == "--list-tensors") o.list = true;
        else if (a == "-v") o.verbose = true;
        else { usage(); return 2; }
    }
    if (o.model.empty()) { usage(); return 2; }

    if (!o.verbose) {
        llama_log_set([](ggml_log_level level, const char * text, void *) {
            if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
        }, nullptr);
    }
    ggml_backend_load_all();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = o.ngl;
    if (!o.verbose) mp.progress_callback = [](float, void *) { return true; };
    llama_model * model = llama_model_load_from_file(o.model.c_str(), mp);
    if (!model) { printf("{\"type\":\"error\",\"message\":\"failed to load model\"}\n"); fflush(stdout); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    Capture cap;
    cap.list = o.list;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = o.n_ctx;
    cp.n_batch = o.n_ctx;
    cp.n_ubatch = std::min(o.n_ctx, 512);
    cp.cb_eval = eval_cb;
    cp.cb_eval_user_data = &cap;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { printf("{\"type\":\"error\",\"message\":\"failed to create context\"}\n"); fflush(stdout); return 1; }

    const std::string arch = meta(model, "general.architecture");
    Layout lay;
    {
        std::string bc = meta(model, arch + ".block_count");
        lay.n_phys = bc.empty() ? llama_model_n_layer(model) : std::stoi(bc);
        std::string ls = meta(model, arch + ".loop.start"), le = meta(model, arch + ".loop.end"), lc = meta(model, arch + ".loop.count");
        if (!ls.empty() && !le.empty()) { lay.loop_start = std::stoi(ls); lay.loop_end = std::stoi(le); }
        if (!lc.empty()) lay.loop_count = std::stoi(lc);
    }
    const int n_embd = llama_model_n_embd(model);
    std::string name = meta(model, "general.name");
    if (name.empty() || name == "n/a") name = o.model.substr(o.model.find_last_of('/') + 1);

    auto decode = [&](std::vector<llama_token> & toks, bool capture) -> bool {
        // prompt in chunks; only the chunk holding the last token is captured
        const int nb = (int) cp.n_batch;
        for (size_t i = 0; i < toks.size(); i += nb) {
            const int n = (int) std::min<size_t>(nb, toks.size() - i);
            const bool last = i + n >= toks.size();
            cap.active = capture && last;
            cap.n_tokens = n;
            if (cap.active) cap.clear();
            if (llama_decode(ctx, llama_batch_get_one(toks.data() + i, n)) != 0) { cap.active = false; return false; }
        }
        cap.active = false;
        return true;
    };

    // probe: one forward pass to learn which tensors exist, loop passes and neuron space
    llama_token probe_tok = llama_vocab_bos(vocab);
    if (probe_tok == LLAMA_TOKEN_NULL) probe_tok = 0;
    std::vector<llama_token> probe = {probe_tok};
    if (o.list) {
        decode(probe, true);
        for (auto & n : cap.names) printf("%s\n", n.c_str());
        return 0;
    }
    decode(probe, true);
    llama_memory_clear(llama_get_memory(ctx), true);

    int max_pass = 0;
    {
        std::map<int, int> seen;
        for (int il : cap.visits) max_pass = std::max(max_pass, lay.map(il, seen).second);
    }
    const bool moe = !cap.topk.empty();
    const int n_expert_used = moe ? (int) cap.topk.begin()->second.size() : 0;
    std::string n_exp_s = meta(model, arch + ".expert_count");
    const int n_expert = moe ? (n_exp_s.empty() ? 0 : std::stoi(n_exp_s)) : 0;
    const bool have_act = !o.residual && !cap.act.empty();
    const int64_t n_ff = have_act ? cap.act_ff.begin()->second : 0;
    std::string source = "residual";
    int64_t neuron_dim = n_embd;
    if (have_act && moe && n_expert > 0) { source = "expert_mlp"; neuron_dim = (int64_t) n_expert * n_ff; }
    else if (have_act && !moe) { source = "mlp"; neuron_dim = n_ff; }

    const char * tmpl = llama_model_chat_template(model, nullptr);
    printf("{\"type\":\"info\",\"name\":%s,\"arch\":%s,\"n_layers\":%d,\"n_embd\":%d,\"n_expert\":%d,"
           "\"n_expert_used\":%d,\"max_loops\":%d,\"neuron_source\":\"%s\",\"neuron_dim\":%lld,\"chat_template\":%s}\n",
           jstr(name).c_str(), jstr(arch).c_str(), lay.n_phys, n_embd, n_expert, n_expert_used, max_pass + 1,
           source.c_str(), (long long) neuron_dim, jstr(tmpl ? tmpl : "").c_str());
    fflush(stdout);

    auto emit_records = [&](std::string & out) {
        std::map<int, int> seen;
        out += "[";
        bool first = true;
        int order = 0;
        for (int il : cap.visits) {
            auto [layer, pass] = lay.map(il, seen);
            const std::vector<float> & r = cap.resid[il];
            double norm = 0;
            for (float x : r) norm += (double) x * x;
            norm = std::sqrt(norm);

            // neurons: top-k |activation|
            std::vector<std::pair<int64_t, float>> cand;
            auto ai = cap.act.find(il);
            if (source != "residual" && ai != cap.act.end()) {
                const auto & a = ai->second;
                const int64_t ff = cap.act_ff[il];
                static const std::vector<int32_t> none;
                auto tki = cap.topk.find(il);
                const auto & tk = tki != cap.topk.end() ? tki->second : none;
                for (int64_t i = 0; i < (int64_t) a.size(); i++) {
                    int64_t idx = i;
                    if (source == "expert_mlp") {
                        const int64_t slot = i / ff;
                        if (slot >= (int64_t) tk.size()) break;
                        idx = (int64_t) tk[slot] * ff + (i % ff);
                    }
                    cand.push_back({idx, std::fabs(a[i])});
                }
                double an = 0;
                for (float x : a) an += (double) x * x;
                norm = std::sqrt(an);
            } else {
                for (int64_t i = 0; i < (int64_t) r.size(); i++) cand.push_back({i, std::fabs(r[i])});
            }
            const int k = std::min<int>(o.top_k, (int) cand.size());
            std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                              [](auto & x, auto & y) { return x.second > y.second; });

            char buf[128];
            if (!first) out += ",";
            first = false;
            snprintf(buf, sizeof buf, "{\"layer\":%d,\"loop\":%d,\"order\":%d,\"norm\":%.6g,\"neurons\":[", layer, pass, order++, norm);
            out += buf;
            for (int i = 0; i < k; i++) {
                snprintf(buf, sizeof buf, "%s[%lld,%.5g]", i ? "," : "", (long long) cand[i].first, cand[i].second);
                out += buf;
            }
            out += "]";
            auto ti = cap.topk.find(il);
            if (ti != cap.topk.end() && !ti->second.empty()) {
                static const std::vector<float> now;
                auto wi = cap.weights.find(il);
                const auto & w = wi != cap.weights.end() ? wi->second : now;
                double sum = 0;
                for (size_t j = 0; j < ti->second.size(); j++) sum += j < w.size() ? w[j] : 0;
                out += ",\"experts\":[";
                for (size_t j = 0; j < ti->second.size(); j++) {
                    const double wj = j < w.size() && sum > 0 ? w[j] / sum : 1.0 / ti->second.size();
                    snprintf(buf, sizeof buf, "%s[%d,%.4g]", j ? "," : "", ti->second[j], wj);
                    out += buf;
                }
                out += "]";
            }
            out += "}";
        }
        out += "]";
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line == "QUIT") break;
        if (line.rfind("GEN ", 0) != 0) continue;
        int max_tokens = 64, add_bos = 1;
        float temp = 0.7f;
        long nbytes = 0;
        if (sscanf(line.c_str() + 4, "%d %f %d %ld", &max_tokens, &temp, &add_bos, &nbytes) != 4) continue;
        std::string prompt(nbytes, '\0');
        std::cin.read(&prompt[0], nbytes);

        llama_memory_clear(llama_get_memory(ctx), true);
        int n = -llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), nullptr, 0, add_bos, true);
        std::vector<llama_token> toks(std::max(n, 1));
        n = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), toks.data(), (int) toks.size(), add_bos, true);
        toks.resize(std::max(n, 0));
        if (toks.empty() || (int) toks.size() + max_tokens > o.n_ctx) {
            printf("{\"type\":\"error\",\"message\":\"prompt is empty or too long for the context (-c %d)\"}\n{\"type\":\"done\"}\n", o.n_ctx);
            fflush(stdout);
            continue;
        }

        llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
        if (temp <= 0) {
            llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
        } else {
            llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
            llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
        }

        bool ok = decode(toks, true);
        for (int i = 0; ok && i < max_tokens; i++) {
            const llama_token tok = llama_sampler_sample(smpl, ctx, -1);
            std::string out = "{\"type\":\"step\",\"token_index\":" + std::to_string(i) +
                              ",\"token_id\":" + std::to_string(tok) + ",\"text\":" +
                              jstr(llama_vocab_is_eog(vocab, tok) ? "" : token_piece(vocab, tok)) + ",\"records\":";
            emit_records(out);
            out += "}\n";
            fputs(out.c_str(), stdout);
            fflush(stdout);
            if (llama_vocab_is_eog(vocab, tok)) break;

            pollfd pfd = {0, POLLIN, 0};
            if (poll(&pfd, 1, 0) > 0) {
                std::string cmd;
                if (std::getline(std::cin, cmd) && (cmd == "STOP" || cmd == "QUIT")) { if (cmd == "QUIT") return 0; break; }
            }
            std::vector<llama_token> one = {tok};
            ok = decode(one, true);
        }
        if (!ok) printf("{\"type\":\"error\",\"message\":\"llama_decode failed\"}\n");
        llama_sampler_free(smpl);
        printf("{\"type\":\"done\"}\n");
        fflush(stdout);
    }
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
