// ref_quant_check.cpp - llama.cpp's log_softmax() writer, copied verbatim from tools/perplexity/perplexity.cpp:79-107,
// as a byte-exact reference for poly_to_kldbase.py's quantize_row().
// build: c++ -O1 -ffp-contract=off -o /tmp/refq ref_quant_check.cpp ; usage: refq V < rows.f32 > rows.u16
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
static inline int nearest_int(float fval) { float val = fval + 12582912.f; int i; memcpy(&i, &val, sizeof(int)); return (i & 0x007fffff) - 0x00400000; }
static void log_softmax(int n_vocab, const float * logits, uint16_t * log_prob) {
    float max_logit = logits[0], min_logit = logits[0];
    for (int i = 1; i < n_vocab; ++i) { max_logit = std::max(max_logit, logits[i]); min_logit = std::min(min_logit, logits[i]); }
    min_logit = std::max(min_logit, max_logit - 16);
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) sum_exp += expf(logits[i] - max_logit);
    const float log_sum_exp = log(sum_exp);
    const float min_log_prob = min_logit - max_logit - log_sum_exp;
    const float scale = (max_logit - min_logit)/65535.f;
    float * d = (float *)log_prob; d[0] = scale; d[1] = min_log_prob; log_prob += 4;
    if (scale) { const float inv_scale = 1/scale;
        for (int i = 0; i < n_vocab; ++i) log_prob[i] = logits[i] > min_logit ? nearest_int(inv_scale*(logits[i] - min_logit)) : 0;
    } else std::memset(log_prob, 0, n_vocab*sizeof(uint16_t));
}
int main(int argc, char** argv) {
    int V = atoi(argv[1]); int nv = 2*((V+1)/2)+4;
    std::vector<float> l(V); std::vector<uint16_t> o(nv);
    while (fread(l.data(), 4, V, stdin) == (size_t)V) { std::fill(o.begin(), o.end(), 0); log_softmax(V, l.data(), o.data()); fwrite(o.data(), 2, nv, stdout); }
}
