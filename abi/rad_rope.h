/* rad_rope.h -- YaRN, the rotary extension a model card asks for past its trained context.
 *
 * WHAT THE FOUR yarn_* PARAMETERS MEAN. `rope`, `rope_table` and `qsa_block_key` take them as
 * OPTIONAL f64 parameters; absent, the rotary is exactly what it was before this header existed --
 * no parameter is added to a graph that does not use YaRN, and every function below returns its
 * input untouched when `factor` is not above one. That is what keeps a model that never asked for
 * YaRN byte for byte the model it was, and its tune-cache keys the keys they were.
 *
 *   yarn_factor  the context multiple (Qwen3.8-Flash-Next's card: 4.0 over 262144)
 *   yarn_low     the first rotary frequency index the ramp starts at; below it a frequency keeps
 *                its value (it turns many times inside the trained context, so it extrapolates)
 *   yarn_high    the index the ramp ends at; above it a frequency is divided by `factor` (it never
 *                completed a turn in training, so it must be interpolated)
 *   yarn_attn    what cos and sin are multiplied by -- the attention temperature, 0.1 ln(factor) + 1
 *                unless the checkpoint states its own
 *
 * The CALLER derives low, high and attn (rad_yarn_derive below) and passes them; a kernel only
 * applies them. One derivation, so a fused path and an unfused one cannot disagree about where the
 * ramp is. The arithmetic is vLLM's YaRNScalingRotaryEmbedding and transformers'
 * _compute_yarn_parameters, which agree:
 *
 *   inv_i' = inv_i / factor * r_i + inv_i * (1 - r_i),   r_i = clamp((i - low) / (high - low), 0, 1)
 *
 * with `inv_i` the rotary's own 1 / theta^(2i/rot), so a model's existing expression for it is kept
 * and only adjusted. Only the rotary dims are touched -- a partial rotary leaves the rest of the
 * head alone, as both references do.
 *
 * C and C++, host and device: a HIP kernel includes this as it is. */
#ifndef RAD_ROPE_H
#define RAD_ROPE_H

#include <math.h>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define RAD_ROPE_FN static inline __host__ __device__
#else
#define RAD_ROPE_FN static inline
#endif

typedef struct RadYarn {
    float factor;   /* <= 1: off */
    float low;
    float high;
    float attn;
} RadYarn;

RAD_ROPE_FN RadYarn rad_yarn_off(void) {
    RadYarn y;
    y.factor = 1.0f; y.low = 0.0f; y.high = 0.0f; y.attn = 1.0f;
    return y;
}

RAD_ROPE_FN int rad_yarn_on(RadYarn y) { return y.factor > 1.0f; }

/* Frequency index i's inverse frequency, `inv` being the rotary's unscaled value for it. */
RAD_ROPE_FN float rad_yarn_inv(float inv, int i, RadYarn y) {
    if (!(y.factor > 1.0f)) return inv;
    float r = ((float)i - y.low) / (y.high - y.low);
    r = r < 0.0f ? 0.0f : (r > 1.0f ? 1.0f : r);
    return inv / y.factor * r + inv * (1.0f - r);
}

/* The attention temperature, on a cos/sin pair just computed. */
RAD_ROPE_FN void rad_yarn_cs(float* c, float* s, RadYarn y) {
    if (!(y.factor > 1.0f)) return;
    *c *= y.attn;
    *s *= y.attn;
}

/* The derivation the caller does once (host). `rot` is the rotary width in elements -- the dims
 * that rotate, not the head. `attn_cfg` > 0 is a checkpoint's own attention factor; 0 takes the
 * default. Returns 0, or -1 for numbers no ramp can be made of. */
static inline int rad_yarn_derive(double factor, double orig, double theta, int rot,
                                  double beta_fast, double beta_slow, double attn_cfg,
                                  RadYarn* out) {
    if (!out) return -1;
    *out = rad_yarn_off();
    if (!(factor > 1.0)) return 0;
    if (!(orig > 0.0) || !(theta > 1.0) || rot < 2 || !(beta_fast > 0.0) || !(beta_slow > 0.0))
        return -1;
    const double two_pi = 6.283185307179586476925286766559;
    /* The frequency index whose wavelength fits `n` turns into the trained context. */
    double lo = floor((double)rot * log(orig / (beta_fast * two_pi)) / (2.0 * log(theta)));
    double hi = ceil((double)rot * log(orig / (beta_slow * two_pi)) / (2.0 * log(theta)));
    if (lo < 0.0) lo = 0.0;
    if (hi > (double)(rot - 1)) hi = (double)(rot - 1);
    if (lo == hi) hi += 0.001;   /* both references' guard against a zero-width ramp */
    out->factor = (float)factor;
    out->low    = (float)lo;
    out->high   = (float)hi;
    out->attn   = (float)(attn_cfg > 0.0 ? attn_cfg : 0.1 * log(factor) + 1.0);
    return 0;
}

#endif /* RAD_ROPE_H */
