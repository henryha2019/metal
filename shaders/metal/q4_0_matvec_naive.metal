#include <metal_stdlib>
using namespace metal;

struct MatvecParams {
    uint n;
    uint k;
    uint blocks_per_row;
    uint block_stride;
    uint rowgroup_size;
};

static inline float q4_0_scale(device const uchar *w, uint block_base) {
    ushort bits = ushort(w[block_base]) | (ushort(w[block_base + 1]) << 8);
    return float(as_type<half>(bits));
}

kernel void q4_0_matvec_naive(device const uchar *w_q4 [[buffer(0)]],
                              device const float *x [[buffer(1)]],
                              device float *y [[buffer(2)]],
                              constant MatvecParams &params [[buffer(3)]],
                              uint row [[thread_position_in_grid]]) {
    if (row >= params.n) {
        return;
    }

    float acc = 0.0f;
    const uint row_base = row * params.blocks_per_row * params.block_stride;

    for (uint block = 0; block < params.blocks_per_row; ++block) {
        const uint block_base = row_base + block * params.block_stride;
        const float d = q4_0_scale(w_q4, block_base);
        const uint q_base = block_base + 2;
        const uint x_base = block * 32;

        for (uint i = 0; i < 16; ++i) {
            const uchar packed = w_q4[q_base + i];
            const float w0 = float(int(packed & 0x0f) - 8) * d;
            const float w1 = float(int(packed >> 4) - 8) * d;
            acc += w0 * x[x_base + i];
            acc += w1 * x[x_base + 16 + i];
        }
    }

    y[row] = acc;
}
