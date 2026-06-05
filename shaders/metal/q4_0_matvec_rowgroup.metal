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

kernel void q4_0_matvec_rowgroup(device const uchar *w_q4 [[buffer(0)]],
                                 device const float *x [[buffer(1)]],
                                 device float *y [[buffer(2)]],
                                 constant MatvecParams &params [[buffer(3)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partials[256];

    float acc = 0.0f;
    if (row < params.n) {
        const uint row_base = row * params.blocks_per_row * params.block_stride;

        for (uint block = tid; block < params.blocks_per_row; block += params.rowgroup_size) {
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
    }

    partials[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = params.rowgroup_size >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partials[tid] += partials[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0 && row < params.n) {
        y[row] = partials[0];
    }
}
