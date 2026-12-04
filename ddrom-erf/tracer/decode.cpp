// Optional macOS fast path. Each worker owns a full output frame.
// Inputs are contiguous doubles: [band,time,x-patch,mode] and [x,mode,z].
#include <dispatch/dispatch.h>
#include <cstddef>

namespace {
constexpr int side = 8;
constexpr int rank = 12;
using Pair = double __attribute__((ext_vector_type(2), aligned(8)));

struct Job {
    const double* history;
    const double* weights;
    double* output;
    int bands;
    int frames;
};

void decode_frame(void* context, size_t time) {
    const auto& job = *static_cast<const Job*>(context);
    const int n = job.bands * side;
    for (int band = 0; band < job.bands; ++band) {
        const auto* row = job.history + (band * job.frames + time) * job.bands * rank;
        for (int patch = 0; patch < job.bands; ++patch) {
            const auto* coefficients = row + patch * rank;
            for (int x = 0; x < side; ++x) {
                const auto* weights = reinterpret_cast<const Pair*>(job.weights + x * rank * side);
                Pair sum[side/2] = {};
                #pragma clang loop unroll(full)
                for (int mode = 0; mode < rank; ++mode) {
                    for (int j = 0; j < side/2; ++j) {
                        sum[j] += coefficients[mode] * weights[mode * (side/2) + j];
                    }
                }
                auto* dest = job.output + ((time * n + patch * side + x) * n + band * side);
                __builtin_memcpy(dest, sum, sizeof(sum));
            }
        }
    }
}
}

extern "C" void decode_frames(const double* history, const double* weights,
                              double* output, int bands, int frames, int parallel) {
    Job job{history, weights, output, bands, frames};
    if (parallel) {
        dispatch_apply_f(frames, DISPATCH_APPLY_AUTO, &job, decode_frame);
    } else {
        for (int time = 0; time < frames; ++time) decode_frame(&job, time);
    }
}
