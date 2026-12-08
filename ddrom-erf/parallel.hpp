#pragma once
#include <cstddef>
#ifdef ERF_APPLE
#include <dispatch/dispatch.h>
#endif

// Synchronous barrier between phases. The caller gives each job disjoint output.
template<class F>
inline void parallel_for(int count, F job) {
#ifdef ERF_APPLE
    dispatch_apply_f(count, DISPATCH_APPLY_AUTO, &job, [](void* ctx, std::size_t i) {
        (*static_cast<F*>(ctx))(static_cast<int>(i));
    });
#else
    #pragma omp parallel for schedule(static) if(count > 1)
    for (int i = 0; i < count; ++i) job(i);
#endif
}
