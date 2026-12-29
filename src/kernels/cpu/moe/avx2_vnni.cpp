#include "kernels/cpu/moe/quant_avx2_int.h"

#if defined(__x86_64__) || defined(_M_X64)

namespace seppia::kernels::cpu::moe {

void matvec_vnni(const QuantMatvecArgs& args) noexcept {
    (void)detail::dispatch_int_matvec<detail::IntDotIsa::avx_vnni>(args);
}

}  // namespace seppia::kernels::cpu::moe

#endif
