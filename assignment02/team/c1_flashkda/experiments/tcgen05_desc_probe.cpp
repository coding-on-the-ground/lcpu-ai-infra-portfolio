// Host-side probe: print the CUTLASS-canonical tcgen05 operand layouts and
// the exact SmemDescriptor / InstrDescriptor values for m128n128k16 bf16.
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm100.hpp>
#include <cute/arch/mma_sm100_desc.hpp>
#include <cutlass/bfloat16.h>
#include <cstdio>

using namespace cute;
using BF16 = cutlass::bfloat16_t;

template <class Layout>
void print_offsets(const char* name, Layout const& layout) {
    std::printf("%s (shape %d,%d):", name, int(size<0>(layout)), int(size<1>(layout)));
    int coords[][2] = {{0,0},{1,0},{7,0},{8,0},{9,0},{15,0},{0,1},{0,7},{0,8},{1,8},{8,8},{9,8},{15,8},{1,9},{8,9}};
    for (auto& c : coords) {
        std::printf(" (%d,%d)=%zu", c[0], c[1], size_t(layout(c[0], c[1])) * sizeof(BF16));
    }
    std::printf("\n");
}

int main() {
    // K=16 layouts must use the INTER (8x8, no swizzle) atoms.
    using KAtom = decltype(upcast<sizeof_bits<BF16>::value>(cute::GMMA::Layout_K_INTER_Atom_Bits{}));
    using MNAtom = decltype(upcast<sizeof_bits<BF16>::value>(cute::GMMA::Layout_MN_INTER_Atom_Bits{}));

    auto A_layout = tile_to_shape(cute::GMMA::Layout_K_INTER_Atom<BF16>{}, make_shape(Int<128>{}, Int<16>{}));
    auto B_layout = tile_to_shape(cute::GMMA::Layout_MN_INTER_Atom<BF16>{}, make_shape(Int<128>{}, Int<16>{}));

    print_offsets("canonical A K-major  [128,16] (m,k)", A_layout);
    print_offsets("canonical B MN-major [128,16] (n,k)", B_layout);

    auto sA = make_tensor(make_smem_ptr(static_cast<BF16*>(nullptr)), A_layout);
    auto sB = make_tensor(make_smem_ptr(static_cast<BF16*>(nullptr)), B_layout);
    auto dA = UMMA::make_umma_desc<UMMA::Major::K>(sA);
    auto dB = UMMA::make_umma_desc<UMMA::Major::MN>(sB);
    std::printf("desc A (K-major):  0x%016llx  lbo=%u sbo=%u layout_type=%u version=%u\n",
                (unsigned long long)dA.desc_, unsigned(dA.leading_byte_offset_),
                unsigned(dA.stride_byte_offset_), unsigned(dA.layout_type_), unsigned(dA.version_));
    std::printf("desc B (MN-major): 0x%016llx  lbo=%u sbo=%u layout_type=%u version=%u\n",
                (unsigned long long)dB.desc_, unsigned(dB.leading_byte_offset_),
                unsigned(dB.stride_byte_offset_), unsigned(dB.layout_type_), unsigned(dB.version_));

    auto idesc_k = UMMA::make_instr_desc<BF16, BF16, float, 128, 128, UMMA::Major::K, UMMA::Major::K>();
    auto idesc_mn = UMMA::make_instr_desc<BF16, BF16, float, 128, 128, UMMA::Major::K, UMMA::Major::MN>();
    std::printf("idesc B K-major:  0x%08x\n", (unsigned)static_cast<uint32_t>(idesc_k));
    std::printf("idesc B MN-major: 0x%08x\n", (unsigned)static_cast<uint32_t>(idesc_mn));
    return 0;
}
