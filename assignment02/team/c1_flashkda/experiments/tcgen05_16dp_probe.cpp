// Host-side probe: print the Copy_Traits layouts (thr/val -> bit mapping) of
// the SM100 TMEM load atoms to decode which (row, col) set each thread gets.
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm100.hpp>
#include <cstdio>

using namespace cute;

template <class Atom>
void print_traits(const char* name) {
    using Traits = Copy_Traits<Atom>;
    std::printf("===== %s =====\n", name);
    std::printf("ThrID: "); print(typename Traits::ThrID{}); std::printf("\n");
    std::printf("ValID: "); print(typename Traits::ValID{}); std::printf("\n");
    std::printf("DstLayout (thr,val)->bit: "); print(typename Traits::DstLayout{}); std::printf("\n\n");
}

int main() {
    using namespace cute::SM100::TMEM::LOAD;
    print_traits<SM100_TMEM_LOAD_16dp64b2x>("16dp64b2x");
    print_traits<SM100_TMEM_LOAD_16dp128b4x>("16dp128b4x");
    print_traits<SM100_TMEM_LOAD_16dp256b8x>("16dp256b8x");
    print_traits<SM100_TMEM_LOAD_16dp256b16x>("16dp256b16x");
    print_traits<SM100_TMEM_LOAD_32dp32b4x>("32dp32b4x");
    print_traits<SM100_TMEM_LOAD_32dp32b8x>("32dp32b8x");
    return 0;
}
