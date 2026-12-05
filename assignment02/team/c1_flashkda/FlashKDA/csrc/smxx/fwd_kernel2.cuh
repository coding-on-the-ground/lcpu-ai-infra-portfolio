#pragma once

// TMA_DISABLE_ALL: when defined, disable load/store warps entirely
// and let MMA warps work without pipeline synchronization
// #define TMA_DISABLE_ALL

#include "utils.cuh"

template <int D, int CHUNK = 16, int ValueCols = D>
struct K2Layouts {
    static_assert(D % ValueCols == 0 && ValueCols % 16 == 0);
    using MMALayout = decltype(tile_to_shape(
        GMMA::Layout_K_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<CHUNK>{}, Int<D>{}),
        LayoutLeft{}
    ));
    using TransposedMMALayout = decltype(tile_to_shape(
        GMMA::Layout_MN_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<D>{}, Int<CHUNK>{}),
        LayoutRight{}
    ));
    // Canonical tcgen05 A operand: logical [M=D,K=CHUNK], K-major INTER.
    // Unlike TransposedMMALayout (MN_INTER), this can be described directly
    // to tcgen05.mma without a compute-warp rematerialization pass.
    using TCGenALayout = decltype(tile_to_shape(
        GMMA::Layout_K_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<D>{}, Int<CHUNK>{}),
        LayoutLeft{}
    ));
    using VOLayout = decltype(tile_to_shape(
        GMMA::Layout_K_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<CHUNK>{}, Int<ValueCols>{}),
        LayoutLeft{}
    ));
    using TransposedVOLayout = decltype(tile_to_shape(
        GMMA::Layout_MN_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<ValueCols>{}, Int<CHUNK>{}),
        LayoutRight{}
    ));
    using BetaSmemLayout = Layout<Shape<Int<(KDA_CHUNK == 32 ? 64 : 32)>>, Stride<Int<1>>>;
    using StateSmemLayout = decltype(tile_to_shape(
        GMMA::Layout_K_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<ValueCols>{}, Int<D>{}),
        LayoutLeft{}
    ));
    using TransposedStateSmemLayout = decltype(tile_to_shape(
        GMMA::Layout_MN_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<D>{}, Int<ValueCols>{}),
        LayoutRight{}
    ));
    using GTotalLayout = Layout<Shape<Int<D>>, Stride<Int<1>>>;
    using LMLayout = decltype(tile_to_shape(
        GMMA::Layout_K_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<CHUNK>{}, Int<CHUNK>{}),
        LayoutLeft{}
    ));

    using TMABetaSmemLayout = BetaSmemLayout;  // 1D TMA, no dummy dim
    using TMAVOLayout = decltype(composition(
        VOLayout{}.layout_a(),
        VOLayout{}.offset(),
        prepend(VOLayout{}.layout_b())
    ));
    using TMATCGenALayout = decltype(composition(
        TCGenALayout{}.layout_a(),
        TCGenALayout{}.offset(),
        prepend(TCGenALayout{}.layout_b())
    ));
    using TMAStateSmemLayout = decltype(composition(
        StateSmemLayout{}.layout_a(),
        StateSmemLayout{}.offset(),
        prepend(StateSmemLayout{}.layout_b())
    ));
    using TMALMLayout = decltype(composition(
        LMLayout{}.layout_a(),
        LMLayout{}.offset(),
        prepend(LMLayout{}.layout_b())
    ));
    using TMAGTotalSmemLayout = decltype(prepend(GTotalLayout{}));

    // FP32 state layout (K_SW32 atom, same 8x8 atom structure as K_INTER bf16)
    using FP32StateSmemLayout = decltype(tile_to_shape(
        GMMA::Layout_K_SW32_Atom<float>{},
        make_shape(Int<ValueCols>{}, Int<D>{}),
        LayoutLeft{}
    ));
    using TMAFP32StateSmemLayout = decltype(composition(
        FP32StateSmemLayout{}.layout_a(),
        FP32StateSmemLayout{}.offset(),
        prepend(FP32StateSmemLayout{}.layout_b())
    ));
};

template <class Layouts, int InputStages, int OutputStages>
struct SharedStorageK2 {
    using BF16 = cutlass::bfloat16_t;
    using VOLayout = typename Layouts::VOLayout;
    using BetaSmemLayout = typename Layouts::BetaSmemLayout;
    using StateSmemLayout = typename Layouts::StateSmemLayout;
    using GTotalLayout = typename Layouts::GTotalLayout;
    using LMLayout = typename Layouts::LMLayout;
    using MMALayout = typename Layouts::MMALayout;
    using TCGenALayout = typename Layouts::TCGenALayout;

    alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<StateSmemLayout>> state_acc;

#if K2_TCGEN05_PHASE6
    // tcgen05 Phase-6 operands (canonical K=16 INTER layouts, swizzle none):
    //   a_tcgen05: A = k_restored_t [128,16] K-major,  A(m,k) @ m*16 + (k/8)*2048 + (k%8)*2
    //   u_tcgen05: B = U           [128,16] MN-major, B(n,k) @ (n%8)*2 + (n/8)*128 + (k%8)*16 + (k/8)*2048
    // Descriptors: LBO=2048B / SBO=128B (16B units: 128 / 8), layout_type=0,
    // version bit 46.  Plus the TMEM base written by tcgen05.alloc and the
    // commit mbarrier.
#if !K2_TCGEN05_DIRECT_A
    alignas(128) cute::ArrayEngine<BF16, 2048> a_tcgen05;
#endif
    alignas(128) cute::ArrayEngine<BF16, 2048> u_tcgen05;
    alignas(16) unsigned tmem_base;
    alignas(16) unsigned long long tmem_mbar;
#endif

    struct InputStorage {
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<VOLayout>> v;
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<BetaSmemLayout>> beta;
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<MMALayout>> k_decayed;
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<MMALayout>> q_decayed;
        alignas(128) cute::ArrayEngine<BF16,
            (K2_TCGEN05_DIRECT_A ? cute::cosize_v<TCGenALayout> : cute::cosize_v<MMALayout>)> k_restored;
        alignas(128) cute::ArrayEngine<float, cute::cosize_v<GTotalLayout>> g_total;      // C32: gt0=e^{C1}; C16: total
        alignas(128) cute::ArrayEngine<float, cute::cosize_v<GTotalLayout>> g_total1;     // C32: gt1=e^{loc_last}
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<LMLayout>> INV;
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<LMLayout>> Mqk;
    };

    struct OutputStorage {
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<VOLayout>> out;
    };

    // Anonymous union: pipeline buffers share space with fp32 state conversion buffer.
    // FP32 state load/store happens before/after the pipeline loop, so no overlap.
    union {
        struct {
            InputStorage input[InputStages];
            OutputStorage output[OutputStages];
        };
        alignas(128) char state_fp32_buf[cute::cosize_v<StateSmemLayout> * sizeof(float)];
    };

    typename cutlass::PipelineTmaAsync<InputStages>::SharedStorage load_pipeline;
    typename cutlass::PipelineAsync<OutputStages>::SharedStorage store_pipeline;
    alignas(16) cutlass::arch::ClusterTransactionBarrier state_acc_tma_barrier;
};

// ==================== Kernel 2: Recurrence ====================
template <
    class TmaLoadV,
    class TmaLoadBeta,
    class TmaLoadWsKD, class TmaLoadWsQD, class TmaLoadWsKR,
    class TmaLoadWsGT, class TmaLoadWsGT1, class TmaLoadWsINV, class TmaLoadWsMqk,
    class TmaLoadState,
    class TmaStoreState,
    class TmaStoreOut,
    int CHUNK,
    int D,
    int InputStages,
    int OutputStages,
    int NumThreads,
    int ValueCols,
    bool HasStateIn = true,
    bool HasStateOut = true,
    bool StateFP32 = false,
    bool IsVarlen = true
>
__global__ void __launch_bounds__(NumThreads) _flash_kda_fwd_recurrence(
    CUTE_GRID_CONSTANT TmaLoadV const tma_load_v,
    CUTE_GRID_CONSTANT TmaLoadBeta const tma_load_beta,
    CUTE_GRID_CONSTANT TmaLoadWsKD const tma_load_ws_kd,
    CUTE_GRID_CONSTANT TmaLoadWsQD const tma_load_ws_qd,
    CUTE_GRID_CONSTANT TmaLoadWsKR const tma_load_ws_kr,
    CUTE_GRID_CONSTANT TmaLoadWsGT const tma_load_ws_gt,
    CUTE_GRID_CONSTANT TmaLoadWsGT1 const tma_load_ws_gt1,
    CUTE_GRID_CONSTANT TmaLoadWsINV const tma_load_ws_inv,
    CUTE_GRID_CONSTANT TmaLoadWsMqk const tma_load_ws_mqk,
    CUTE_GRID_CONSTANT TmaLoadState const tma_load_initial_state,
    CUTE_GRID_CONSTANT TmaStoreState const tma_store_final_state,
    CUTE_GRID_CONSTANT TmaStoreOut const tma_store_out,
    cutlass::bfloat16_t* out_raw_ptr,
    int T_total,
    int H,
    int N,
    int64_t const* cu_seqlens,
    int total_tiles
) {
    using BF16 = cutlass::bfloat16_t;
    using FP16 = cutlass::half_t;
    using Layouts = K2Layouts<D, CHUNK, ValueCols>;
    using MMALayout = typename Layouts::MMALayout;
    using TransposedMMALayout = typename Layouts::TransposedMMALayout;
    using VOLayout = typename Layouts::VOLayout;
    using TransposedVOLayout = typename Layouts::TransposedVOLayout;
    using BetaSmemLayout = typename Layouts::BetaSmemLayout;
    using StateSmemLayout = typename Layouts::StateSmemLayout;
    using TransposedStateSmemLayout = typename Layouts::TransposedStateSmemLayout;
    using GTotalLayout = typename Layouts::GTotalLayout;
    using LMLayout = typename Layouts::LMLayout;
    using TMAVOLayout = typename Layouts::TMAVOLayout;
    using TMABetaSmemLayout = typename Layouts::TMABetaSmemLayout;
    using TMAStateSmemLayout = typename Layouts::TMAStateSmemLayout;
    using TMALMLayout = typename Layouts::TMALMLayout;
    using TMAGTotalSmemLayout = typename Layouts::TMAGTotalSmemLayout;
    using TCGenALayout = typename Layouts::TCGenALayout;
    using TMATCGenALayout = typename Layouts::TMATCGenALayout;
    constexpr int kWarpSize = 32;
    constexpr int kComputeWarps = (ValueCols + 31) / 32;
    constexpr int kComputeThreads = kComputeWarps * kWarpSize;
    constexpr int kBlocksPerWarp = ValueCols / (kComputeWarps * 16);
    static_assert(kBlocksPerWarp == 1 || kBlocksPerWarp == 2);

    // Transaction bytes: v + beta + k_decayed + q_decayed + k_restored + g_total + INV + Mqk
    constexpr uint32_t kTmaTransactionBytes =
#ifndef TMA_DISABLE_ALL
        uint32_t(cute::cosize_v<VOLayout>) * uint32_t(sizeof(BF16)) +
        uint32_t(KDA_CHUNK == 32 ? 64 : 32) * uint32_t(sizeof(BF16)) +  // beta (bf16, sigmoid fused)
        uint32_t(cute::cosize_v<MMALayout>) * uint32_t(sizeof(BF16)) * 3 +  // k_decayed, q_decayed, k_restored
        uint32_t(cute::cosize_v<GTotalLayout>) * uint32_t(sizeof(float)) * (KDA_CHUNK == 32 ? 2 : 1) +  // g_total (+gt1)
        uint32_t(cute::cosize_v<LMLayout>) * uint32_t(sizeof(BF16)) * 2 +    // INV, Mqk
#endif
        0u;

    // --- shared memory
    extern __shared__ __align__(128) unsigned char shared_mem[];
    using SharedStorageT = SharedStorageK2<Layouts, InputStages, OutputStages>;
    SharedStorageT& shared_storage = *reinterpret_cast<SharedStorageT*>(shared_mem);

    // --- warp specialization
    int warp_id = threadIdx.x / kWarpSize;
    WarpRole warp_role = WarpRole::NonParticipant;
    if (warp_id < kComputeThreads / kWarpSize) {
        warp_role = WarpRole::MMA;
    } else if (warp_id < kComputeThreads / kWarpSize + 1) {
        warp_role = WarpRole::LOAD_QKG;
    } else if (warp_id < kComputeThreads / kWarpSize + 2) {
        warp_role = WarpRole::STORE;
    }

    // tcgen05 Phase-6 path: m128n128k16 requires the unsplit C16 shape
    // (CHUNK=16, D=128, ValueCols=128) and the pipelined build; everything
    // else keeps the HMMA path.
#ifdef TMA_DISABLE_ALL
    constexpr bool UseTCGen05 = false;
#else
    constexpr bool UseTCGen05 =
        (K2_TCGEN05_PHASE6 == 1) && (CHUNK == 16) && (D == 128) && (ValueCols == 128);
#endif

#if K2_TCGEN05_PHASE6
    if constexpr (UseTCGen05) {
        // TMEM allocation: 128 columns for the m128n128 fp32 accumulator.
        // Issued by all lanes of warp 0 (sync.aligned), result lands in smem.
        if (warp_id == 0) {
            uint32_t tmem_dst = (uint32_t)__cvta_generic_to_shared(&shared_storage.tmem_base);
            asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],128;" :: "r"(tmem_dst));
            asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
        }
        // Commit mbarrier: one arrive per tile (phase parity flips per tile).
        if (threadIdx.x == 0) {
            uint32_t mbar_addr = (uint32_t)__cvta_generic_to_shared(&shared_storage.tmem_mbar);
            asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(mbar_addr));
            asm volatile("fence.mbarrier_init.release.cluster;");
        }
        asm volatile("fence.proxy.async.shared::cta;");
    }
#endif

#ifndef TMA_DISABLE_ALL
    using LoadPipelineState = cutlass::PipelineState<InputStages>;
    using LoadPipeline = cutlass::PipelineTmaAsync<InputStages>;
    LoadPipeline load_pipeline = make_load_pipeline<InputStages>(
        shared_storage.load_pipeline,
        kTmaTransactionBytes,
        warp_role, 1, kComputeThreads
    );
    using StorePipelineState = cutlass::PipelineState<OutputStages>;
    using StorePipeline = cutlass::PipelineAsync<OutputStages>;
    StorePipeline store_pipeline = make_store_pipeline<OutputStages>(
        shared_storage.store_pipeline,
        warp_role, kComputeThreads, 1
    );
#endif

    // --- per-block sequence info
    int seq_idx  = blockIdx.x;
    int head_idx = blockIdx.y;
    int value_split_idx = blockIdx.z;
    int value_col_begin = value_split_idx * ValueCols;
    int64_t bos, eos;
    int tile_base;

    if constexpr (IsVarlen) {
        bos = cu_seqlens[seq_idx];
        eos = cu_seqlens[seq_idx + 1];
        // Compute tile_base via linear scan (no host-precomputed table)
        tile_base = 0;
        for (int i = 0; i < seq_idx; i++) {
            tile_base += (int(cu_seqlens[i + 1] - cu_seqlens[i]) + CHUNK - 1) / CHUNK;
        }
    } else {
        int T_seq = T_total / N;
        bos = seq_idx * T_seq;
        eos = bos + T_seq;
        tile_base = seq_idx * ((T_seq + CHUNK - 1) / CHUNK);
    }
    int seq_len  = int(eos - bos);
    int t_tiles  = (seq_len + CHUNK - 1) / CHUNK;
    bool lane_predicate = cute::elect_one_sync();

    // --- Load initial state
#ifndef TMA_DISABLE_ALL
    if constexpr (HasStateIn && !StateFP32) {
        // BF16 state: TMA load directly into state_acc
        if (warp_role == WarpRole::LOAD_QKG && lane_predicate) {
            using BarrierType = cutlass::arch::ClusterTransactionBarrier::ValueType;
            constexpr uint32_t kStateTransactionBytes = cute::cosize_v<StateSmemLayout> * sizeof(BF16);

            shared_storage.state_acc_tma_barrier.init(1);
            cutlass::arch::fence_barrier_init();  // generic init -> visible to async proxy (TMA complete-tx)
            shared_storage.state_acc_tma_barrier.arrive_and_expect_tx(kStateTransactionBytes);

            Tensor g_init = tma_load_initial_state.get_tma_tensor(make_shape(N * H, D, D));
            auto init_off = g_init.layout()(seq_idx * H + head_idx, value_col_begin, 0);
            Tensor g_init_tile = make_tensor(g_init.data() + init_off,
                make_layout(make_shape(Int<1>{}, Int<ValueCols>{}, Int<D>{}), stride(g_init.layout())));
            Tensor s_state = make_tensor(make_smem_ptr(shared_storage.state_acc.begin()), TMAStateSmemLayout{});

            auto cta_tma_load_state = tma_load_initial_state.get_slice(Int<0>{});
            cute::copy(
                tma_load_initial_state.with(reinterpret_cast<BarrierType&>(shared_storage.state_acc_tma_barrier)),
                cta_tma_load_state.partition_S(g_init_tile),
                cta_tma_load_state.partition_D(s_state)
            );
        }
        __syncthreads();
        shared_storage.state_acc_tma_barrier.wait(0);
        cutlass::arch::fence_view_async_shared();
    } else if constexpr (HasStateIn && StateFP32) {
        // FP32 state: TMA load fp32 into pipeline buffer, then convert to bf16 in state_acc
        using FP32StateSmemLayout = typename Layouts::FP32StateSmemLayout;
        using TMAFP32StateSmemLayout = typename Layouts::TMAFP32StateSmemLayout;

        if (warp_role == WarpRole::LOAD_QKG && lane_predicate) {
            using BarrierType = cutlass::arch::ClusterTransactionBarrier::ValueType;
            constexpr uint32_t kFP32StateTransactionBytes = cute::cosize_v<StateSmemLayout> * sizeof(float);

            shared_storage.state_acc_tma_barrier.init(1);
            cutlass::arch::fence_barrier_init();  // generic init -> visible to async proxy (TMA complete-tx)
            shared_storage.state_acc_tma_barrier.arrive_and_expect_tx(kFP32StateTransactionBytes);

            Tensor g_init = tma_load_initial_state.get_tma_tensor(make_shape(N * H, D, D));
            auto init_off = g_init.layout()(seq_idx * H + head_idx, value_col_begin, 0);
            Tensor g_init_tile = make_tensor(g_init.data() + init_off,
                make_layout(make_shape(Int<1>{}, Int<ValueCols>{}, Int<D>{}), stride(g_init.layout())));
            Tensor s_fp32 = make_tensor(
                make_smem_ptr(reinterpret_cast<float*>(shared_storage.state_fp32_buf)),
                TMAFP32StateSmemLayout{});

            auto cta_tma_load_state = tma_load_initial_state.get_slice(Int<0>{});
            cute::copy(
                tma_load_initial_state.with(reinterpret_cast<BarrierType&>(shared_storage.state_acc_tma_barrier)),
                cta_tma_load_state.partition_S(g_init_tile),
                cta_tma_load_state.partition_D(s_fp32)
            );
        }
        __syncthreads();
        shared_storage.state_acc_tma_barrier.wait(0);
        cutlass::arch::fence_view_async_shared();

        // All threads: convert fp32 -> bf16 with layout transformation
        smem_cvt_fp32_to_bf16<FP32StateSmemLayout, StateSmemLayout, ValueCols, D, NumThreads>(
            reinterpret_cast<float*>(shared_storage.state_fp32_buf),
            shared_storage.state_acc.begin(),
            threadIdx.x);
        __syncthreads();
    } else {
        // No state in: zero-initialize state_acc
        {
            BF16* buf = shared_storage.state_acc.begin();
            constexpr int kTotal = cute::cosize_v<StateSmemLayout>;
            for (int i = threadIdx.x; i < kTotal; i += NumThreads) {
                buf[i] = BF16(0);
            }
        }
        // generic writes -> visible to async proxy (TMA state store covers t_tiles==0)
        cutlass::arch::fence_view_async_shared();
        __syncthreads();
    }
#endif

#ifndef TMA_DISABLE_ALL
    __syncthreads();

    // --- LOAD warp: issue TMA loads for v, beta, and workspace intermediates
    if (warp_role == WarpRole::LOAD_QKG && lane_predicate) {
        Tensor g_v = tma_load_v.get_tma_tensor(make_shape(H, T_total, D));
        Tensor g_beta = tma_load_beta.get_tma_tensor(make_shape(H * T_total));

        // Workspace gmem tensors
        auto g_ws_kd = tma_load_ws_kd.get_tma_tensor(make_shape(H * total_tiles, CHUNK, D));
        auto g_ws_qd = tma_load_ws_qd.get_tma_tensor(make_shape(H * total_tiles, CHUNK, D));
        auto g_ws_kr = tma_load_ws_kr.get_tma_tensor(make_shape(H * total_tiles, CHUNK, D));
        auto g_ws_gt = tma_load_ws_gt.get_tma_tensor(make_shape(H * total_tiles, D));
        auto g_ws_inv = tma_load_ws_inv.get_tma_tensor(make_shape(H * total_tiles, CHUNK, CHUNK));
        auto g_ws_mqk = tma_load_ws_mqk.get_tma_tensor(make_shape(H * total_tiles, CHUNK, CHUNK));

        LoadPipelineState load_write = cutlass::make_producer_start_state<LoadPipeline>();
        auto cta_tma_load_v = tma_load_v.get_slice(Int<0>{});
        auto cta_tma_load_beta = tma_load_beta.get_slice(Int<0>{});
        auto cta_ws_kd = tma_load_ws_kd.get_slice(Int<0>{});
        auto cta_ws_qd = tma_load_ws_qd.get_slice(Int<0>{});
        auto cta_ws_kr = tma_load_ws_kr.get_slice(Int<0>{});
        auto cta_ws_gt = tma_load_ws_gt.get_slice(Int<0>{});
        auto cta_ws_inv = tma_load_ws_inv.get_slice(Int<0>{});
        auto cta_ws_mqk = tma_load_ws_mqk.get_slice(Int<0>{});

        for (int t = 0; t < t_tiles; ++t) {
            load_pipeline.producer_acquire(load_write);
            using LoadBarrierType = typename LoadPipeline::ProducerBarrierType;
            LoadBarrierType* tma_barrier = load_pipeline.producer_get_barrier(load_write);
            int stage = load_write.index();
            int ws_idx = head_idx * total_tiles + tile_base + t;

            // TMA load v
            auto v_off = g_v.layout()(head_idx, int(bos) + t * CHUNK, value_col_begin);
            Tensor g_v_tile = make_tensor(g_v.data() + v_off,
                make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<ValueCols>{}), stride(g_v.layout())));
            Tensor s_v_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].v.begin()), TMAVOLayout{});
            cute::copy(tma_load_v.with(*tma_barrier),
                cta_tma_load_v.partition_S(g_v_tile), cta_tma_load_v.partition_D(s_v_tile));

            // TMA load beta (1D)
            int beta_linear = head_idx * T_total + (int(bos) + t * CHUNK);
            int beta_aligned = beta_linear & ~7;
            auto beta_off = g_beta.layout()(beta_aligned);
            Tensor g_beta_tile = make_tensor(g_beta.data() + beta_off, BetaSmemLayout{});
            Tensor s_beta_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].beta.begin()), TMABetaSmemLayout{});
            cute::copy(tma_load_beta.with(*tma_barrier),
                cta_tma_load_beta.partition_S(g_beta_tile), cta_tma_load_beta.partition_D(s_beta_tile));

            // TMA load workspace: k_decayed
            {
                auto off = g_ws_kd.layout()(ws_idx, 0, 0);
                Tensor g_tile = make_tensor(g_ws_kd.data() + off,
                    make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<D>{}), stride(g_ws_kd.layout())));
                Tensor s_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].k_decayed.begin()), TMAVOLayout{});
                cute::copy(tma_load_ws_kd.with(*tma_barrier), cta_ws_kd.partition_S(g_tile), cta_ws_kd.partition_D(s_tile));
            }
            // q_decayed
            {
                auto off = g_ws_qd.layout()(ws_idx, 0, 0);
                Tensor g_tile = make_tensor(g_ws_qd.data() + off,
                    make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<D>{}), stride(g_ws_qd.layout())));
                Tensor s_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].q_decayed.begin()), TMAVOLayout{});
                cute::copy(tma_load_ws_qd.with(*tma_barrier), cta_ws_qd.partition_S(g_tile), cta_ws_qd.partition_D(s_tile));
            }
            // k_restored
            {
#if K2_TCGEN05_DIRECT_A
                auto off = g_ws_kr.layout()(ws_idx, 0, 0);
                Tensor g_tile = make_tensor(g_ws_kr.data() + off,
                    make_layout(make_shape(Int<1>{}, Int<D>{}, Int<CHUNK>{}), stride(g_ws_kr.layout())));
                Tensor s_tile = make_tensor(
                    make_smem_ptr(shared_storage.input[stage].k_restored.begin()),
                    TMATCGenALayout{});
#else
                auto off = g_ws_kr.layout()(ws_idx, 0, 0);
                Tensor g_tile = make_tensor(g_ws_kr.data() + off,
                    make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<D>{}), stride(g_ws_kr.layout())));
                Tensor s_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].k_restored.begin()), TMAVOLayout{});
#endif
                cute::copy(tma_load_ws_kr.with(*tma_barrier), cta_ws_kr.partition_S(g_tile), cta_ws_kr.partition_D(s_tile));
            }
            // g_total
            {
                auto off = g_ws_gt.layout()(ws_idx, 0);
                Tensor g_tile = make_tensor(g_ws_gt.data() + off,
                    make_layout(make_shape(Int<1>{}, Int<D>{}), stride(g_ws_gt.layout())));
                Tensor s_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].g_total.begin()), TMAGTotalSmemLayout{});
                cute::copy(tma_load_ws_gt.with(*tma_barrier), cta_ws_gt.partition_S(g_tile), cta_ws_gt.partition_D(s_tile));
            }
            if constexpr (CHUNK == 32) {
                // gt1 = e^{loc_last}, second exponent-anchor factor
                auto g_ws1 = tma_load_ws_gt1.get_tma_tensor(make_shape(H * total_tiles, D));
                auto off1 = g_ws1.layout()(ws_idx, 0);
                Tensor g_tile1 = make_tensor(g_ws1.data() + off1,
                    make_layout(make_shape(Int<1>{}, Int<D>{}), stride(g_ws1.layout())));
                Tensor s_tile1 = make_tensor(make_smem_ptr(shared_storage.input[stage].g_total1.begin()), TMAGTotalSmemLayout{});
                auto cta_ws_gt1 = tma_load_ws_gt1.get_slice(Int<0>{});
                cute::copy(tma_load_ws_gt1.with(*tma_barrier), cta_ws_gt1.partition_S(g_tile1), cta_ws_gt1.partition_D(s_tile1));
            }
            // INV
            {
                auto off = g_ws_inv.layout()(ws_idx, 0, 0);
                Tensor g_tile = make_tensor(g_ws_inv.data() + off,
                    make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<CHUNK>{}), stride(g_ws_inv.layout())));
                Tensor s_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].INV.begin()), TMALMLayout{});
                cute::copy(tma_load_ws_inv.with(*tma_barrier), cta_ws_inv.partition_S(g_tile), cta_ws_inv.partition_D(s_tile));
            }
            // Mqk
            {
                auto off = g_ws_mqk.layout()(ws_idx, 0, 0);
                Tensor g_tile = make_tensor(g_ws_mqk.data() + off,
                    make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<CHUNK>{}), stride(g_ws_mqk.layout())));
                Tensor s_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].Mqk.begin()), TMALMLayout{});
                cute::copy(tma_load_ws_mqk.with(*tma_barrier), cta_ws_mqk.partition_S(g_tile), cta_ws_mqk.partition_D(s_tile));
            }

            ++load_write;
        }
        load_pipeline.producer_tail(load_write);
    }
#endif

    // --- MMA warps
    if (warp_role == WarpRole::MMA) {
        cutlass::arch::NamedBarrier compute_barrier(kComputeThreads, 0);
#ifndef TMA_DISABLE_ALL
        LoadPipelineState load_read;
        StorePipelineState out_write = cutlass::make_producer_start_state<StorePipeline>();
#endif
        int compute_tid = threadIdx.x;
#if K2_TCGEN05_PHASE6
        int tcgen05_mbar_parity = 0;   // commit mbarrier phase parity, flips per tile
#endif

        for (int t = 0; t < t_tiles; ++t) {
#ifndef TMA_DISABLE_ALL
            store_pipeline.producer_acquire(out_write);
            load_pipeline.consumer_wait(load_read);
            int load_stage = load_read.index();
            int out_stage = out_write.index();
#else
            constexpr int load_stage = 0;
            constexpr int out_stage = 0;
#endif

            Tensor v_tile = make_tensor(make_smem_ptr(shared_storage.input[load_stage].v.begin()), VOLayout{});
            Tensor beta_tile = make_tensor(make_smem_ptr(shared_storage.input[load_stage].beta.begin()), BetaSmemLayout{});
            int beta_smem_offset = (head_idx * T_total + int(bos) + t * CHUNK) & 7;
            Tensor out_tile = make_tensor(make_smem_ptr(shared_storage.output[out_stage].out.begin()), VOLayout{});

            Tensor k_decayed = make_tensor(make_smem_ptr(shared_storage.input[load_stage].k_decayed.begin()), MMALayout{});
            Tensor q_decayed = make_tensor(make_smem_ptr(shared_storage.input[load_stage].q_decayed.begin()), MMALayout{});
            Tensor g_total = make_tensor(make_smem_ptr(shared_storage.input[load_stage].g_total.begin()), GTotalLayout{});
            Tensor g_total1 = make_tensor(make_smem_ptr(shared_storage.input[load_stage].g_total1.begin()), GTotalLayout{});
            Tensor INV = make_tensor(make_smem_ptr(shared_storage.input[load_stage].INV.begin()), LMLayout{});
            Tensor Mqk = make_tensor(make_smem_ptr(shared_storage.input[load_stage].Mqk.begin()), LMLayout{});

            Tensor s_acc = make_tensor(make_smem_ptr(shared_storage.state_acc.begin()), StateSmemLayout{});
            Tensor s_acc_T = make_tensor(make_smem_ptr(shared_storage.state_acc.begin()), TransposedStateSmemLayout{});

            // Fused MMA: v_sub, v_beta, U=INV@v, out=q@s, out+=Mqk@U, s_acc_update
            // Each warp handles TWO 16x16 column blocks (N=128 / 4 warps = 32 = 2 x 16)
            // U stays in registers via SM75_U32x1_MOVM_T (no smem round-trip)
            {
#if K2_TCGEN05_DIRECT_A
            Tensor k_restored_t = make_tensor(
                make_smem_ptr(shared_storage.input[load_stage].k_restored.begin()), TCGenALayout{});
#else
            Tensor k_restored_t = make_tensor(
                make_smem_ptr(shared_storage.input[load_stage].k_restored.begin()), TransposedMMALayout{});
#endif

            constexpr int PREFETCH = 1;
            constexpr int M_BLOCKS = CHUNK / 16;   // 1 (C16) or 2 (C32)

            auto mma = make_tiled_mma(
                MMA_Atom<SM80_16x8x16_F32BF16BF16F32_TN>{},
                Layout<Shape<_1,_1>>{},
                Tile<_16,_16,_16>{}
            );

            const int warp_id = compute_tid / 32;
            const int lane_id = compute_tid % 32;
            const int group_id = (lane_id / 4) % 8;

            ThrMMA thr_mma = mma.get_slice(lane_id);

            // A copy: K_INTER → LDSM_N (for k_decayed, q_decayed, INV, Mqk)
            auto smem_tiled_copy_A = make_tiled_copy_A(Copy_Atom<SM75_U32x4_LDSM_N, BF16>{}, mma);
            auto smem_thr_copy_A   = smem_tiled_copy_A.get_thread_slice(lane_id);

            // A copy: MN_INTER → LDSM_T (for k_restored_t in Phase 7)
            auto smem_tiled_copy_A_T = make_tiled_copy_A(Copy_Atom<SM75_U16x8_LDSM_T, BF16>{}, mma);
            auto smem_thr_copy_A_T   = smem_tiled_copy_A_T.get_thread_slice(lane_id);

            // B copy: K_INTER → LDSM_N
            auto smem_tiled_copy_B = make_tiled_copy_B(Copy_Atom<SM75_U32x4_LDSM_N, BF16>{}, mma);
            auto smem_thr_copy_B   = smem_tiled_copy_B.get_thread_slice(lane_id);

            // C load/store
            auto smem_tiled_load_C  = make_tiled_copy_C(Copy_Atom<SM75_U32x4_LDSM_N, BF16>{}, mma);
            auto smem_thr_load_C    = smem_tiled_load_C.get_slice(lane_id);
            auto smem_tiled_store_C = make_tiled_copy_C(Copy_Atom<SM90_U32x4_STSM_N, BF16>{}, mma);
            auto smem_thr_store_C   = smem_tiled_store_C.get_slice(lane_id);

            // C load/store transposed (for Phase 6 state access via s_acc_T)
            auto smem_tiled_load_C_T  = make_tiled_copy_C(Copy_Atom<SM75_U16x8_LDSM_T, BF16>{}, mma);
            auto smem_thr_load_C_T    = smem_tiled_load_C_T.get_slice(lane_id);
            auto smem_tiled_store_C_T = make_tiled_copy_C(Copy_Atom<SM90_U16x8_STSM_T, BF16>{}, mma);
            auto smem_thr_store_C_T   = smem_tiled_store_C_T.get_slice(lane_id);

            Tensor A_ref = local_tile(k_decayed, make_shape(Int<16>{}, Int<16>{}), make_coord(0, 0));
            Tensor B_ref = local_tile(s_acc, make_shape(Int<16>{}, Int<16>{}), make_coord(0, 0));
            Tensor C_ref = local_tile(v_tile, make_shape(Int<16>{}, Int<16>{}), make_coord(0, 0));

            auto tCrC_ref = thr_mma.partition_C(C_ref);

            using AccFragT = decltype(thr_mma.make_fragment_C(tCrC_ref));
            using SFragT = decltype(make_fragment_like<BF16>(thr_mma.make_fragment_C(tCrC_ref)));
            using AFragT = decltype(thr_mma.partition_fragment_A(A_ref));
            using BFragT_u = decltype(thr_mma.partition_fragment_B(B_ref));
            using BF16FragT = decltype(make_fragment_like<BF16>(thr_mma.partition_fragment_A(A_ref)));

            // A-fragment double buffers for k_decayed / q_decayed, one per M-block.
            AFragT tCrA_k[M_BLOCKS], tCrA_q[M_BLOCKS];
            BF16FragT tCrAi_k[M_BLOCKS], tCrAi_q[M_BLOCKS];
            #pragma unroll
            for (int mb = 0; mb < M_BLOCKS; ++mb) {
                tCrAi_k[mb] = make_fragment_like<BF16>(thr_mma.partition_fragment_A(A_ref));
                tCrAi_q[mb] = make_fragment_like<BF16>(thr_mma.partition_fragment_A(A_ref));
                tCrA_k[mb] = thr_mma.partition_fragment_A(A_ref);
                tCrA_q[mb] = thr_mma.partition_fragment_A(A_ref);
            }
            auto tCrAi_k_view = [&](int mb) { return smem_thr_copy_A.retile_D(tCrAi_k[mb]); };
            auto tCrAi_q_view = [&](int mb) { return smem_thr_copy_A.retile_D(tCrAi_q[mb]); };

            Tensor tCrBi = make_fragment_like<BF16>(thr_mma.partition_fragment_B(B_ref));
            auto tCrBi_view = smem_thr_copy_B.retile_D(tCrBi);
            auto tCrB = thr_mma.partition_fragment_B(B_ref);

            // C32 anchor scaling on fragments.  Smem/workspace values are
            // unanchored (the raw half-1 ki would overflow bf16); the A_1
            // factor e^{C1} is applied per element at fragment load time.
            // A-fragment layout: regs 0..3 hold cols {2k,2k+1},{2k,2k+1},
            // {2k+8,2k+9},{2k+8,2k+9} of the 16-col K block, k = lane%4.
            auto scale_frag_a1 = [&](auto& frag, int col_block) {
                uint32_t* p = reinterpret_cast<uint32_t*>(&frag(0));
                int k = lane_id % 4;
                const float* gt = shared_storage.input[load_stage].g_total.begin();
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int col = col_block * 16 + ((r < 2) ? 0 : 8) + 2 * k;
                    BF16 a0v, a1v;
                    a0v.storage = uint16_t(p[r] & 0xffffu);
                    a1v.storage = uint16_t(p[r] >> 16);
                    BF16 s0 = BF16(bf16_to_f32(a0v) * gt[col]);
                    BF16 s1 = BF16(bf16_to_f32(a1v) * gt[col + 1]);
                    p[r] = (uint32_t(uint16_t(s1.storage)) << 16) | uint32_t(uint16_t(s0.storage));
                }
            };
            // kr fragments: factor A_1[row] on the half-0 (kb==0) K-block.
            auto scale_kr_a1 = [&](auto& frag, int m_block) {
                uint32_t* p = reinterpret_cast<uint32_t*>(&frag(0));
                const float* gt = shared_storage.input[load_stage].g_total.begin();
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int row = m_block * 16 + group_id + ((r % 2) ? 8 : 0);
                    float gv = gt[row];
                    BF16 a0v, a1v;
                    a0v.storage = uint16_t(p[r] & 0xffffu);
                    a1v.storage = uint16_t(p[r] >> 16);
                    BF16 s0 = BF16(bf16_to_f32(a0v) * gv);
                    BF16 s1 = BF16(bf16_to_f32(a1v) * gv);
                    p[r] = (uint32_t(uint16_t(s1.storage)) << 16) | uint32_t(uint16_t(s0.storage));
                }
            };

            AccFragT u_acc[M_BLOCKS][kBlocksPerWarp], out_acc[M_BLOCKS][kBlocksPerWarp];
            #pragma unroll
            for (int mb = 0; mb < M_BLOCKS; ++mb)
            #pragma unroll
            for (int i = 0; i < kBlocksPerWarp; ++i) {
                u_acc[mb][i] = thr_mma.make_fragment_C(tCrC_ref); clear(u_acc[mb][i]);
                out_acc[mb][i] = thr_mma.make_fragment_C(tCrC_ref); clear(out_acc[mb][i]);
            }

            // ======== Phase 1: Dual GEMM k@s and q@s (k-loop, 2 blocks per warp) ========
            constexpr int K_BLOCKS = decltype(cute::size<1>(k_decayed))::value / 16;

            #pragma unroll
            for (int mb = 0; mb < M_BLOCKS; ++mb) {
                copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(
                    local_tile(k_decayed, make_shape(Int<16>{}, Int<16>{}), make_coord(mb, 0))), tCrAi_k_view(mb));
                copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(
                    local_tile(q_decayed, make_shape(Int<16>{}, Int<16>{}), make_coord(mb, 0))), tCrAi_q_view(mb));
                if constexpr (CHUNK == 32) {
                    if (mb == 1) {
                        scale_frag_a1(tCrAi_k[mb], 0);
                        scale_frag_a1(tCrAi_q[mb], 0);
                    }
                }
            }
            copy(smem_tiled_copy_B, smem_thr_copy_B.partition_S(
                local_tile(s_acc, make_shape(Int<16>{}, Int<16>{}), make_coord(warp_id * kBlocksPerWarp, 0))), tCrBi_view);

            #pragma unroll
            for (int k = 0; k < K_BLOCKS; ++k) {
                cute::transform(tCrBi, tCrB, cute::identity{});

                if constexpr (kBlocksPerWarp == 2) {
                    copy(smem_tiled_copy_B, smem_thr_copy_B.partition_S(
                        local_tile(s_acc, make_shape(Int<16>{}, Int<16>{}), make_coord(warp_id * kBlocksPerWarp + 1, k))), tCrBi_view);
                }

                #pragma unroll
                for (int mb = 0; mb < M_BLOCKS; ++mb) {
                    cute::transform(tCrAi_k[mb], tCrA_k[mb], cute::identity{});
                    cute::transform(tCrAi_q[mb], tCrA_q[mb], cute::identity{});

                    gemm(thr_mma, tCrA_k[mb](_,_,Int<0>{}), tCrB(_,_,Int<0>{}), u_acc[mb][0]);
                    gemm(thr_mma, tCrA_q[mb](_,_,Int<0>{}), tCrB(_,_,Int<0>{}), out_acc[mb][0]);

                    if constexpr (kBlocksPerWarp == 2) {
                        cute::transform(tCrBi, tCrB, cute::identity{});
                        gemm(thr_mma, tCrA_k[mb](_,_,Int<0>{}), tCrB(_,_,Int<0>{}), u_acc[mb][1]);
                        gemm(thr_mma, tCrA_q[mb](_,_,Int<0>{}), tCrB(_,_,Int<0>{}), out_acc[mb][1]);
                    }
                }

                if (k + 1 < K_BLOCKS) {
                    #pragma unroll
                    for (int mb = 0; mb < M_BLOCKS; ++mb) {
                        copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(
                            local_tile(k_decayed, make_shape(Int<16>{}, Int<16>{}), make_coord(mb, k + 1))), tCrAi_k_view(mb));
                        copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(
                            local_tile(q_decayed, make_shape(Int<16>{}, Int<16>{}), make_coord(mb, k + 1))), tCrAi_q_view(mb));
                        if constexpr (CHUNK == 32) {
                            if (mb == 1) {
                                scale_frag_a1(tCrAi_k[mb], k + 1);
                                scale_frag_a1(tCrAi_q[mb], k + 1);
                            }
                        }
                    }
                    copy(smem_tiled_copy_B, smem_thr_copy_B.partition_S(
                        local_tile(s_acc, make_shape(Int<16>{}, Int<16>{}), make_coord(warp_id * kBlocksPerWarp, k + 1))), tCrBi_view);
                }
            }

            // ======== Phase 2: Cast out (keep in regs), load v/INV/beta ========
            SFragT out_bf16[M_BLOCKS][kBlocksPerWarp];
            #pragma unroll
            for (int mb = 0; mb < M_BLOCKS; ++mb)
            #pragma unroll
            for (int i = 0; i < kBlocksPerWarp; ++i)
                cute::transform(out_acc[mb][i], out_bf16[mb][i], [] __device__ (float x) { return BF16(x); });

            SFragT v_bf16[M_BLOCKS][kBlocksPerWarp];
            #pragma unroll
            for (int mb = 0; mb < M_BLOCKS; ++mb)
            #pragma unroll
            for (int i = 0; i < kBlocksPerWarp; ++i) {
                Tensor v_block = local_tile(v_tile, make_shape(Int<16>{}, Int<16>{}), make_coord(mb, warp_id * kBlocksPerWarp + i));
                copy(smem_tiled_load_C, smem_thr_load_C.partition_S(v_block), smem_thr_load_C.retile_D(v_bf16[mb][i]));
            }

            BF16 beta0[M_BLOCKS], beta1[M_BLOCKS];
            #pragma unroll
            for (int mb = 0; mb < M_BLOCKS; ++mb) {
                beta0[mb] = BF16(sigmoid_tanh_approx_f32(float(beta_tile(beta_smem_offset + mb * 16 + group_id))));
                beta1[mb] = BF16(sigmoid_tanh_approx_f32(float(beta_tile(beta_smem_offset + mb * 16 + group_id + 8))));
            }

            // ======== Phase 3: u = (v - u) * beta; U = INV @ u (block structure) ========
            SFragT u_bf16[M_BLOCKS][kBlocksPerWarp];
            BFragT_u tCrB_u_arr[M_BLOCKS][kBlocksPerWarp];
            uint32_t u_b_regs[4];

            auto load_inv_block = [&](int rb, int cb) {
                copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(
                    local_tile(INV, make_shape(Int<16>{}, Int<16>{}), make_coord(rb, cb))), tCrAi_k_view(0));
                cute::transform(tCrAi_k[0], tCrA_k[0], cute::identity{});
            };

            #pragma unroll
            for (int mb = 0; mb < M_BLOCKS; ++mb) {
                load_inv_block(mb, mb);
                #pragma unroll
                for (int i = 0; i < kBlocksPerWarp; ++i) {
                    cute::transform(u_acc[mb][i], u_bf16[mb][i], [] __device__ (float x) { return BF16(x); });

                    #pragma unroll
                    for (int a = 0; a < 2; ++a) {
                        #pragma unroll
                        for (int d = 0; d < 2; ++d) {
                            auto c0 = make_coord(make_coord(a, 0), 0, d);
                            auto c1 = make_coord(make_coord(a, 1), 0, d);
                            u_bf16[mb][i](c0) = (v_bf16[mb][i](c0) - u_bf16[mb][i](c0)) * beta0[mb];
                            u_bf16[mb][i](c1) = (v_bf16[mb][i](c1) - u_bf16[mb][i](c1)) * beta1[mb];
                        }
                    }

                    uint32_t* u_c = reinterpret_cast<uint32_t*>(&u_bf16[mb][i](0));
                    SM75_U32x1_MOVM_T::copy(u_c[0], u_b_regs[0]);
                    SM75_U32x1_MOVM_T::copy(u_c[1], u_b_regs[1]);
                    SM75_U32x1_MOVM_T::copy(u_c[2], u_b_regs[2]);
                    SM75_U32x1_MOVM_T::copy(u_c[3], u_b_regs[3]);

                    auto tCrB_u_tmp = thr_mma.partition_fragment_B(B_ref);
                    uint32_t* b_tmp = reinterpret_cast<uint32_t*>(&tCrB_u_tmp(0));
                    b_tmp[0] = u_b_regs[0]; b_tmp[1] = u_b_regs[1];
                    b_tmp[2] = u_b_regs[2]; b_tmp[3] = u_b_regs[3];

                    clear(u_acc[mb][i]);
                    gemm(thr_mma, tCrA_k[0](_,_,Int<0>{}), tCrB_u_tmp(_,_,Int<0>{}), u_acc[mb][i]);
                    if constexpr (M_BLOCKS == 2) {
                        if (mb == 0) {
                            // U1 is consumed both by M11@U1 and by the
                            // cross-half INV21@U1 term.  Materialize the
                            // diagonal INV11 product before building its B
                            // fragment; otherwise the fragment incorrectly
                            // contains the pre-inverse (v-u)*beta value.
                            cute::transform(u_acc[0][i], u_bf16[0][i], [] __device__ (float x) { return BF16(x); });
                        } else {
                            // U2 = bf16(INV22@v2') + bf16(INV21@U1): round each
                            // block product separately so the reference can
                            // reproduce the exact rounding structure.
                            cute::transform(u_acc[1][i], u_bf16[1][i], [] __device__ (float x) { return BF16(x); });
                            load_inv_block(1, 0);
                            clear(u_acc[1][i]);
                            gemm(thr_mma, tCrA_k[0](_,_,Int<0>{}), tCrB_u_arr[0][i](_,_,Int<0>{}), u_acc[1][i]);
                            SFragT tmp_u;
                            cute::transform(u_acc[1][i], tmp_u, [] __device__ (float x) { return BF16(x); });
                            cute::transform(u_bf16[1][i], tmp_u, u_bf16[1][i], [] __device__ (BF16 c, BF16 a) { return c + a; });
                        }
                    }
                    if constexpr (M_BLOCKS == 1) {
                        cute::transform(u_acc[mb][i], u_bf16[mb][i], [] __device__ (float x) { return BF16(x); });
                    }

                    // Rebuild the B-fragment from the UPDATED U (INV@v') result;
                    // this is what Phases 4/6 consume.  (C16 semantics preserved:
                    // the original built tCrB_u_arr after the INV gemm.)
                    u_c = reinterpret_cast<uint32_t*>(&u_bf16[mb][i](0));
                    SM75_U32x1_MOVM_T::copy(u_c[0], u_b_regs[0]);
                    SM75_U32x1_MOVM_T::copy(u_c[1], u_b_regs[1]);
                    SM75_U32x1_MOVM_T::copy(u_c[2], u_b_regs[2]);
                    SM75_U32x1_MOVM_T::copy(u_c[3], u_b_regs[3]);

                    tCrB_u_arr[mb][i] = thr_mma.partition_fragment_B(B_ref);
                    uint32_t* b_dst = reinterpret_cast<uint32_t*>(&tCrB_u_arr[mb][i](0));
                    b_dst[0] = u_b_regs[0]; b_dst[1] = u_b_regs[1];
                    b_dst[2] = u_b_regs[2]; b_dst[3] = u_b_regs[3];
                }
            }

#if K2_TCGEN05_PHASE6
            // ======== Phase 3.5 (tcgen05 only): materialize the mma operands ========
            // B = U: write each U [CHUNK,16] C-fragment through STSM_T into
            // the canonical MN-major [D,CHUNK] tcgen05 B layout.  The
            // transpose copy is the hardware-native replacement for scalar
            // fragment-coordinate unpack plus 16 per-lane shared stores.
            // A = k_restored_t: rematerialized row-major per warp row slice
            // into the canonical K-major A position (m, k).
            // Both buffers are outside the pipeline stages and are fenced +
            // barriered before the Phase-6 UTCHMMA.
            if constexpr (UseTCGen05) {
                // B = U: scalar (a,b,d) fragment-coordinate store into the
                // canonical MN-major B layout.  (An STSM_T native-store
                // experiment measured identical perf and a small
                // correctness regression, so the scalar store stays.)
                Tensor u_b = make_tensor(make_smem_ptr(shared_storage.u_tcgen05.begin()),
                    tile_to_shape(GMMA::Layout_MN_INTER_Atom<BF16>{}, make_shape(Int<128>{}, Int<16>{})));
                // C-fragment (a,b,d) mapping, derived from the HMMA baseline's
                // own beta usage: c0 (b=0) multiplies beta0 (row group_id),
                // c1 (b=1) multiplies beta1 (row group_id+8), so b selects the
                // row 0/8 half; a is the element within a column pair and d
                // the 8-column half.
                #pragma unroll
                for (int i = 0; i < kBlocksPerWarp; ++i) {
                    #pragma unroll
                    for (int a = 0; a < 2; ++a) {
                        #pragma unroll
                        for (int b = 0; b < 2; ++b) {
                            #pragma unroll
                            for (int d = 0; d < 2; ++d) {
                                auto c = make_coord(make_coord(a, b), 0, d);
                                int k_row = group_id + 8 * b;
                                int n_col = warp_id * 32 + i * 16 + 2 * (lane_id % 4) + a + 8 * d;
                                u_b(n_col, k_row) = u_bf16[0][i](c);
                            }
                        }
                    }
                }
#if !K2_TCGEN05_DIRECT_A
                Tensor a_rm = make_tensor(make_smem_ptr(shared_storage.a_tcgen05.begin()),
                    tile_to_shape(GMMA::Layout_K_INTER_Atom<BF16>{}, make_shape(Int<128>{}, Int<16>{})));
                const int a_row = warp_id * 32 + lane_id;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    a_rm(a_row, k) = k_restored_t(a_row, k);
                }
#endif

                // Publish both canonical operands and launch the asynchronous
                // state-update MMA as soon as U is ready.  Phase 4/5 below is
                // independent of Phase 6, so its HMMA/output work hides part
                // of the tcgen05 latency.  The matching wait stays at the
                // Phase-6 consumption point.
                cutlass::arch::fence_view_async_shared();
                compute_barrier.arrive_and_wait();
                if (compute_tid == 0) {
                    uint32_t mbar = (uint32_t)__cvta_generic_to_shared(
                        &shared_storage.tmem_mbar);
#if K2_TCGEN05_DIRECT_A
                    uint32_t a_base = (uint32_t)__cvta_generic_to_shared(
                        shared_storage.input[load_stage].k_restored.begin());
#else
                    uint32_t a_base = (uint32_t)__cvta_generic_to_shared(
                        shared_storage.a_tcgen05.begin());
#endif
                    uint32_t b_base = (uint32_t)__cvta_generic_to_shared(
                        shared_storage.u_tcgen05.begin());
                    uint64_t a_desc = tcgen05_smem_desc(a_base, 2048, 128);
                    uint64_t b_desc = tcgen05_smem_desc(b_base, 2048, 128);
                    uint32_t i_desc = 0x08210490u;
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    asm volatile(
                        "{.reg .pred p; setp.eq.b32 p,0,1;"
                        "tcgen05.mma.cta_group::1.kind::f16 [%0],%1,%2,%3,p;}"
                        :: "r"(shared_storage.tmem_base), "l"(a_desc),
                           "l"(b_desc), "r"(i_desc));
                    asm volatile(
                        "tcgen05.commit.cta_group::1.mbarrier::arrive::one."
                        "shared::cluster.b64 [%0];" :: "r"(mbar));
                }
            }
#endif

            // ======== Phase 4: Load Mqk, Mqk@U (block structure) + add out ========
            auto load_mqk_block = [&](int rb, int cb) {
                copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(
                    local_tile(Mqk, make_shape(Int<16>{}, Int<16>{}), make_coord(rb, cb))), tCrAi_k_view(0));
                cute::transform(tCrAi_k[0], tCrA_k[0], cute::identity{});
            };

            #pragma unroll
            for (int mb = 0; mb < M_BLOCKS; ++mb) {
                #pragma unroll
                for (int jb = 0; jb <= mb; ++jb) {
                    load_mqk_block(mb, jb);
                    #pragma unroll
                    for (int i = 0; i < kBlocksPerWarp; ++i) {
                        clear(out_acc[mb][i]);
                        gemm(thr_mma, tCrA_k[0](_,_,Int<0>{}), tCrB_u_arr[jb][i](_,_,Int<0>{}), out_acc[mb][i]);
                        // Round each block product separately (C32 has two).
                        SFragT gemm_bf16;
                        cute::transform(out_acc[mb][i], gemm_bf16, [] __device__ (float x) { return BF16(x); });
                        cute::transform(out_bf16[mb][i], gemm_bf16, out_bf16[mb][i], [] __device__ (BF16 c, BF16 a) { return c + a; });
                    }
                }
            }

            // ======== Phase 5: Store final out ========
            #pragma unroll
            for (int mb = 0; mb < M_BLOCKS; ++mb)
            #pragma unroll
            for (int i = 0; i < kBlocksPerWarp; ++i) {
                Tensor out_block = local_tile(out_tile, make_shape(Int<16>{}, Int<16>{}), make_coord(mb, warp_id * kBlocksPerWarp + i));
                copy(smem_tiled_store_C, smem_thr_store_C.retile_S(out_bf16[mb][i]), smem_thr_store_C.partition_D(out_block));
            }

            // ======== Phase 6: s_acc update ========
            // s_acc[D, D] = s_acc * g_total + k_restored_t[D, CHUNK] @ U[CHUNK, D]
            constexpr int S_M_BLOCKS = decltype(cute::size<0>(k_restored_t))::value / 16;
            constexpr int K_U_BLOCKS = CHUNK / 16;   // 1 (C16) or 2 (C32)

            // C32 folds the two anchor factors into one fp32 decay factor so the
            // decay FMA keeps the C16 single-rounding shape.
            auto g_load = [&](int idx) -> float {
                if constexpr (CHUNK == 32) {
                    return g_total(idx) * g_total1(idx);
                } else {
                    return g_total(idx);
                }
            };

#if K2_TCGEN05_PHASE6
            if constexpr (UseTCGen05) {
                // One UTCHMMA m128n128k16 replaces the 128 HMMA.16816 atoms.
                //   A = k_restored_t [D=128, K=16] rematerialized into the
                //       canonical K-major INTER layout in a_tcgen05
                //       (Phase 3.5); B = U [K=16, N=128] as canonical
                //       MN-major INTER in u_tcgen05.  Descriptors carry
                //       LBO=2048B / SBO=128B / swizzle-none, validated on
                //       B300 against a host reference (LAYOUT_MATCH).
                //   D = fp32 TMEM accumulator (128 cols), overwritten per tile.
                uint32_t mbar = (uint32_t)__cvta_generic_to_shared(
                    &shared_storage.tmem_mbar);
                tcgen05_mbar_wait(mbar, tcgen05_mbar_parity);
                tcgen05_mbar_parity ^= 1;
                asm volatile("tcgen05.fence::after_thread_sync;");

                // Epilogue: TMEM rows are physically partitioned by warp
                // position.  Warp w owns rows [w*32,w*32+32); the row field
                // in a TMEM address is only a 5-bit local offset and cannot
                // select another warp's partition.  Four 32x32b.x32 loads
                // drained with one wait::ld per tile (a 16x256b.x16 + STSM_N
                // vectorized-store variant measured 3.68 ms vs 2.09 ms, so
                // the scalar store stays).
                // new_s[j,i] = bf16(bf16_to_f32(old_s[j,i]) * g[i] + P[i,j])
                // replicates the HMMA fragment epilogue's rounding exactly.
                uint32_t r[4][32];
                #pragma unroll
                for (int nc = 0; nc < D / 32; ++nc) {
                    uint32_t src = shared_storage.tmem_base + (uint32_t)(nc * 32);
                    tcgen05_ld_32x32b_x32(src, r[nc]);
                }
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                const int s_row = warp_id * 32 + lane_id;
                const float gv = g_load(s_row);
                #pragma unroll
                for (int nc = 0; nc < D / 32; ++nc) {
                    #pragma unroll
                    for (int jj = 0; jj < 32; ++jj) {
                        int s_col = nc * 32 + jj;
                        float update = __uint_as_float(r[nc][jj]);
                        s_acc(s_col, s_row) = BF16(fmaf(
                            gv, bf16_to_f32(s_acc(s_col, s_row)), update));
                    }
                }
                asm volatile("tcgen05.fence::before_thread_sync;");
            } else
#endif
            {
            // Each warp handles columns [warp_id*32, (warp_id+1)*32] = 2 x 16x16 blocks
            // U is already in tCrB_u_arr as B operands (from Phase 3 MOVM_T)

            Tensor tCrAi_kr = make_fragment_like<BF16>(thr_mma.partition_fragment_A(A_ref));
#if K2_TCGEN05_DIRECT_A
            auto smem_tiled_copy_A_KR = smem_tiled_copy_A;
            auto smem_thr_copy_A_KR = smem_thr_copy_A;
#else
            auto smem_tiled_copy_A_KR = smem_tiled_copy_A_T;
            auto smem_thr_copy_A_KR = smem_thr_copy_A_T;
#endif
            auto tCrAi_kr_view = smem_thr_copy_A_KR.retile_D(tCrAi_kr);

            AFragT ring_A_kr[K_U_BLOCKS][PREFETCH];
            SFragT ring_S_acc[kBlocksPerWarp][PREFETCH];
            float ring_g0[PREFETCH], ring_g1[PREFETCH];

            #pragma unroll
            for (int i = 0; i < PREFETCH; ++i) {
                #pragma unroll
                for (int kb = 0; kb < K_U_BLOCKS; ++kb) {
                    Tensor kr_block = local_tile(k_restored_t, make_shape(Int<16>{}, Int<16>{}), make_coord(i, kb));
                    copy(smem_tiled_copy_A_KR, smem_thr_copy_A_KR.partition_S(kr_block), tCrAi_kr_view);
                    if constexpr (CHUNK == 32) {
                        if (kb == 0) scale_kr_a1(tCrAi_kr, i);
                    }
                    cute::transform(tCrAi_kr, ring_A_kr[kb][i], cute::identity{});
                }

                #pragma unroll
                for (int bi = 0; bi < kBlocksPerWarp; ++bi) {
                    Tensor s_block = local_tile(s_acc_T, make_shape(Int<16>{}, Int<16>{}), make_coord(i, warp_id * kBlocksPerWarp + bi));
                    copy(smem_tiled_load_C_T, smem_thr_load_C_T.partition_S(s_block), smem_thr_load_C_T.retile_D(ring_S_acc[bi][i]));
                }

                ring_g0[i] = g_load(i * 16 + group_id);
                ring_g1[i] = g_load(i * 16 + group_id + 8);
            }

            #pragma unroll
            for (int m = 0; m < S_M_BLOCKS; ++m) {
                const int slot = m % PREFETCH;

                float g0 = ring_g0[slot];
                float g1 = ring_g1[slot];

                #pragma unroll
                for (int bi = 0; bi < kBlocksPerWarp; ++bi) {
                    clear(u_acc[0][bi]);
                    #pragma unroll
                    for (int kb = 0; kb < K_U_BLOCKS; ++kb) {
                        gemm(thr_mma, ring_A_kr[kb][slot](_,_,Int<0>{}), tCrB_u_arr[kb][bi](_,_,Int<0>{}), u_acc[0][bi]);
                    }
                }

                if (m + PREFETCH < S_M_BLOCKS) {
                    #pragma unroll
                    for (int kb = 0; kb < K_U_BLOCKS; ++kb) {
                        Tensor kr_next = local_tile(k_restored_t, make_shape(Int<16>{}, Int<16>{}), make_coord(m + PREFETCH, kb));
                        copy(smem_tiled_copy_A_KR, smem_thr_copy_A_KR.partition_S(kr_next), tCrAi_kr_view);
                        if constexpr (CHUNK == 32) {
                            if (kb == 0) scale_kr_a1(tCrAi_kr, m + PREFETCH);
                        }
                        cute::transform(tCrAi_kr, ring_A_kr[kb][slot], cute::identity{});
                    }

                    ring_g0[slot] = g_load((m + PREFETCH) * 16 + group_id);
                    ring_g1[slot] = g_load((m + PREFETCH) * 16 + group_id + 8);
                }

                #pragma unroll
                for (int bi = 0; bi < kBlocksPerWarp; ++bi) {
                    #pragma unroll
                    for (int a = 0; a < 2; ++a) {
                        #pragma unroll
                        for (int d = 0; d < 2; ++d) {
                            auto c0 = make_coord(make_coord(a, 0), 0, d);
                            auto c1 = make_coord(make_coord(a, 1), 0, d);
                            ring_S_acc[bi][slot](c0) = BF16(bf16_to_f32(ring_S_acc[bi][slot](c0)) * g0 + u_acc[0][bi](c0));
                            ring_S_acc[bi][slot](c1) = BF16(bf16_to_f32(ring_S_acc[bi][slot](c1)) * g1 + u_acc[0][bi](c1));
                        }
                    }

                    Tensor s_block = local_tile(s_acc_T, make_shape(Int<16>{}, Int<16>{}), make_coord(m, warp_id * kBlocksPerWarp + bi));
                    copy(smem_tiled_store_C_T, smem_thr_store_C_T.retile_S(ring_S_acc[bi][slot]), smem_thr_store_C_T.partition_D(s_block));

                    if (m + PREFETCH < S_M_BLOCKS) {
                        Tensor s_next = local_tile(s_acc_T, make_shape(Int<16>{}, Int<16>{}), make_coord(m + PREFETCH, warp_id * kBlocksPerWarp + bi));
                        copy(smem_tiled_load_C_T, smem_thr_load_C_T.partition_S(s_next), smem_thr_load_C_T.retile_D(ring_S_acc[bi][slot]));
                    }
                }
            }
            }
            }   // end if constexpr (UseTCGen05) ... else
            compute_barrier.arrive_and_wait();

#ifndef TMA_DISABLE_ALL
            cutlass::arch::fence_view_async_shared();
            store_pipeline.producer_commit(out_write);
            load_pipeline.consumer_release(load_read);
            ++load_read;
            ++out_write;
#endif
        }
    }

#ifndef TMA_DISABLE_ALL
    if (warp_role == WarpRole::STORE && lane_predicate) {
        Tensor g_out = tma_store_out.get_tma_tensor(make_shape(H, T_total, D));
        auto cta_tma_store = tma_store_out.get_slice(Int<0>{});
        StorePipelineState out_read;
        for (int t = 0; t < t_tiles; ++t) {
            store_pipeline.consumer_wait(out_read);
            int stage = out_read.index();
            int actual_len = min(CHUNK, seq_len - t * CHUNK);

            BF16* out_stage_ptr = shared_storage.output[stage].out.begin();

            if (actual_len < CHUNK) {
                // Manual store for tail tile to avoid overwriting next sequence
                // Only one thread (lane_predicate) runs here, so loop over all D
                Tensor s_out = make_tensor(make_smem_ptr(out_stage_ptr), VOLayout{});
                for (int row = 0; row < actual_len; ++row) {
                    int64_t global_base = (bos + t * CHUNK + row) * H * D +
                                          head_idx * D + value_col_begin;
                    for (int col = 0; col < ValueCols; ++col) {
                        out_raw_ptr[global_base + col] = s_out(row, col);
                    }
                }
            } else {
                // TMA store for full tiles
                auto out_off = g_out.layout()(head_idx, int(bos) + t * CHUNK, value_col_begin);
                Tensor g_out_tile = make_tensor(g_out.data() + out_off,
                    make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<ValueCols>{}), stride(g_out.layout())));
                Tensor s_out_tile = make_tensor(make_smem_ptr(out_stage_ptr), TMAVOLayout{});
                cute::copy(
                    tma_store_out,
                    cta_tma_store.partition_S(s_out_tile),
                    cta_tma_store.partition_D(g_out_tile)
                );
                tma_store_arrive();
            }

            tma_store_wait<0>();
            store_pipeline.consumer_release(out_read);
            ++out_read;
        }

        if constexpr (HasStateOut && !StateFP32) {
            // BF16 state: TMA store directly from state_acc
            Tensor g_final = tma_store_final_state.get_tma_tensor(make_shape(N * H, D, D));
            auto state_off = g_final.layout()(seq_idx * H + head_idx, value_col_begin, 0);
            Tensor g_final_tile = make_tensor(g_final.data() + state_off,
                make_layout(make_shape(Int<1>{}, Int<ValueCols>{}, Int<D>{}), stride(g_final.layout())));
            Tensor s_state = make_tensor(make_smem_ptr(shared_storage.state_acc.begin()), TMAStateSmemLayout{});

            auto cta_tma_store_state = tma_store_final_state.get_slice(Int<0>{});
            cute::copy(
                tma_store_final_state,
                cta_tma_store_state.partition_S(s_state),
                cta_tma_store_state.partition_D(g_final_tile)
            );
            tma_store_arrive();
        }
    }

    if constexpr (HasStateOut && StateFP32) {
        // FP32 state: all threads sync, convert bf16->fp32, then STORE warp does TMA
        using FP32StateSmemLayout = typename Layouts::FP32StateSmemLayout;
        using TMAFP32StateSmemLayout = typename Layouts::TMAFP32StateSmemLayout;

        __syncthreads();  // all warps sync — pipeline smem now free

        smem_cvt_bf16_to_fp32<StateSmemLayout, FP32StateSmemLayout, ValueCols, D, NumThreads>(
            shared_storage.state_acc.begin(),
            reinterpret_cast<float*>(shared_storage.state_fp32_buf),
            threadIdx.x);
        cutlass::arch::fence_view_async_shared();  // generic-proxy writes -> visible to async proxy (TMA)
        __syncthreads();  // conversion complete

        if (warp_role == WarpRole::STORE && lane_predicate) {
            Tensor g_final = tma_store_final_state.get_tma_tensor(make_shape(N * H, D, D));
            auto state_off = g_final.layout()(seq_idx * H + head_idx, value_col_begin, 0);
            Tensor g_final_tile = make_tensor(g_final.data() + state_off,
                make_layout(make_shape(Int<1>{}, Int<ValueCols>{}, Int<D>{}), stride(g_final.layout())));
            Tensor s_fp32 = make_tensor(
                make_smem_ptr(reinterpret_cast<float*>(shared_storage.state_fp32_buf)),
                TMAFP32StateSmemLayout{});

            auto cta_tma_store_state = tma_store_final_state.get_slice(Int<0>{});
            cute::copy(
                tma_store_final_state,
                cta_tma_store_state.partition_S(s_fp32),
                cta_tma_store_state.partition_D(g_final_tile)
            );
            tma_store_arrive();
        }
    }

#if K2_TCGEN05_PHASE6
    if constexpr (UseTCGen05) {
        // Release the TMEM columns before the final CTA-wide sync.
        if (warp_id == 0) {
            asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,128;" :: "r"(shared_storage.tmem_base));
        }
    }
#endif

    __syncthreads();
#endif
}
