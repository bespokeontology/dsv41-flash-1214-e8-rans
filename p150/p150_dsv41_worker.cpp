// SPDX-License-Identifier: Apache-2.0
// Pure C++20 3x Blackhole P150A Unified 1x3 FABRIC_1D_RING TP3 Lock-Free /dev/shm Worker Daemon
// for DeepSeek-V4.1-Flash-1214 (100% Uniform WHT128-HLUT4, 130 experts/layer = 5,200 experts).
// Zero Python anywhere. Serves M=1 decode, M=6/8 DSpark verify, and M=64..4096 prefill over /dsv41_p150_ipc.

#include "p150_dsv41_engine.hpp"
#include "dsv41_p150_l1.hpp"

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <thread>

namespace {
volatile std::sig_atomic_t g_stop = 0;
void on_signal(int) { g_stop = 1; }
}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string root_env = (std::getenv("DSV41_ROOT") != nullptr)
                                         ? std::string(std::getenv("DSV41_ROOT"))
                                         : std::string(".");
        std::string experts_dir = (std::getenv("DSV41_EXPERTS_HLUT4_DIR") != nullptr)
                                      ? std::string(std::getenv("DSV41_EXPERTS_HLUT4_DIR"))
                                      : (root_env + "/experts_hlut4");
        std::string kernels_dir = root_env + "/p150/kernels";
        std::string shm_name    = "/dsv41_p150_ipc";
        std::string router_perm;
        bool selfcheck_only     = false;
        uint32_t selfcheck_layer = 0u;
        bool enable_trace       = true;
        bool reuse_shm          = false;
        bool x16_relay          = true;
        bool use_ring_fabric    = true;
        std::string bench_ring_json;
        std::string dump_bf16_path;
        uint32_t max_layers     = 40u;
        uint32_t hot_shards     = dsv41::kP150DefaultHotShards;
        bool hot_shards_explicit = false;
        bool e8_rans4_mode      = false;
        uint32_t expert_base    = dsv41::DSV41_P150_EXPERT_BASE;
        uint32_t num_experts    = dsv41::DSV41_P150_NUM_EXPERTS;
        bool expert_base_explicit = false;
        bool num_experts_explicit = false;

        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);
            if (arg == "--link-check") {
                dsv41::p150_l1_geometry_report();
                if (!dsv41::p150_hot_shards_fit(hot_shards)) {
                    std::fprintf(stderr, "[P150_DSV41] Hot-shard geometry check FAILED for %u\n", unsigned(hot_shards));
                    return 2;
                }
                std::cout << "[P150_DSV41] Link check OK (no devices opened, hot_shards=" << hot_shards
                          << ", x16_relay=" << int(x16_relay) << ")\n";
                return 0;
            } else if (arg == "--model-dir" && i + 1 < argc) {
                const std::string md = argv[++i];
                experts_dir = md + "/experts_hlut4";
                kernels_dir = md + "/p150/kernels";
            } else if (arg == "--self-test" || arg == "--selfcheck-layer0") {
                selfcheck_only = true;
                selfcheck_layer = 0u;
            } else if (arg == "--selfcheck-layer" && i + 1 < argc) {
                selfcheck_only = true;
                selfcheck_layer = static_cast<uint32_t>(std::stoul(argv[++i]));
            } else if ((arg == "--experts-dir" || arg == "--packed-root") && i + 1 < argc) {
                experts_dir = argv[++i];
            } else if (arg == "--experts-e8-rans4-dir" && i + 1 < argc) {
                experts_dir = argv[++i];
                e8_rans4_mode = true;
            } else if (arg == "--p150-expert-base" && i + 1 < argc) {
                expert_base = static_cast<uint32_t>(std::stoul(argv[++i]));
                expert_base_explicit = true;
            } else if (arg == "--p150-experts" && i + 1 < argc) {
                num_experts = static_cast<uint32_t>(std::stoul(argv[++i]));
                num_experts_explicit = true;
            } else if (arg == "--kernels-dir" && i + 1 < argc) {
                kernels_dir = argv[++i];
            } else if (arg == "--shm" && i + 1 < argc) {
                shm_name = argv[++i];
            } else if (arg == "--max-layers" && i + 1 < argc) {
                max_layers = static_cast<uint32_t>(std::stoul(argv[++i]));
            } else if (arg == "--no-trace") {
                enable_trace = false;
            } else if (arg == "--reuse-shm") {
                reuse_shm = true;
            } else if ((arg == "--hot-shards" || arg == "--p150-l1-shards") && i + 1 < argc) {
                hot_shards = static_cast<uint32_t>(std::stoul(argv[++i]));
                hot_shards_explicit = true;
            } else if (arg == "--p150-x16-relay") {
                x16_relay = true;
            } else if (arg == "--no-p150-x16-relay") {
                x16_relay = false;
            } else if (arg == "--fabric-ring") {
                use_ring_fabric = true;
            } else if (arg == "--fabric-linear") {
                use_ring_fabric = false;
            } else if (arg == "--bench-ring-delta" && i + 1 < argc) {
                bench_ring_json = argv[++i];
            } else if (arg == "--dump-bf16" && i + 1 < argc) {
                dump_bf16_path = argv[++i];
            } else if ((arg == "--router-perm" || arg == "--expert-perm") && i + 1 < argc) {
                router_perm = argv[++i];
            }
        }

        if (e8_rans4_mode) {
            if (!expert_base_explicit) expert_base = dsv41::kP150E8DefaultExpertBase;
            if (!num_experts_explicit) num_experts = dsv41::kP150E8DefaultNumExperts;
            if (!hot_shards_explicit)  hot_shards  = dsv41::kP150E8DefaultHotShards;
            hot_shards = std::clamp<uint32_t>(hot_shards, dsv41::kP150MinHotShards, dsv41::kP150E8MaxHotL1Shards);
        } else {
            hot_shards = std::clamp<uint32_t>(hot_shards, dsv41::kP150MinHotShards, dsv41::kP150MaxHotL1Shards);
        }

        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);

        dsv41::P150Dsv41Engine engine(
            experts_dir, kernels_dir, enable_trace, router_perm, hot_shards, x16_relay, use_ring_fabric,
            e8_rans4_mode, expert_base, num_experts);

        if (!bench_ring_json.empty()) {
            const bool ok = engine.bench_ring_delta(selfcheck_layer, dump_bf16_path, bench_ring_json);
            return ok ? 0 : 2;
        }

        if (selfcheck_only) {
            const bool ok = engine.selfcheck_layer(selfcheck_layer);
            return ok ? 0 : 2;
        }

        dsv41::Dsv41P150ShmMapping shm;
        if (!(reuse_shm ? shm.reuse_or_create_server(shm_name) : shm.create_server(shm_name))) {
            throw std::runtime_error("Failed to create /dev/shm channel: " + shm_name);
        }

        auto publish_mask = [&]() {
            const uint64_t m = engine.loaded_layers_mask();
            shm.ptr->loaded_layers_mask_lo = static_cast<uint32_t>(m & 0xFFFFFFFFULL);
            shm.ptr->loaded_layers_mask_hi = static_cast<uint32_t>(m >> 32);
        };

        const uint32_t initial_cnt = engine.load_available_layers(max_layers);
        if (initial_cnt > 0u && !engine.selfcheck_layer(0u)) {
            throw std::runtime_error("Startup P150 Wave 11 selfcheck_layer(0) failed min_cos >= 0.99995 gate!");
        }
        publish_mask();
        std::atomic_thread_fence(std::memory_order_release);
        shm.ptr->ready = 1u;

        std::printf("[P150_DSV41] Serving %s (pid=%d, 3x P150A 1x3 %s TP3 %s, experts=%u@base=%u, initial_layers=%u/%u, L1/card=%.2f MiB, reuse_shm=%d)\n",
                    shm_name.c_str(), int(::getpid()), use_ring_fabric ? "FABRIC_1D_RING" : "FABRIC_1D",
                    e8_rans4_mode ? "Native_E8-Int4+Rank24(hlut4=0,wht128=0)" : "HLUT4",
                    num_experts, expert_base,
                    initial_cnt, max_layers,
                    double(engine.persistent_l1_bytes_per_card()) / 1048576.0, int(reuse_shm));
        std::fflush(stdout);

        // Pin P150A /dev/shm doorbell poller to dedicated physical EPYC core 25 (CCD 6)
        {
            cpu_set_t cs;
            CPU_ZERO(&cs);
            CPU_SET(25, &cs);
            (void)::pthread_setaffinity_np(::pthread_self(), sizeof(cs), &cs);
        }

        uint32_t last_seq = shm.ptr->resp_seq.load(std::memory_order_acquire);
        uint64_t idle_spins = 0ULL;
        auto last_scan = std::chrono::steady_clock::now();

        while (!g_stop) {
            const uint32_t seq = shm.ptr->req_seq.load(std::memory_order_acquire);
            if (seq == last_seq) {
                dsv41::dsv41_cpu_relax();
                if ((++idle_spins & 0x3FFFFFFULL) == 0ULL) {
                    const auto now = std::chrono::steady_clock::now();
                    if (engine.loaded_layers_mask() != ((max_layers >= 64u) ? ~0ULL : ((1ULL << max_layers) - 1ULL)) &&
                        std::chrono::duration_cast<std::chrono::seconds>(now - last_scan).count() >= 5) {
                        engine.load_available_layers(max_layers);
                        publish_mask();
                        last_scan = now;
                    }
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
                continue;
            }
            idle_spins = 0ULL;
            last_seq = seq;

            const uint32_t op = shm.ptr->op;
            if (op == dsv41::DSV41_P150_OP_SHUTDOWN) {
                shm.ptr->status = 0;
                shm.ptr->resp_seq.store(seq, std::memory_order_release);
                break;
            } else if (op == dsv41::DSV41_P150_OP_PING) {
                publish_mask();
                shm.ptr->status = 0;
                shm.ptr->last_device_ns = 0;
                shm.ptr->resp_seq.store(seq, std::memory_order_release);
                continue;
            } else if (op == dsv41::DSV41_P150_OP_MOE_RING_SLOT) {
                const uint32_t rslot = shm.ptr->ring_slot & (dsv41::DSV41_P150_FAST_RING_SLOTS - 1u);
                auto& rs = shm.ptr->fast_slots[rslot];
                if (rs.layer >= dsv41::DSV41_P150_NUM_LAYERS || rs.rows > dsv41::DSV41_P150_FAST_MAX_ROWS) {
                    std::fprintf(stderr, "[P150_DSV41] invalid fast ring slot: layer=%u rows=%u\n", rs.layer, rs.rows);
                    rs.zero_output = 1u;
                    rs.device_ns   = 0ULL;
                    rs.status      = -3;
                    shm.ptr->last_device_ns = 0ULL;
                    shm.ptr->status = -3;
                    shm.ptr->resp_seq.store(seq, std::memory_order_release);
                    continue;
                }
                if (rs.active_pairs == 0u || rs.rows == 0u) {
                    if (rs.rows > 0u) {
                        std::memset(rs.y_out_bf16, 0, size_t(rs.rows) * dsv41::DSV41_P150_H * sizeof(uint16_t));
                    }
                    rs.zero_output = 1u;
                    rs.device_ns   = 0ULL;
                    rs.status      = 0;
                    shm.ptr->last_device_ns = 0ULL;
                    shm.ptr->status = 0;
                    shm.ptr->resp_seq.store(seq, std::memory_order_release);
                    continue;
                }
                try {
                    const auto tw0 = std::chrono::steady_clock::now();
                    (void)engine.forward_moe(
                        rs.layer, rs.rows, rs.input_is_wht_rotated != 0u,
                        rs.row_slots, rs.row_weights, rs.x_in_bf16, rs.y_out_bf16);
                    const uint64_t wall_ns = uint64_t(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - tw0).count());
                    if (engine.loaded_layers_mask() != ((max_layers >= 64u) ? ~0ULL : ((1ULL << max_layers) - 1ULL))) {
                        publish_mask();
                    }
                    rs.zero_output = 0u;
                    rs.device_ns   = wall_ns;
                    rs.status      = 0;
                    shm.ptr->last_device_ns = wall_ns;
                    shm.ptr->total_device_ns.fetch_add(wall_ns, std::memory_order_relaxed);
                    shm.ptr->status = 0;
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "[P150_DSV41] forward_moe ring error: %s\n", ex.what());
                    rs.status = -1;
                    shm.ptr->status = -1;
                }
                shm.ptr->resp_seq.store(seq, std::memory_order_release);
            } else if (op == dsv41::DSV41_P150_OP_MOE_FORWARD) {
                try {
                    const uint64_t ns = engine.forward_moe(
                        shm.ptr->layer, shm.ptr->rows, shm.ptr->input_is_wht_rotated != 0u,
                        shm.ptr->row_slots, shm.ptr->row_weights, shm.ptr->x_in_bf16, shm.ptr->y_out_bf16);
                    publish_mask();
                    shm.ptr->last_device_ns = ns;
                    shm.ptr->total_device_ns.fetch_add(ns, std::memory_order_relaxed);
                    shm.ptr->status = 0;
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "[P150_DSV41] forward_moe error: %s\n", ex.what());
                    shm.ptr->status = -1;
                }
                shm.ptr->resp_seq.store(seq, std::memory_order_release);
            } else {
                shm.ptr->status = -2;
                shm.ptr->resp_seq.store(seq, std::memory_order_release);
            }
        }

        std::printf("[P150_DSV41] Worker exiting cleanly.\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[P150_DSV41] Fatal error: %s\n", e.what());
        return 1;
    }
}
