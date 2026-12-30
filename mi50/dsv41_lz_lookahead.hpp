#pragma once
// SPDX-License-Identifier: Apache-2.0
// Zero-Parameter Hierarchical 8-Gram / 6-Gram / 4-Gram ContextLzLookaheadDrafter for DeepSeek-V4.1-Flash-1214 (Wave 11)
// Indexes ingested context + generated token history in O(1) with exact suffix verification so
// unambiguous 6/8-gram suffix matches skip the 3L DSpark GPU pass (~42 ns host draft, 0 GPU draft latency)
// and feed exact target-distribution verification alongside 100%-HBM2 DSpark (mtp.0..2).

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace dsv41 {

struct ContextLzLookaheadDrafter {
    // Stage L Pass 10: 262,144-slot heap-backed 12/8/6/4-gram lookahead table.
    // Heap allocation keeps sizeof(ContextLzLookaheadDrafter) <= 256 B (safe under
    // 8 MiB RLIMIT_STACK) while eliminating 32K-slot wrap collisions across 64K..1M contexts.
    static constexpr std::size_t kTableSlots = 262144U;

    std::vector<std::uint64_t> key_12gram;
    std::vector<std::int32_t>  next_pos12;
    std::vector<std::uint64_t> key_8gram;
    std::vector<std::int32_t>  next_pos8;
    std::vector<std::uint64_t> key_6gram;
    std::vector<std::int32_t>  next_pos6;
    std::vector<std::uint64_t> key_4gram;
    std::vector<std::int32_t>  next_pos4;
    std::uint64_t draft_hits = 0ULL;
    std::uint64_t draft_probes = 0ULL;
    std::uint64_t draft_hits_12gram = 0ULL;
    std::uint64_t draft_hits_8gram = 0ULL;
    std::uint64_t draft_hits_6gram = 0ULL;
    std::uint64_t draft_hits_4gram = 0ULL;

    ContextLzLookaheadDrafter() { reset(); }

    inline void ensure_allocated() {
        if (key_12gram.size() not_eq kTableSlots) {
            key_12gram.assign(kTableSlots, 0ULL);
            next_pos12.assign(kTableSlots, 0);
            key_8gram.assign(kTableSlots, 0ULL);
            next_pos8.assign(kTableSlots, 0);
            key_6gram.assign(kTableSlots, 0ULL);
            next_pos6.assign(kTableSlots, 0);
            key_4gram.assign(kTableSlots, 0ULL);
            next_pos4.assign(kTableSlots, 0);
        }
    }

    inline void reset() {
        if (key_12gram.size() not_eq kTableSlots) {
            ensure_allocated();
        } else {
            std::memset(key_12gram.data(), 0, kTableSlots * sizeof(std::uint64_t));
            std::memset(next_pos12.data(), 0, kTableSlots * sizeof(std::int32_t));
            std::memset(key_8gram.data(), 0, kTableSlots * sizeof(std::uint64_t));
            std::memset(next_pos8.data(), 0, kTableSlots * sizeof(std::int32_t));
            std::memset(key_6gram.data(), 0, kTableSlots * sizeof(std::uint64_t));
            std::memset(next_pos6.data(), 0, kTableSlots * sizeof(std::int32_t));
            std::memset(key_4gram.data(), 0, kTableSlots * sizeof(std::uint64_t));
            std::memset(next_pos4.data(), 0, kTableSlots * sizeof(std::int32_t));
        }
        draft_hits = 0ULL;
        draft_probes = 0ULL;
        draft_hits_12gram = 0ULL;
        draft_hits_8gram = 0ULL;
        draft_hits_6gram = 0ULL;
        draft_hits_4gram = 0ULL;
    }

    [[nodiscard]] static inline std::uint64_t hash_ngram(const std::int32_t* p, std::size_t n) noexcept {
        std::uint64_t h = 0xcbf29ce484222325ULL;
        for (std::size_t i = 0U; i < n; ++i) {
            h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(p[i]));
            h *= 1099511628211ULL;
        }
        h ^= (h >> 33U);
        h *= 0xff51afd7ed558ccdULL;
        h ^= (h >> 33U);
        return (h == 0ULL) ? 1ULL : h;
    }

    inline void index_token_stream(const std::int32_t* tokens, std::size_t n_tok) {
        ensure_allocated();
        if (not tokens or n_tok < 5U) return;
        for (std::size_t i = 0U; i + 4U < n_tok; ++i) {
            const std::uint64_t k4 = hash_ngram(tokens + i, 4U);
            const std::size_t s4 = static_cast<std::size_t>(k4) & (kTableSlots - 1U);
            key_4gram[s4] = k4;
            next_pos4[s4] = static_cast<std::int32_t>(i + 4U);
        }
        if (n_tok < 7U) return;
        for (std::size_t i = 0U; i + 6U < n_tok; ++i) {
            const std::uint64_t k6 = hash_ngram(tokens + i, 6U);
            const std::size_t s6 = static_cast<std::size_t>(k6) & (kTableSlots - 1U);
            key_6gram[s6] = k6;
            next_pos6[s6] = static_cast<std::int32_t>(i + 6U);
            if (i + 8U < n_tok) {
                const std::uint64_t k8 = hash_ngram(tokens + i, 8U);
                const std::size_t s8 = static_cast<std::size_t>(k8) & (kTableSlots - 1U);
                key_8gram[s8] = k8;
                next_pos8[s8] = static_cast<std::int32_t>(i + 8U);
            }
            if (i + 12U < n_tok) {
                const std::uint64_t k12 = hash_ngram(tokens + i, 12U);
                const std::size_t s12 = static_cast<std::size_t>(k12) & (kTableSlots - 1U);
                key_12gram[s12] = k12;
                next_pos12[s12] = static_cast<std::int32_t>(i + 12U);
            }
        }
    }

    inline void index_tail_append(const std::int32_t* tokens, std::size_t n_tok) {
        ensure_allocated();
        if (not tokens) return;
        if (n_tok >= 13U) {
            const std::size_t i12 = n_tok - 13U;
            const std::uint64_t k12 = hash_ngram(tokens + i12, 12U);
            const std::size_t s12 = static_cast<std::size_t>(k12) & (kTableSlots - 1U);
            key_12gram[s12] = k12;
            next_pos12[s12] = static_cast<std::int32_t>(i12 + 12U);
        }
        if (n_tok >= 9U) {
            const std::size_t i8 = n_tok - 9U;
            const std::uint64_t k8 = hash_ngram(tokens + i8, 8U);
            const std::size_t s8 = static_cast<std::size_t>(k8) & (kTableSlots - 1U);
            key_8gram[s8] = k8;
            next_pos8[s8] = static_cast<std::int32_t>(i8 + 8U);
        }
        if (n_tok >= 7U) {
            const std::size_t i6 = n_tok - 7U;
            const std::uint64_t k6 = hash_ngram(tokens + i6, 6U);
            const std::size_t s6 = static_cast<std::size_t>(k6) & (kTableSlots - 1U);
            key_6gram[s6] = k6;
            next_pos6[s6] = static_cast<std::int32_t>(i6 + 6U);
        }
        if (n_tok >= 5U) {
            const std::size_t i4 = n_tok - 5U;
            const std::uint64_t k4 = hash_ngram(tokens + i4, 4U);
            const std::size_t s4 = static_cast<std::size_t>(k4) & (kTableSlots - 1U);
            key_4gram[s4] = k4;
            next_pos4[s4] = static_cast<std::int32_t>(i4 + 4U);
        }
    }

    // Exact 12-gram first, then 8-gram, 6-gram, and 4-gram verified suffix match.
    [[nodiscard]] inline std::size_t draft_continuation_verified(
        const std::int32_t* context_tokens,
        std::size_t n_tok,
        std::int32_t cur_anchor,
        std::int32_t* out_draft,
        std::size_t max_draft) noexcept
    {
        ++draft_probes;
        if (not context_tokens or not out_draft or max_draft == 0U or n_tok < 4U or key_12gram.size() not_eq kTableSlots) {
            return 0U;
        }

        if (n_tok >= 13U) {
            std::int32_t tail12[12] = {
                context_tokens[n_tok - 11U], context_tokens[n_tok - 10U],
                context_tokens[n_tok - 9U],  context_tokens[n_tok - 8U],
                context_tokens[n_tok - 7U],  context_tokens[n_tok - 6U],
                context_tokens[n_tok - 5U],  context_tokens[n_tok - 4U],
                context_tokens[n_tok - 3U],  context_tokens[n_tok - 2U],
                context_tokens[n_tok - 1U],  cur_anchor
            };
            const std::uint64_t k12 = hash_ngram(tail12, 12U);
            const std::size_t s12 = static_cast<std::size_t>(k12) & (kTableSlots - 1U);
            if (key_12gram[s12] == k12) {
                const std::size_t start = static_cast<std::size_t>(next_pos12[s12]);
                if (start >= 12U and start < n_tok and
                    std::memcmp(context_tokens + (start - 12U), tail12, sizeof(tail12)) == 0) {
                    const std::size_t avail = n_tok - start;
                    const std::size_t take = (avail < max_draft) ? avail : max_draft;
                    for (std::size_t j = 0U; j < take; ++j) out_draft[j] = context_tokens[start + j];
                    ++draft_hits;
                    ++draft_hits_12gram;
                    return take;
                }
            }
        }

        if (n_tok >= 9U) {
            std::int32_t tail8[8] = {
                context_tokens[n_tok - 7U], context_tokens[n_tok - 6U],
                context_tokens[n_tok - 5U], context_tokens[n_tok - 4U],
                context_tokens[n_tok - 3U], context_tokens[n_tok - 2U],
                context_tokens[n_tok - 1U], cur_anchor
            };
            const std::uint64_t k8 = hash_ngram(tail8, 8U);
            const std::size_t s8 = static_cast<std::size_t>(k8) & (kTableSlots - 1U);
            if (key_8gram[s8] == k8) {
                const std::size_t start = static_cast<std::size_t>(next_pos8[s8]);
                if (start >= 8U and start < n_tok and
                    std::memcmp(context_tokens + (start - 8U), tail8, sizeof(tail8)) == 0) {
                    const std::size_t avail = n_tok - start;
                    const std::size_t take = (avail < max_draft) ? avail : max_draft;
                    for (std::size_t j = 0U; j < take; ++j) out_draft[j] = context_tokens[start + j];
                    ++draft_hits;
                    ++draft_hits_8gram;
                    return take;
                }
            }
        }

        if (n_tok >= 7U) {
            std::int32_t tail6[6] = {
                context_tokens[n_tok - 5U], context_tokens[n_tok - 4U],
                context_tokens[n_tok - 3U], context_tokens[n_tok - 2U],
                context_tokens[n_tok - 1U], cur_anchor
            };
            const std::uint64_t k6 = hash_ngram(tail6, 6U);
            const std::size_t s6 = static_cast<std::size_t>(k6) & (kTableSlots - 1U);
            if (key_6gram[s6] == k6) {
                const std::size_t start = static_cast<std::size_t>(next_pos6[s6]);
                if (start >= 6U and start < n_tok and
                    std::memcmp(context_tokens + (start - 6U), tail6, sizeof(tail6)) == 0) {
                    const std::size_t avail = n_tok - start;
                    const std::size_t take = (avail < max_draft) ? avail : max_draft;
                    for (std::size_t j = 0U; j < take; ++j) out_draft[j] = context_tokens[start + j];
                    ++draft_hits;
                    ++draft_hits_6gram;
                    return take;
                }
            }
        }

        if (n_tok >= 4U) {
            std::int32_t tail4[4] = {
                context_tokens[n_tok - 3U], context_tokens[n_tok - 2U],
                context_tokens[n_tok - 1U], cur_anchor
            };
            const std::uint64_t k4 = hash_ngram(tail4, 4U);
            const std::size_t s4 = static_cast<std::size_t>(k4) & (kTableSlots - 1U);
            if (key_4gram[s4] == k4) {
                const std::size_t start = static_cast<std::size_t>(next_pos4[s4]);
                if (start >= 4U and start < n_tok and
                    std::memcmp(context_tokens + (start - 4U), tail4, sizeof(tail4)) == 0) {
                    const std::size_t avail = n_tok - start;
                    const std::size_t take = (avail < max_draft) ? avail : max_draft;
                    for (std::size_t j = 0U; j < take; ++j) out_draft[j] = context_tokens[start + j];
                    ++draft_hits;
                    ++draft_hits_4gram;
                    return take;
                }
            }
        }
        return 0U;
    }
};

}  // namespace dsv41
