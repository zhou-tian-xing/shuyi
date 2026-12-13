// Bucketed transposition table.
//
// 16-byte entries, four per 64-byte cache line: a probe touches exactly one
// line, and the four entries share the low bits of the table index so a
// replacement decision is made without a second cache miss.  The key stored is
// the *high* 32 bits of the Zobrist key; this game's positions are narrow enough
// that a 32-bit tag plus the bucket index is a fine collision filter (and the
// search is verified against a TT-free minimax in the tests).
//
// Scores here are real numbers of half-points: this game has no mate score and
// no ply-dependent score adjustment, which removes a whole class of TT bugs.
#pragma once

#include "shuyi_nnue/board.h"

#include <cstdint>
#include <algorithm>
#include <cstring>
#include <vector>

namespace shuyi::nnue {

enum TTBound : std::uint8_t { kTtNone = 0, kTtUpper = 1, kTtLower = 2, kTtExact = 3 };

struct TTEntry {
    std::uint32_t key = 0;   // high 32 bits of the Zobrist key
    std::uint16_t move = kMoveNone;
    std::int16_t score = 0;
    std::int16_t eval = 0;
    std::uint8_t depth = 0;
    std::uint8_t bound = kTtNone;
    std::uint8_t gen = 0;
    std::uint8_t hasEval = 0;
};
static_assert(sizeof(TTEntry) == 16, "TTEntry must stay one 16-byte entry");

struct TTProbe {
    bool hit = false;
    bool hasMove = false;
    bool hasEval = false;
    std::uint16_t move = kMoveNone;
    int score = 0;
    int eval = 0;
    int depth = 0;
    int bound = kTtNone;
};

class TranspositionTable {
public:
    static constexpr int kBucket = 4;

    void resize(std::size_t megabytes) {
        std::size_t bytes = megabytes * 1024ull * 1024ull;
        std::size_t buckets = bytes / (sizeof(TTEntry) * kBucket);
        if (buckets < 1) buckets = 1;
        buckets_.assign(buckets * kBucket, TTEntry{});
        mask_ = static_cast<std::uint64_t>(buckets - 1);
    }
    void clear() {
        std::fill(buckets_.begin(), buckets_.end(), TTEntry{});
    }
    void newSearch() { ++gen_; }
    std::size_t entryCount() const { return buckets_.size(); }

    TTProbe probe(std::uint64_t key) const {
        TTProbe out;
        if (buckets_.empty()) return out;
        const std::uint32_t tag = static_cast<std::uint32_t>(key >> 32);
        const TTEntry* bucket = &buckets_[static_cast<std::size_t>((key & mask_) * kBucket)];
        const TTEntry* best = nullptr;
        for (int i = 0; i < kBucket; ++i) {
            const TTEntry& e = bucket[i];
            if (e.bound == kTtNone || e.key != tag) continue;
            if (best == nullptr || e.depth > best->depth) best = &e;
        }
        if (best == nullptr) return out;
        out.hit = true;
        out.move = best->move;
        out.hasMove = best->move != kMoveNone;
        out.hasEval = best->hasEval != 0;
        out.score = best->score;
        out.eval = best->eval;
        out.depth = best->depth;
        out.bound = best->bound;
        return out;
    }

    void store(std::uint64_t key, std::uint16_t move, int score, int eval, int depth, int bound,
               bool hasEval) {
        if (buckets_.empty()) return;
        const std::uint32_t tag = static_cast<std::uint32_t>(key >> 32);
        TTEntry* bucket = &buckets_[static_cast<std::size_t>((key & mask_) * kBucket)];
        TTEntry* slot = nullptr;
        for (int i = 0; i < kBucket; ++i) {
            TTEntry& e = bucket[i];
            if (e.bound != kTtNone && e.key == tag) { slot = &e; break; }
        }
        if (slot == nullptr) {
            // Prefer an empty slot, then the shallowest entry, age-penalised so
            // an old deeper entry does not pin the bucket forever.
            int bestValue = 0x7FFFFFF;
            for (int i = 0; i < kBucket; ++i) {
                TTEntry& e = bucket[i];
                const int age = (gen_ - e.gen) & 0xFF;
                const int value = (e.bound == kTtNone) ? -100000 : (e.depth - age * 2);
                if (value < bestValue) {
                    bestValue = value;
                    slot = &e;
                    if (e.bound == kTtNone) break;
                }
            }
        }
        if (slot->bound != kTtNone && slot->key == tag && slot->depth > depth &&
            bound != kTtExact)
            return;  // keep the deeper result
        slot->key = tag;
        if (move != kMoveNone || slot->bound == kTtNone) slot->move = move;
        slot->score = static_cast<std::int16_t>(score);
        slot->eval = static_cast<std::int16_t>(eval);
        slot->depth = static_cast<std::uint8_t>(depth > 255 ? 255 : depth);
        slot->bound = static_cast<std::uint8_t>(bound);
        slot->gen = gen_;
        slot->hasEval = hasEval ? 1 : 0;
    }

private:
    std::vector<TTEntry> buckets_;
    std::uint64_t mask_ = 0;
    std::uint8_t gen_ = 0;
};

}  // namespace shuyi::nnue
