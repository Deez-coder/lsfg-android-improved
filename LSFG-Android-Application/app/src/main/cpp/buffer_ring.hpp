#pragma once

// Ownership bookkeeping for buffers shown through SurfaceFlinger transactions. Pure logic (no
// Android / Vulkan), so tools/buffer_ring_test.cpp can stress it on a desktop machine.
//
// Contract used (surface_control.h): when transaction N replaces the buffer set by transaction N-1,
// the reference on N-1's buffer is released in N's OnComplete callback, after the "previous release
// fence" passed there has signalled. A buffer is therefore written again only after the callback of
// the transaction that REPLACED it.

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <vector>

namespace lsfg_android {

class BufferRing {
public:
    explicit BufferRing(int count) : state_(static_cast<size_t>(count), State::Free) {
        for (int i = 0; i < count; ++i) free_.push_back({i, -1});
    }

    struct Slot {
        int index = -1;
        int releaseFd = -1;  // wait for this before writing (caller closes it); -1 = ready
    };

    // Longest-free buffer first. index -1 when none became free within `waitNs`.
    Slot acquire(int64_t waitNs) {
        std::unique_lock<std::mutex> lk(mu_);
        if (!cv_.wait_for(lk, std::chrono::nanoseconds(waitNs), [&] { return !free_.empty(); })) return {};
        const Slot s = free_.front();
        free_.pop_front();
        state_[static_cast<size_t>(s.index)] = State::Writing;
        return s;
    }

    // The buffer will not be shown after all. `releaseFd`: fence to wait for before the next write.
    void cancel(int index, int releaseFd = -1) { giveBack(index, State::Writing, releaseFd); }

    // The buffer goes out with the next transaction. Returns the buffer it replaces (-1 = none);
    // that index must come back through released() from this transaction's OnComplete.
    int queued(int index) {
        std::lock_guard<std::mutex> lk(mu_);
        state_[static_cast<size_t>(index)] = State::Shown;
        const int prev = last_;
        last_ = index;
        return prev;
    }

    // From OnComplete. Returns false (and does not take the fd) if the index was not on screen.
    bool released(int index, int releaseFd) { return giveBack(index, State::Shown, releaseFd); }

    int freeCount() {
        std::lock_guard<std::mutex> lk(mu_);
        return static_cast<int>(free_.size());
    }

    // Fences still attached to free buffers, for closing at teardown.
    std::vector<int> takeFences() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<int> out;
        for (auto &s : free_) {
            if (s.releaseFd >= 0) out.push_back(s.releaseFd);
            s.releaseFd = -1;
        }
        return out;
    }

private:
    enum class State { Free, Writing, Shown };

    bool giveBack(int index, State expected, int fd) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (index < 0 || index >= static_cast<int>(state_.size()) ||
                state_[static_cast<size_t>(index)] != expected) return false;
            state_[static_cast<size_t>(index)] = State::Free;
            free_.push_back({index, fd});
        }
        cv_.notify_one();
        return true;
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<State> state_;
    std::deque<Slot> free_;
    int last_ = -1;
};

} // namespace lsfg_android
