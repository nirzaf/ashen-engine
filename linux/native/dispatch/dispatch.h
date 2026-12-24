#pragma once
// Lightweight Apple <dispatch/dispatch.h> compatibility header for Linux C++17.
// Provides dispatch_apply_f backed by a persistent worker thread pool.
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <thread>
#include <vector>

#define DISPATCH_APPLY_AUTO nullptr

namespace ashen_dispatch {
inline bool &in_worker() {
    thread_local bool flag = false;
    return flag;
}

class Pool {
public:
    Pool() {
        unsigned hw = std::thread::hardware_concurrency();
        unsigned count = hw > 1 ? hw - 1 : 0;
        workers_.reserve(count);
        for (unsigned i = 0; i < count; ++i) {
            workers_.emplace_back([this]() { loop(); });
        }
    }

    ~Pool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
            ++generation_;
        }
        cv_start_.notify_all();
        for (auto &t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    void apply(size_t n, void *ctx, void (*fn)(void *, size_t)) {
        if (n <= 1 || workers_.empty() || in_worker()) {
            for (size_t i = 0; i < n; ++i) fn(ctx, i);
            return;
        }
        std::lock_guard<std::mutex> call_lock(call_mutex_);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ctx_ = ctx;
            fn_ = fn;
            count_ = n;
            next_.store(0, std::memory_order_relaxed);
            remaining_.store(workers_.size() + 1, std::memory_order_relaxed);
            ++generation_;
        }
        cv_start_.notify_all();
        drain();
        if (remaining_.fetch_sub(1, std::memory_order_acq_rel) != 1) {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_done_.wait(lock, [this]() { return remaining_.load(std::memory_order_acquire) == 0; });
        }
    }

private:
    void drain() {
        bool prev = in_worker();
        in_worker() = true;
        for (;;) {
            size_t i = next_.fetch_add(1, std::memory_order_relaxed);
            if (i >= count_) break;
            fn_(ctx_, i);
        }
        in_worker() = prev;
    }

    void loop() {
        size_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_start_.wait(lock, [this, seen]() { return stop_ || generation_ != seen; });
                if (stop_) return;
                seen = generation_;
            }
            drain();
            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lock(mutex_);
                cv_done_.notify_one();
            }
        }
    }

    std::mutex call_mutex_;
    std::mutex mutex_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
    void *ctx_ = nullptr;
    void (*fn_)(void *, size_t) = nullptr;
    size_t count_ = 0;
    size_t generation_ = 0;
    bool stop_ = false;
    std::atomic<size_t> next_{0};
    std::atomic<size_t> remaining_{0};
};

inline Pool &pool() {
    static Pool instance;
    return instance;
}
} // namespace ashen_dispatch

inline void dispatch_apply_f(size_t n, void *, void *ctx, void (*fn)(void *, size_t)) {
    ashen_dispatch::pool().apply(n, ctx, fn);
}

