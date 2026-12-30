// Everything Ashen draws on this Mac shares the graphics chip with the screen.
// A few turns are handed round among all its processes, and each stretch of
// work holds one from its commit until the chip has finished it. However many
// films are started together, the chip never has more waiting than one film
// gives it, so windows keep moving and the rest line up behind.
#pragma once
#include <fcntl.h>
#include <limits.h>
#include <sys/file.h>
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <mutex>
#include <string>
#include <thread>

namespace ashen {

class Turns {
    static constexpr int count = 6;
    std::mutex gate;
    int files[count];
    bool ours[count] = {};

    Turns() {
        char folder[PATH_MAX] = {};
        if (!confstr(_CS_DARWIN_USER_TEMP_DIR, folder, sizeof folder)) std::snprintf(folder, sizeof folder, "/tmp/");
        for (int i = 0; i < count; ++i)
            files[i] = open((std::string(folder) + "ashen-turn-" + std::to_string(i)).c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    }

    int now() {
        std::lock_guard<std::mutex> hold(gate);
        for (int i = 0; i < count; ++i)
            if (!ours[i] && files[i] >= 0 && !flock(files[i], LOCK_EX | LOCK_NB)) {
                ours[i] = true;
                return i;
            }
        return -1;
    }

public:
    static Turns &shared() {
        static Turns *one = new Turns;                 // kept to the very end, as work may finish after main
        return *one;
    }

    // A process that ends gives its turns back by itself. One that was paused
    // does not, so nobody waits for ever.
    int take(const std::atomic<bool> *refused = nullptr) {
        const auto from = std::chrono::steady_clock::now();
        for (;;) {
            if (refused && *refused) return -1;
            const int turn = now();
            if (turn >= 0 || std::chrono::steady_clock::now() - from > std::chrono::seconds(5)) return turn;
            std::this_thread::sleep_for(std::chrono::microseconds(250));
        }
    }

    void give(int turn) {
        if (turn < 0) return;
        std::lock_guard<std::mutex> hold(gate);
        flock(files[turn], LOCK_UN);
        ours[turn] = false;
    }
};

} // namespace ashen
