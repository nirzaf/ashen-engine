// NumPy's PyDataMem_Handler, version 1. Leave its small block cache and ownership rules intact.
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <new>
#include <mutex>

namespace {
struct Handler {
    char name[127];
    uint8_t version;
    void *context;
    void *(*take)(void *, size_t);
    void *(*zero)(void *, size_t, size_t);
    void *(*resize)(void *, void *, size_t);
    void (*drop)(void *, void *, size_t);
};
const size_t large = 64 << 20;
void (*measure)(size_t *);
thread_local size_t needed, left;

// Empty arrays can live a long time before any of their pages count as used. Count them here too.
// Only resize needs to find an old size. There are few blocks this large.
struct Block { void *data; size_t size; Block *next; };
Block *blocks;
std::mutex door;
size_t live, ceiling;

Block **find(void *p) {
    Block **q = &blocks;
    while (*q && (*q)->data != p) q = &(*q)->next;
    return q;
}

template<class Make>
void *checked(void *p, size_t n, Make make) {
    size_t room = 0;
    if (n >= large) measure(&room);         // may take the Python lock, never under ours
    std::lock_guard<std::mutex> lock(door);
    Block **place = p ? find(p) : &blocks;
    Block *old = p ? *place : nullptr;
    size_t before = old ? old->size : 0;
    if (n >= large && n > before) {
        ceiling = live ? std::max(ceiling, room) : room;
        // A moving realloc may need the entire new block before it releases the old one.
        size_t spare = std::min(room, ceiling-live+before);
        if (n > spare) { needed = n; left = spare; return nullptr; }
    }
    Block *fresh = old;
    if (!old && n >= large && !(fresh = new(std::nothrow) Block)) return nullptr;
    void *result = make();
    if (!result && n) { if (!old) delete fresh; return nullptr; }
    if (old) { live -= before; *place = old->next; }
    if (n >= large) {
        *fresh = {result, n, blocks};
        blocks = fresh;
        live += n;
    } else delete old;
    return result;
}

void *take(void *ctx, size_t n) {
    auto h = static_cast<Handler *>(ctx);
    auto make = [&] { return h->take(h->context, n); };
    return n < large ? make() : checked(nullptr, n, make);
}

void *zero(void *ctx, size_t count, size_t size) {
    if (size && count > SIZE_MAX/size) return nullptr;
    auto h = static_cast<Handler *>(ctx);
    auto make = [&] { return h->zero(h->context, count, size); };
    return count*size < large ? make() : checked(nullptr, count*size, make);
}

void *resize(void *ctx, void *p, size_t n) {
    auto h = static_cast<Handler *>(ctx);
    return checked(p, n, [&] { return h->resize(h->context, p, n); });
}

void drop(void *ctx, void *p, size_t n) {
    if (n >= large) {
        std::lock_guard<std::mutex> lock(door);
        Block **place = find(p);
        if (Block *b = *place) { live -= b->size; *place = b->next; delete b; }
    }
    auto h = static_cast<Handler *>(ctx);
    h->drop(h->context, p, n);
}
}

extern "C" void *ashen_arrays(Handler *original, void (*available)(size_t *)) {
    static Handler handler = {"Ashen", 1, original, take, zero, resize, drop};
    measure = available;
    return original->version == 1 ? &handler : nullptr;
}

extern "C" size_t ashen_refused(size_t *available) {
    *available = left;
    size_t n = needed;
    needed = 0;
    return n;
}
