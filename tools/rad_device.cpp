/* rad-device -- print the selected device backend and verify a small allocation/copy round trip.
 *
 * The acceptance probe for the Metal port: on a Mac built with RAD_WITH_METAL it prints
 * `backend=metal` with the device name, unified=1 and vram = RAM. On a host backend it prints
 * `backend=host`. Exits non-zero if a copy through the selected backend miscompares.
 */
#include "device/device.h"

#include <cstdint>
#include <cstdio>

int main() {
    const int n = rad_dev_count();
    if (n < 1) {
        std::printf("backend=%s devices=%d\n", rad::device_backend_name(), n);
        std::fprintf(stderr, "rad-device: no device\n");
        return 1;
    }
    RadDeviceProps p{};
    if (rad_dev_props(0, &p) < 0) {
        std::printf("backend=%s devices=%d\n", rad::device_backend_name(), n);
        std::fprintf(stderr, "rad-device: rad_dev_props: %s\n", rad_dev_last_error());
        return 1;
    }
    std::printf("backend=%s devices=%d device=\"%s\" arch=%s unified=%d n_cu=%d warp_size=%d "
                "vram_bytes=%lld vram_free=%lld\n",
                rad::device_backend_name(), n, p.name, p.arch, p.unified, p.n_cu, p.warp_size,
                (long long)p.vram_bytes, (long long)p.vram_free);

    /* Self-check: allocate two device buffers, fill, copy by stream, sync and compare. */
    const int64_t bytes = 4096;
    void* a = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
    void* b = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
    RadStream s = nullptr;
    int rc = RAD_OK;
    if (!a || !b || rad_stream_create(&s, 0) != RAD_OK) rc = RAD_E_NOMEM;
    else {
        if ((rc = rad_memset_async(a, 0x5a, bytes, s)) == RAD_OK &&
            (rc = rad_memcpy_async(b, a, bytes, s)) == RAD_OK &&
            (rc = rad_stream_sync(s)) == RAD_OK) {
            const uint8_t* q = (const uint8_t*)b;
            for (int64_t i = 0; i < bytes; ++i)
                if (q[i] != 0x5a) { rc = RAD_E_DEVICE; break; }
        }
    }
    if (rc != RAD_OK) {
        std::fprintf(stderr, "rad-device: round trip failed: %s (%d)\n",
                     rad_dev_last_error(), rc);
        return 1;
    }
    rad_stream_destroy(s);
    rad_dev_free(b, RAD_MEM_DEVICE);
    rad_dev_free(a, RAD_MEM_DEVICE);
    std::printf("round-trip=ok\n");
    return 0;
}
