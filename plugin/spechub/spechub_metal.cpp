/* plugin/spechub/spechub_metal.cpp -- spechub's Metal device rows.
 *
 * Apple's GPU has no double (MSL: "Metal does not support the double ... data types") and every
 * coupling law here is an FP64 softmax with a 53-bit uniform (abi/rad_spechub.h). So the rows are
 * the reference arithmetic over the card's own buffers: a Metal device pointer is its host pointer
 * (core/device/metal.cpp, unified memory), and rad_stream_sync finishes what wrote the operands
 * before the host reads them. Bit-exact against the reference rows by construction; the cost of
 * the row is one stream sync a launch. A pure-MSL walk would need a soft-double exp that matches
 * Apple libm's bit for bit.
 */
#include "spechub.h"

#include "rad_device.h"   /* rad_stream_sync */

namespace {

/* The operands are the card's: drain the stream that produces them, then the host row. */
int metal_row(const RadArgs* a, RadStream s, int (*host_row)(const RadArgs*, RadStream)) {
    if (s) {
        const int rc = rad_stream_sync(s);
        if (rc != RAD_OK) return rc;
    }
    return host_row(a, s);
}

}  /* namespace */

int rad_mine_mtp_couple_propose_launch(const RadArgs* a, RadStream s) {
    return metal_row(a, s, rad_ref_mtp_couple_propose);
}

int rad_mine_mtp_couple_verify_launch(const RadArgs* a, RadStream s) {
    return metal_row(a, s, rad_ref_mtp_couple_verify);
}

int rad_mine_dflash_couple_launch(const RadArgs* a, RadStream s) {
    return metal_row(a, s, rad_ref_dflash_couple);
}

int rad_mine_mtp_trav_verify_launch(const RadArgs* a, RadStream s) {
    return metal_row(a, s, rad_ref_mtp_trav_verify);
}
