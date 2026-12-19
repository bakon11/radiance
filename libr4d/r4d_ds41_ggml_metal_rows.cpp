/* r4d_ds41_ggml_metal_rows.cpp -- the Metal build's row table: the DS41 ggml rows (slice 73) and
 * the attention, sparse-walk and elem rows (slice 74) declared against libr4d's row ABI. Only
 * the rows the Metal build serves are in kKernels; the launchers live in
 * r4d_ds41_ggml_metal.mm and r4d_ds41_attn_metal.mm. */
#include "r4d_plugin.h"
#include "rad_op_schemas.h"
#include "rad_abi_layout.h"
#include "rad_row_macros.h"

#define R4D_DS41_SPECS
#include "r4d_ds41_ggml.inc"
#include "r4d_ds41_sparse.inc"
#include "r4d_ds41_walk.inc"
#define R4D_DS41_ELEM_SLICE74 1
#include "r4d_ds41_elem.inc"
#undef R4D_DS41_ELEM_SLICE74
#undef R4D_DS41_SPECS

static const RadKernelInfo kKernels[] = {
#define R4D_DS41_ROWS
#include "r4d_ds41_ggml.inc"
#include "r4d_ds41_sparse.inc"
#include "r4d_ds41_walk.inc"
#define R4D_DS41_ELEM_SLICE74 1
#include "r4d_ds41_elem.inc"
#undef R4D_DS41_ELEM_SLICE74
#undef R4D_DS41_ROWS
};

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libr4d",
    "0.5.0",
    "the RDNA4 kernel library's Metal DS41 rows: ggml GEMMs, attention, sparse walk and elem",
    "metal",
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_plugin_open(void) { return RAD_OK; }

extern "C" int rad_kernel_count(void) { return NELEM(kKernels); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return i >= 0 && i < rad_kernel_count() ? &kKernels[i] : nullptr;
}

static const RadKernelSchemaSubset& plugin_schemas(void) {
    static const RadKernelSchemaSubset sub = rad_build_kernel_schema_subset(kKernels, NELEM(kKernels));
    return sub;
}
extern "C" int rad_kernel_schema_count(void) { return plugin_schemas().count; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    const RadKernelSchemaSubset& sub = plugin_schemas();
    return i >= 0 && i < sub.count ? sub.items[i] : nullptr;
}
