// The own far shadow map (shadow_far = own|own_plus, vk_shadow_own.c). Census v2 identified the
// cascade matrix as the light camera block's view-projection (v1 offset 48, the shadow_far_patch
// default), so the setting records and composites the map; shadow_far_patch = none returns
// to counting the far casters only (an empty value means the default). See the long comment at the top of vk_shadow_own.c.
#pragma once

#include <stdint.h>

#include "vk_exec.h"

// One own cascade's re-draw order for the frame being replayed, decided by vk_shadow_own_want.
typedef struct {
    int mode;            // 0: nothing this frame; 1: count the casters only (no patch configured);
                         // 2: capture them for the re-draw with the matrix below patched in
    int stage;           // NVN stage of the uniform block to patch (0 vertex, 1 fragment)
    int slot;            // its NVN uniform slot (the census's v<slot> / f<slot> numbering)
    uint32_t offset;     // byte offset of the matrix inside the block
    uint32_t bytes;      // 64 (4 rows) or 48 (3 rows, the w row implicit)
    int transpose;       // write the matrix transposed (column-major guest blocks)
    float m[16];         // world space -> own cascade clip space, rows u, v, depth, w
} VkShadowOwnWant;

// At each present (vk_backend.c): reads shadow_far and the shadow_far_* knobs.
void vk_shadow_own_frame(void);
// 1 mientras shadow_far es own/own_plus según el último present: el caller de cada draw lo mira en línea
// y con 0 ni llama a la captura de casters (vk_exec_draw.c shadow_own_capture).
extern volatile int vk_shadow_own_on;
// The setting is own or own_plus. The contact plan (vk_contact.c) keeps its job for the composite then.
int vk_shadow_own_wanted(void);
// Before the device goes away.
void vk_shadow_own_release(void);
// The composite point (vk_contact_exec, after the contact march): refreshes the due own cascades from the
// casters captured this frame and composites them over the scene colour. Nothing while the patch is
// set to none, in menus (the job's fade), or without this frame's sun visibility.
void vk_shadow_own_exec(VkExec *ex, const VkExecJob *j);
// A draw of guest cascade `guest` (2 or 3, the far pair) is about to record: what to do with it this frame.
// Called from the draw ops (vk_exec_draw.c) for every such draw while the setting is on; cheap when the
// frame's decision is already made.
VkShadowOwnWant vk_shadow_own_want(int guest, uint64_t frame);
// Capture bookkeeping from vk_exec_draw.c, for the periodic log line: a caster listed, or left out
// (reason: 0 pipeline still building, 1 descriptors not packable, 2 patch block absent or too small,
// 3 primitive or index form not re-drawn).
void vk_shadow_own_note(int cascade, int listed, int reason);
// vk_exec_draw.c: records the casters captured for own cascade `cascade` this frame into the D16 view
// (2048x2048, cleared to 1), merging the recording contexts' lists as the per-object motion does. Only
// captures of this submission (ex->fence) are recorded; older ones are dropped and counted. Returns the
// draws recorded, 0 when none were captured or all were dropped.
int vk_shadow_own_emit(VkExec *ex, int cascade, VkImageView depth);
