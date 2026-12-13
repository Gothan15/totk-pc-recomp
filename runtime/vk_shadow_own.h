// The own far shadow map (shadow_far = own|own_plus, vk_shadow_own.c): infrastructure only until the
// cascade-matrix patch is identified. The setting alone never records the map: without a configured patch
// (shadow_far_patch, empty by default) the far cascades' casters are only counted and logged, and neither
// the re-draw nor the composite runs. See the long comment at the top of vk_shadow_own.c.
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
    float m[16];         // view space -> own cascade clip space, rows u, v, depth, w
} VkShadowOwnWant;

// At each present (vk_backend.c): reads shadow_far and the shadow_far_* knobs.
void vk_shadow_own_frame(void);
// The setting is own or own_plus. The contact plan (vk_contact.c) keeps its job for the composite then.
int vk_shadow_own_wanted(void);
// Before the device goes away.
void vk_shadow_own_release(void);
// The composite point (vk_contact_exec, after the contact march): refreshes the due own cascades from the
// casters captured this frame and composites them over the scene colour. Nothing while no patch is
// configured, in menus (the job's fade), or without this frame's sun visibility.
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
