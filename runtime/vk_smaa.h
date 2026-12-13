// SMAA (vk_smaa.c): host anti-aliasing that can take the game's FXAA's place (the FXAA setting,
// TOTK_FXAA: off, the game's own FXAA, SMAA or SMAA T2x), with an optional debug split view
// (TOTK_AA_DEBUG).
#pragma once
#include "vk.h"

typedef struct VkExec VkExec;
typedef struct VkExecJob VkExecJob;
typedef struct VkExecTarget VkExecTarget;

// The FXAA setting as a mode: 0 = off, 1 = the game's FXAA, 2 = SMAA, 3 = SMAA T2x. The values an
// older build wrote ("0" and "1") keep their meaning, and a value the mode does not know is the
// game's FXAA, the setting's old default.
int vk_smaa_mode(void);
// 1 while SMAA can run: its pipelines and textures are not made yet on the first call, and a failure
// making them turns this to 0 for the run, the mode then behaving as the game's FXAA.
int vk_smaa_ready(void);
// 1 when the target is one SMAA works on: the game's RGBA16F light target at its base level and
// layer, single-sampled, not 3D.
int vk_smaa_fits(const VkExecTarget *t);
// The sequential replay, at the game's in-place FXAA draw (vk_dlaa_skip_draw, that draw's pass open):
// ends the pass, runs the passes over the scene target and begins the pass again, as
// vk_dlaa_hud does for frame generation's copy.
void vk_smaa_run(VkExec *ex, const VkExecTarget *scene);
// A chunked replay's scan, at each draw (vk_exec.c scan_draw, beside vk_dlaa_hud_plan): 1 with the
// record due before this draw (j), which vk_smaa_exec records on the chunk that holds the draw
// (vk_exec.c run_job).
int vk_smaa_plan(const VkExec *ex, VkExecJob *j);
void vk_smaa_exec(VkExec *ex, const VkExecJob *j);
