# Overlay menu redesign: Control layout, Herencia skin

Approved direction: the settings-menu layout of *Control* / *Alan Wake 2* (borderless top
tabs, one sliding underline, large readable rows, value always in the same column) in the
usb_monitor "Herencia" skin: broken white `#F0F3F6` / `#FBFDFE`, carbon black
`#252629` / `#121721`, brass gold `#BC923F` / `#A8822F`, steel `#5C6A7B` in details,
rounded corners, Playfair Display for titles, Inter for the interface and JetBrains Mono
for small caps and values. No vertical red rule. Animations are short (180-260 ms),
never block input: focus moves first and the animation chases it.

The three fonts are already embedded in the port (`runtime/ui/fonts_herencia.h`, SIL OFL
1.1, licences in `runtime/ui/fonts/`), so no font binaries are added by this work.

Final information architecture (phases 2-4): **Quick, Image, Game, Controls, Content,
System**, with subpages inside Image and Controls, global search with the route to each
row, favourites/recents on Quick, and Advanced as "Diagnostics" inside System. Frame
generation and its MV correction stay reachable from Quick and from Image > Performance;
they never move to Advanced.

## Phases

### Phase 0 - reorder and hide conditionals

- Group the Screen tab (output / capture / frame rate / HDR) and the Graphics tab
  (world / effects / colour) so related rows sit together.
- Hide conditional rows that are pure noise when their feature is off (HDR sliders with
  HDR off is the first case; done in phase 1 for the Herencia presentation).
- No cfg keys, persistence, pause, guest input, mods, cheats, amiibo or exit behaviour
  changes in any phase unless a phase says so explicitly.

### Phase 1 - skin, density, short description, animation (this change)

Herencia presentation only; the sidebar and NVIDIA presentations keep their previous
palette, geometry and density.

- Borderless top tabs (text only) with a gold/steel underline that slides to the active
  label in about 200 ms. The ten current sections stay; L/R and Q/E still switch, a
  click or A still selects, modified counters and the update badge still show.
- Herencia palette in both themes (light broken white, dark warm black), rounder
  corners on the window, rows, controls and footer buttons.
- Compact rows (plain 2.22 font heights instead of 2.5, sliders 2.78 instead of 3.1,
  tighter row spacing) and no repeated "applies now" pill; after-restart, environment
  and note pills remain, as does the default mark.
- Description bar reduced from 5.6 to 3.25 font heights (about two lines); longer
  descriptions still scroll with the mouse wheel over the bar, with the thumb showing
  there is more. Expanding on demand is phase 2/3 work.
- HDR sliders hidden while HDR is off.
- Open/close about 200 ms, tab cross-fade/slide about 220 ms, underline and row focus
  easing unchanged in spirit: input is never gated on an animation finishing.

### Phase 2 - Quick page: favourites and recents

- A short landing page: pinned favourites (frame generation, MV correction, FPS limit,
  grass, draw distance, FOV, volume, F9 recorder by default), automatic recents, and a
  summary of changes waiting for a restart with a restart action.
- X pins/unpins a row; the menu opens on Quick with focus on the last touched row.
- Description expands on demand (hold Y) instead of reserving height.

### Phase 3 - six sections and subpages

- Quick, Image, Game, Controls, Content, System replace the ten tabs. Image splits into
  Output / Performance / World / Effects / Colour / HDR / Capture subpages with a
  one-line summary each; Controls gets a real "Rebind buttons" subpage; Mods, Cheats
  and Amiibo move under Content; Advanced becomes Diagnostics inside System.
- B returns one level before it closes; ZL/ZR jump between groups on long pages.
- Modified counters computed for every page, not only pages already drawn.

### Phase 4 - global search and presets

- Search across every section by label, description and cfg key (`fg_mvprev`, `grass`,
  `framegen`), showing the route ("Image > Performance > MV correction") and jumping
  to the row. Y opens it with the gamepad (on-screen keyboard or frequent terms).
- Image/performance presets for the Legion class of hardware (balanced, performance,
  quality, custom) that list exactly what they change before applying, and never touch
  mods, controls or language.

## What not to do

- No fourth visual style; no icon-per-row decoration; no console-style giant cards.
- No hiding Advanced until it cannot be found; no preset that changes settings silently.
- No moving graphics options into the guest menu as a substitute for fixing the overlay.
- No animation that delays or swallows input, at any refresh rate.
