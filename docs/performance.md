# Performance pull requests

What a pull request that makes the game faster has to show, and why. CONTRIBUTING.md, "Pull requests", lists the steps; this page gives the reasons and the rules for reading the numbers. Reviewers apply the same rules ([pr-review-kit/02-performance.md](pr-review-kit/02-performance.md)).

## Safety comes first

A speedup that can corrupt state, lose the device or grow memory with session length is not accepted, whatever it measures. For every change say what can go wrong and what you ran to rule it out. Changes to replay state tracking, floating-point semantics, barriers or preemption need proof on many scenes before they are considered.

- New caches, queues and pools have a fixed bound or die with the object they describe. Nothing scans something that grows over the session. A 30 to 60 minute run in the world confirms it.
- A change that decides from remembered state ("this did not change, skip it") comes with a check mode: a value of the switch that runs both the old and the new path and compares them. A check mode proves only the paths it executes. List what the `on` path does that `check` skips (allocation, lifetime, caching) and cover those with a run of `on` itself under `TOTK_VK_VALIDATION=1`.
- Run the change on a second machine, ideally a weak one or another GPU vendor, before it is proposed as default. The author's fast PC hides memory latency that a laptop pays in full.

## What the frame waits on

One frame is held by one of several chains, plus fixed waits:

- the **replay**: the render thread turns the game's recorded GPU commands into Vulkan work;
- the **game**: the main thread and the job workers, which share three virtual cores;
- the **GPU**;
- **present and pacing**: the frame limiter, swapchain, fences and the game's own timers.

The frame interval is the longest of them. Only work on the chain that finishes last moves the frame, and when two chains finish within a few tens of microseconds of each other they are tied: cutting one alone moves nothing, because the other chain becomes the longest. The gain of a change on tied chains is the smaller of the cuts on the two chains.

So a frame number alone can hide a real cut: a replay that gets 0.7 ms cheaper shows as "fps unchanged" while the game chain is the limit. It can also hide a real cost: a change that adds 0.3 ms to a chain with slack shows nothing today and costs frames on a machine where that chain is the limit. Report both.

Find the chain that holds the frame with the critical path: `TOTK_CRIT=w<lo>-<hi>`, `TOTK_CRIT_OUT=<path>`, `TOTK_TRACE=perf,sched`, then `python tools/crit_path.py <file>`. It says who finished last, not by how much, so treat its percentage as a candidate, not a verdict. Per-chain thread times in the perf line and a delay-injection switch to measure each chain's slack are being added; until they land, give the replay time from the perf line and the critical-path split next to the interval.

## What the pull request carries

1. **The machine and the build.** CPU, GPU, driver, RAM, resolution, settings, cores in use. Build type: a development `-O1` build, or a PGO release build. Numbers compare only inside one build type; a release build is measurably faster than a development one on the same PC.
2. **The scene.** A scripted route with a save and an input script, in the world (`TOTK_INPUT_RECORD`, [controls.md](controls.md)). State where it acts: a fight, a town, a fly-through. Timed by game seconds, never by frame counts.
3. **A switch.** The change reads a `TOTK_*` variable or `totk.ini` setting through `rt_knob(name, def)` and tests `RT_KNOB_ON(mode)` (`runtime/host.h`), taking the value `ab` so both sides run inside one launch. A change without a switch cannot be compared and waits until it has one.
4. **A counterbalanced pair per switch.** `tools/ab_series.py` runs a warm-up, then one run with the blocks in order A B B A and one in order B A A B, and `tools/ab_summary.py` reads them. One block order alone is biased by the route: heavy stretches fall into the same blocks every run, and the bias reached 0.5 to 1.2 ms on a scene with a 0.1 to 0.3 ms floor. The pair mean cancels it. Without `ab` support, compare whole runs, two or more per side, never one run against one run.
5. **The interval and the own-chain numbers.** Report the frame interval with its spread and, next to it, the replay time and the game-thread time before and after. "Not resolved" is a result; so is a change that shrinks its own chain and leaves the interval alone, which points at a tied chain or a fixed wait and keeps the change worth a second look in a set.
6. **Logs that count.** Each run reached the world (the `world clock starts` line), shows the same scene, and reports `draws skipped` and `one-shot waited` as 0. Shaders are prepared in that build folder, one warm-up run came first, and nothing else heavy ran on the machine. Zero new `perf: slow frame` lines is a hard bar.
7. **The net estimate.** Before the work: the work that disappears per frame minus the work the new path adds. A memo, an index or a cache is a lookup too and costs memory latency; a share of a profile is a ceiling, not the gain.

A pull request that bundles several small cuts shows the whole set against off first, so the gain is visible, then each member switched off alone on top of the set.

## What is rejected

- A gain that rests on one run, one block order, or a frame number from a different day, exe or machine state.
- A speedup with no switch, or one that can only be reached by disabling a feature for a vendor.
- State the change can corrupt, memory that grows with play time, new waits or file access on the game or render threads ([pr-review-kit/02-performance.md](pr-review-kit/02-performance.md), "What the hot path must not do").
- A change that is faster on the author's PC and slower or unverified on weak hardware without saying so.

## Repeatable route bench

One fixed route per kind of scene, run the same way every time, so two builds (or two settings) compare on
the same work instead of on two different afternoons. Three routes cover the usual limits:

1. **meadow** — open grassland: start at the same shrine or tower, run the same straight line across grass
   and trees for about 60 s of world time, camera level, no fighting. This is the grass, far-shadow and AO
   route.
2. **town** — a populated town: start at the same entrance, walk the same loop through the middle for about
   60 s. This is the actor, draw and replay route.
3. **rain** — the meadow route while it is raining (wait or sleep until rain, then start from the same
   point). This is the particle, wet-surface and fog route. The runtime has no host-side weather source, so
   rain is a property of the run the player labels, not a number in the log: the `fx context:` line says
   `weather=unknown` on purpose, and a rain log taken in clear weather is a mislabelled meadow log.

The protocol, every run:

- Same save, same start point, same settings, same build type; shaders already prepared and one warm-up run
  of the route first, discarded. Nothing else heavy on the machine, laptop plugged in.
- `debug_all = 0` for a number that claims to be how fast the game runs. For the breakdown, one extra run
  per route with `debug_all = 1` (or `trace = perf` plus `fx_times = 1`) gives pacing, replay, GPU and the
  per-effect `fx times:`/`fx context:` lines; its fps carries the diagnostics and must not be quoted as the
  game's speed. `tools/perf_bench.py` warns when a log ran with `debug_all` on.
- Two runs per route and side at least; a change is compared route by route, never one run against one run.
- Keep the whole log of each run, named by route and side (`meadow-before.log`, `meadow-after.log`, ...).

Reading them:

```text
python tools/perf_bench.py meadow=logs/meadow-1.log town=logs/town-1.log rain=logs/rain-1.log
python tools/perf_bench.py --baseline meadow-before=logs/meadow-before.log meadow-after=logs/meadow-after.log
```

The table gives drawn fps and the worst period's 1% low (the `frametime:` reports), window fps, pacing share,
replay and render-busy milliseconds, GPU milliseconds and the bound tally (the `perf:` windows), the slow
frame count, and each `fx times:` effect's weighted mean. Under it, the last `fx context:` line of each run
(colour profile and values, auto exposure, god rays, fog, AO, AA, far shadows, water, dark nights) is what
proves two runs ran under the same settings; if the contexts differ, the fps difference is not the change
being tested. A metric a log does not carry prints as `-`. `tools/perf_summary.py` remains the tool for one
log over a frame window; this one is only the comparison across runs.
