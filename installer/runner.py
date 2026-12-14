"""Which steps run, in what order, and the bookkeeping around them: fresh install, resume and update are one rule.

Each step has a key: a fingerprint of everything its output depends on, computed before anything runs (a step's key
includes the keys of the steps it reads from, so a change upstream reaches every step below it). A step is skipped
when totk-install.json records it with the same key and its output still matches the record (Step.current, cheap).
Otherwise it runs. A transient step (its output lives in the temp folder and only the next step reads it) runs only
when the next step runs. `always` steps (check, cleanup) run every time.

Update mode is the same rule with a newer release: the extraction's key depends only on the expected hashes, so a
release that changes the lifter or the runtime keeps romfs/ and exefs/ and rebuilds from lift on. Before keeping the
output of a step recorded by another release (or with --verify), or whose cheap check could not confirm it
(Step.unconfirmed: a RomFS copied to another file system with another timestamp), the check step calls Step.verify
(expensive: the full RomFS hash); a mismatch makes the step run again.

A failed or cancelled run leaves the finished steps recorded; the next run starts at the first step that is not.
It also leaves a journal of itself in the state ("run", installer/state.py): the release it was updating to and
the step it stopped in. The recorded "release" only moves when a run finishes whole, so a half-updated folder is
never counted as installed. The next run on a folder with a journal knows the last one was interrupted -- cancelled,
failed or killed, it makes no difference -- and does not trust the cheap checks: every kept step's output is
verified in full (verify_kept, as with --verify) and a step whose output was left half written or corrupted runs
again from zero, while the steps that check out keep their progress.
"""
import datetime
import traceback

from . import state as statefile


class InstallError(Exception):
    """A failure with a message id (installer/text/en.json) and its parameters."""

    def __init__(self, id, **params):
        super().__init__(id)
        self.id, self.params = id, params


class Step:
    id = ''
    transient = False
    always = False

    def key(self, ctx):
        """Fingerprint of the step's inputs; may read ctx.keys of earlier steps."""
        return ''

    def current(self, ctx, record):
        """True when the recorded output is still in place (cheap checks only)."""
        return True

    def unconfirmed(self, ctx, record):
        """True when current() kept the output but a cheap check differed in a way a copy explains (a timestamp):
        the check step then confirms it with verify()."""
        return False

    def verify(self, ctx, record):
        """True when the recorded output passes the full check (hashes); called before keeping another release's
        output, or output that unconfirmed() could not confirm."""
        return True

    def run(self, ctx):
        """Do the work. Returns fields to record with the step."""
        return {}

    def settle(self, ctx):
        """After the step ran or was skipped: a step whose output the later steps run from (the build kit) points the
        context at it."""


class Context:
    def __init__(self, layout, dest, temp, reporter, options, state=None, verify=False):
        self.layout, self.dest, self.temp, self.reporter, self.options = layout, dest, temp, reporter, options
        self.state = state or statefile.empty(layout.release)
        self.had_state = state is not None
        # A journal in the loaded state is an interrupted install or update of this folder (state.py): the
        # progress is kept, but nothing kept is trusted on its cheap check alone.
        self.interrupted = self.state.get('run') if state else None
        self.verify = verify or bool(self.interrupted)
        self.mode = 'install' if state is None else 'resume' if state.get('release') == layout.release else 'update'
        self.keys, self.runs, self.reasons, self.steps, self.forced = {}, {}, {}, [], set()
        self.ran_steps = []      # steps that ran (not skipped) in this run, for the log summary
        self.recovered = None    # set by the CLI when the state was rebuilt over a recognised install

    def record(self, step_id):
        return self.state['steps'].get(step_id)

    def will_run(self, step_id):
        return self.runs.get(step_id, False)

    def save(self):
        self.dest.mkdir(parents=True, exist_ok=True)
        statefile.save(self.dest, self.state)

    def plan(self, forced=()):
        """Fill keys (once), runs and reasons. forced: step ids that must run."""
        if not self.keys:
            for s in self.steps:
                self.keys[s.id] = s.key(self)
        for s in self.steps:
            rec = self.record(s.id)
            # The reason is for the log: why this step runs again (or is kept) is the first thing a
            # half-updated folder's log has to answer.
            if s.always:
                self.runs[s.id], self.reasons[s.id] = True, 'always'
            elif s.id in forced:
                self.runs[s.id], self.reasons[s.id] = True, 'forced'
            elif not rec:
                self.runs[s.id], self.reasons[s.id] = True, 'no_record'
            elif rec.get('key') != self.keys[s.id]:
                self.runs[s.id], self.reasons[s.id] = True, 'key_changed'
            elif not s.current(self, rec):
                self.runs[s.id], self.reasons[s.id] = True, 'output_changed'
            else:
                self.runs[s.id], self.reasons[s.id] = False, 'current'
        for i in range(len(self.steps) - 2, -1, -1):
            s, after = self.steps[i], self.steps[i + 1]
            if s.transient and self.runs[s.id] and not self.runs[after.id]:
                self.runs[s.id], self.reasons[s.id] = False, 'not_needed'
        self.forced = set(forced)

    def verify_kept(self, progress_step):
        """Full check of every kept step output that another release recorded, or that its cheap check could not
        confirm (or of all with --verify). A step that fails it is planned to run. Returns the ids that failed."""
        failed = []
        for s in self.steps:
            rec = self.record(s.id)
            if self.runs[s.id] or self.reasons[s.id] != 'current' or s.always:
                continue
            if not (self.verify or rec.get('release') != self.layout.release or s.unconfirmed(self, rec)):
                continue
            self.reporter.log(f'verify: {s.id} (kept output, recorded by {rec.get("release") or "?"})')
            if not s.verify(self, rec):
                self.reporter.log(f'verify: {s.id} does not check out; it runs again from zero')
                failed.append(s.id)
            else:
                self.reporter.log(f'verify: {s.id} ok')
        if failed:
            for f in failed:
                self.reporter.warning('state.output_changed', step=f)
            self.plan(self.forced | set(failed))
        return failed


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def run_steps(steps, ctx):
    """Run the plan. Returns 'ok', 'failed' or 'cancelled'; events and the log say why.

    The journal ("run" in the state) is written before each step that runs and cleared only when every step is
    done, together with the recorded release moving to this setup's. A cancel, a failure or a kill therefore
    leaves the folder marked as half updated, with the finished steps kept, and the next run recovers from it
    instead of counting the folder as installed."""
    rep = ctx.reporter
    ctx.steps = steps
    current = None
    previous_release = ctx.state.get('release')
    journal = {'release': ctx.layout.release, 'mode': ctx.mode, 'started': now_utc(), 'step': None,
               'finished_steps': []}
    if ctx.interrupted:
        was = ctx.interrupted
        rep.log(f'recovery: the last run on this folder was interrupted '
                f'(mode {was.get("mode") or "?"}, updating to {was.get("release") or "?"}, '
                f'stopped in step {was.get("step") or "?"}, result {was.get("result") or "never written"}); '
                f'finished steps are kept and every kept output is verified in full')
        rep.warning('state.interrupted', step=was.get('step') or '?')
    if ctx.recovered:
        rep.log(f'recovery: {ctx.recovered}')
    rep.log(f'run: mode {ctx.mode}, recorded release {previous_release or "none"} -> {ctx.layout.release}, '
            f'dest {ctx.dest}, temp {ctx.temp}, full verification {"on" if ctx.verify else "off"}')
    try:
        ctx.plan()
        rep.emit('plan', run=[s.id for s in steps if ctx.runs[s.id]],
                 skip={s.id: ctx.reasons[s.id] for s in steps if not ctx.runs[s.id]})
        for s in steps:
            rep.log(f'plan: {s.id} {"runs" if ctx.runs[s.id] else "skipped"} ({ctx.reasons[s.id]})')
        ctx.state['run'] = journal
        for s in steps:
            if not ctx.runs[s.id]:
                rep.step(s.id, 'skipped', reason=ctx.reasons[s.id])
                s.settle(ctx)
                continue
            current = s.id
            journal['step'] = s.id
            # The journal goes to disk before the step touches the folder, so even a kill in the step is
            # detected next time. A fresh install writes nothing before the check step has passed (its first
            # save is after it, below): a failed check on a new folder still leaves the folder untouched.
            if ctx.had_state or journal['finished_steps']:
                ctx.save()
            rep.step(s.id, 'started')
            t0 = rep.elapsed()
            fields = s.run(ctx) or {}
            seconds = round(rep.elapsed() - t0, 1)
            ctx.ran_steps.append(s.id)
            if not s.always:
                ctx.state['steps'][s.id] = {'key': ctx.keys[s.id], 'release': ctx.layout.release,
                                            'finished': now_utc(), 'seconds': seconds, **fields}
            journal['step'] = None
            journal['finished_steps'].append(s.id)
            ctx.save()   # the first save, after the check, creates the install folder
            rep.step(s.id, 'done', seconds=seconds)
            current = None
            s.settle(ctx)
        # Only now is the folder installed at this release: the journal goes and the recorded release moves,
        # in the same atomic state write.
        ctx.state.pop('run', None)
        ctx.state['release'] = ctx.layout.release
        ctx.save()
        rep.log(f'run: ok in {rep.elapsed():.1f} s; ran {", ".join(ctx.ran_steps) or "nothing"}, '
                f'recorded release {previous_release or "none"} -> {ctx.layout.release}')
        return 'ok'
    except InstallError as e:
        rep.error(e.id, e.params, step=current)
        _leave_journal(ctx, journal, 'failed', current)
        return 'failed'
    except statefile.StateError as e:
        rep.error(e.id, {'path': str(e.path)}, step=current)
        _leave_journal(ctx, journal, 'failed', current)
        return 'failed'
    except KeyboardInterrupt:
        rep.log(f'cancelled during {current}')
        _leave_journal(ctx, journal, 'cancelled', current)
        return 'cancelled'
    except Exception as e:
        rep.log(traceback.format_exc())
        rep.error('internal', {'exception': type(e).__name__, 'detail': str(e)}, step=current)
        _leave_journal(ctx, journal, 'failed', current)
        return 'failed'


def _leave_journal(ctx, journal, result, current):
    """Mark the journal with how the run ended and save it, when the folder already holds a state to mark.
    Best effort: the journal was already saved before the step ran, so a save that fails here (the disk went
    away with the failure) still leaves the interruption detectable. A fresh install whose check failed has
    written nothing and keeps writing nothing."""
    journal['result'], journal['step'], journal['ended'] = result, current, now_utc()
    ctx.state['run'] = journal
    ctx.reporter.log(f'run: {result} during {current or "no step"} after {ctx.reporter.elapsed():.1f} s; '
                     f'finished steps kept ({", ".join(journal["finished_steps"]) or "none"}), '
                     f'recorded release stays {ctx.state.get("release") or "none"}; '
                     f'the next setup on this folder continues from here')
    if ctx.had_state or journal['finished_steps']:
        try:
            ctx.save()
        except OSError as e:
            ctx.reporter.log(f'run: the journal could not be saved ({e}); the one from before the step stands')
