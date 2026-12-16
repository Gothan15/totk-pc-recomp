"""The release channels: the one definition every updater reads.

A channel is a release branch. main publishes as the stable Latest; every other channel
publishes as a GitHub prerelease. A release tag is '<channel>-YYYY-MM-DD-HHMM', so the tag
prefix proves the channel and channels never cross (installer/selfupdate.py,
installer/updates.py). tools/make_partes.py stamps the channel into manifiesto.json from
this same tuple, so adding a branch is one edit here and nowhere else.
"""
import re

CHANNELS = ('rerun2', 'rerun', 'dev', 'main')   # every release branch, newest fork branch first
STABLE = 'main'                                  # the only channel that publishes a full release
PRERELEASE_CHANNELS = tuple(c for c in CHANNELS if c != STABLE)

# A fork release tag: the channel, then the date and time it was cut. The alternation is
# CHANNELS in order, so a channel that prefixes another (rerun2 before rerun) matches whole.
TAG = re.compile(r'(' + '|'.join(map(re.escape, CHANNELS)) + r')-(\d{4})-(\d{2})-(\d{2})-(\d{4})')


def parse_tag(tag):
    """A fork release tag as (channel, comparable date tuple), else None."""
    m = TAG.fullmatch(tag or '')
    return (m.group(1), tuple(int(g) for g in m.groups()[1:])) if m else None
