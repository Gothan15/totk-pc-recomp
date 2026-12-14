"""The natural AO composite and the adaptive XeGTAO quality keep their shape.

    python tests/ao_adaptive_natural_check.py

The composite (runtime/shaders/contact_shadow.comp) is calibrated so mid-distance ground is not washed
grey and the fog already in the scene colour is not darkened with it: one distance fade, full to 45 m,
easing to a 20% floor at 160 m, holding to 240 m and out by the 360 m domain end (no ring at the grass
edge or the domain edge), a 0.40 visibility floor however strong the setting, the ambient-only share and
the fake multi-bounce lift. This reads those constants back out of the shader and evaluates the fade, so
an edit that moves one fails here instead of in a screenshot.

The adaptive quality (runtime/vk_contact.c, TOTK_AO_ADAPTIVE) is off by default and, when on, steps the
preset down and up across a wide frame-time band with a dwell between steps; the thresholds and the
default are checked the same way. No game files, no build.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def smoothstep(a, b, x):
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3.0 - 2.0 * t)


def main():
    shader = (ROOT / 'runtime/shaders/contact_shadow.comp').read_text(encoding='utf-8')
    contact = (ROOT / 'runtime/vk_contact.c').read_text(encoding='utf-8')
    cfg = (ROOT / 'runtime/cfg.c').read_text(encoding='utf-8')
    problems = []

    fade = re.search(r'fade = mix\(([\d.]+), 1\.0, 1\.0 - smoothstep\(([\d.]+), ([\d.]+), z\)\);', shader)
    taper = re.search(r'return fade \* \(1\.0 - smoothstep\(([\d.]+), AO_FAR, z\)\);', shader)
    domain = re.search(r'const float AO_FAR = ([\d.]+);', shader)
    cap = re.search(r'ao_distance_fade\(z\) \* pc\.env\.x, 0\.0, ([\d.]+)\)', shader)
    if not (fade and taper and domain and cap):
        problems.append('contact_shadow.comp: the natural AO fade/floor constants were not found')
    else:
        floor, near, far = (float(fade.group(i)) for i in (1, 2, 3))
        hold, end, capv = float(taper.group(1)), float(domain.group(1)), float(cap.group(1))
        if (floor, near, far, hold, end) != (0.20, 45.0, 160.0, 240.0, 360.0):
            problems.append(f'contact_shadow.comp: fade is floor {floor} over {near}-{far} m, hold {hold}, '
                            f'domain {end}; the calibrated shape is 0.20 over 45-160 m, hold 240, domain 360')
        if capv != 0.60:
            problems.append(f'contact_shadow.comp: darkening cap {capv}, so the visibility floor is '
                            f'{1.0 - capv:.2f}, not 0.40')

        def fade_at(z):
            return (floor + (1.0 - floor) * (1.0 - smoothstep(near, far, z))) * (1.0 - smoothstep(hold, end, z))

        for z, want in ((0.0, 1.0), (45.0, 1.0), (160.0, 0.20), (240.0, 0.20), (360.0, 0.0), (500.0, 0.0)):
            if abs(fade_at(z) - want) > 1e-9:
                problems.append(f'contact_shadow.comp: fade at {z:.0f} m is {fade_at(z):.3f}, want {want}')
        steps = [fade_at(z) for z in range(0, 501, 5)]
        if any(b > a + 1e-9 for a, b in zip(steps, steps[1:])):
            problems.append('contact_shadow.comp: the distance fade is not monotonic (a ring would show)')
    for needle, what in (('float ambient_share(', 'the ambient-only share'),
                         ('vec3 ao_bounce(', 'the fake multi-bounce lift')):
        if needle not in shader:
            problems.append(f'contact_shadow.comp: {what} is gone')

    if '{"AO_ADAPTIVE", "0", "0|1", LIVE}' not in cfg:
        problems.append('runtime/cfg.c: AO_ADAPTIVE is not a live setting defaulting to 0 (off)')
    band = re.search(r'C\.adapt_ema_ms > ([\d.]+)f && C\.adapt_quality > 0 \? -1\s*\n\s*: '
                     r'C\.adapt_ema_ms < ([\d.]+)f', contact)
    if not band:
        problems.append('runtime/vk_contact.c: the adaptive step band was not found')
    elif float(band.group(2)) >= float(band.group(1)):
        problems.append(f'runtime/vk_contact.c: adaptive band {band.group(2)}..{band.group(1)} ms has no '
                        'hysteresis gap')
    if 'adapt_dwell_ns = now + 1500000000ull' not in contact:
        problems.append('runtime/vk_contact.c: the adaptive dwell between steps is gone')

    for problem in problems:
        print(problem)
    print(f'ao_adaptive_natural_check: {len(problems)} problems')
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
