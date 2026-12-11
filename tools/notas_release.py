"""Generate a fork Release card (body) with no fixed template.

    python tools/notas_release.py --rama dev --tag dev-2026-12-11-0900 \
        --commit <sha> --assets build/release --salida build/release/notas-release.md

The Setup workflow calls this right before publishing (softprops with
``body_path``). Everything on the card comes from THIS run:
the branch, the built commit, the PRs merged since the previous Release
of the same branch, and the files that actually landed in the assets
folder, with their sizes. No text copied from one release to the next: the
old template said "main branch, 0.5.1 base" on dev releases built on
rc2, and GitHub's "What's Changed" always repeated PRs #1-#4 because
tags were created pointing at main (the workflow now pins
``target_commitish`` to the built commit, like usb_monitor's versioned
tags, and this card replaces ``generate_release_notes``).

The previous Release is the newest ``<branch>-YYYY-MM-DD-HHMM`` tag
already in the clone (the workflow fetches full history). If that tag
points at an ancestor of the commit, changes are the exact first-parent
range ``previous..commit``: merged PRs and direct commits. If it is not
an ancestor -- the old tags pointed at main -- the tag's stamp date is
the cutoff, which is when that Release was published.

"""

import argparse
import os
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

# What each known asset is for; anything else is listed without a description.
USO_ASSET = {
    "TotK-Setup-main-windows.zip": "zip completo, para instalar desde cero",
    "TotK-Setup-codigo.zip": "componente de autoactualización: código",
    "TotK-Setup-compilador.zip": "componente de autoactualización: compilador",
    "TotK-Setup-python.zip": "componente de autoactualización: Python",
    "manifiesto.json": "manifiesto de la autoactualización (hashes y tamaños)",
}

MERGE_PR = re.compile(r"^Merge pull request #(\d+) from (\S+)$")
SELLO = re.compile(r"-(\d{4}-\d{2}-\d{2})-(\d{2})(\d{2})$")


def git(*args):
    """Run git and return its output; on failure, empty (the card degrades, never dies)."""
    r = subprocess.run(["git", *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def es_ancestro(ref, commit):
    return subprocess.run(
        ["git", "merge-base", "--is-ancestor", ref, commit],
        capture_output=True,
    ).returncode == 0


def etiqueta_anterior(rama, tag_actual, commit):
    """Previous <branch>-<stamp> tag: newest ancestor of the commit if any.

    Ancestor tags give the exact change range. Only when none is an
    ancestor (the old tags that pointed at main) does the newest stamp
    win, as a date cutoff.
    """
    candidatas = []
    for t in git("tag", "--list", f"{rama}-*").splitlines():
        t = t.strip()
        if t and t != tag_actual and SELLO.search(t):
            candidatas.append(t)
    # The YYYY-MM-DD-HHMM stamp sorts the same as text and as a date.
    candidatas.sort(reverse=True)
    for t in candidatas:
        if es_ancestro(t, commit):
            return t
    return candidatas[0] if candidatas else None


def cambios(rama, tag, commit):
    """(previous_tag, [(kind, text)], note) with the first-parent changes."""
    anterior = etiqueta_anterior(rama, tag, commit)
    if anterior and es_ancestro(anterior, commit):
        rango = [f"{anterior}..{commit}"]
        nota = None
    elif anterior:
        # Old tag pointing at another branch: the cutoff is its stamp date
        # (Cuba time, as the workflow stamps it).
        m = SELLO.search(anterior)
        corte = datetime.strptime(
            f"{m.group(1)} {m.group(2)}:{m.group(3)}", "%Y-%m-%d %H:%M"
        ).replace(tzinfo=timezone(timedelta(hours=-4)))
        rango = [f"--since={corte.isoformat()}", commit]
        nota = None
    else:
        rango = ["-15", commit]
        nota = "Primera Release de esta rama: se listan los cambios recientes."
    salida = git("log", "--first-parent", "--format=%H%x1f%s%x1f%b%x1e", *rango)
    entradas = []
    for bloque in salida.split("\x1e"):
        bloque = bloque.strip("\n")
        if not bloque.strip():
            continue
        sha, asunto, cuerpo = (bloque.split("\x1f", 2) + ["", ""])[:3]
        m = MERGE_PR.match(asunto.strip())
        if m:
            # The PR title is the first line of the merge body.
            titulo = next((l.strip() for l in cuerpo.splitlines() if l.strip()), m.group(2))
            entradas.append(("pr", f"{titulo} (#{m.group(1)})"))
        else:
            entradas.append(("commit", f"{asunto.strip()} (`{sha[:7]}`)"))
    return anterior, entradas, nota


def mib(n):
    return f"{n / 1048576:.1f} MiB" if n >= 1048576 else f"{n / 1024:.0f} KiB"


def tarjeta(rama, tag, commit, repo, assets_dir, excluir=""):
    anterior, entradas, nota = cambios(rama, tag, commit)
    corto = commit[:7]
    lineas = [
        f"Paquete **TotK-Setup** compilado desde la rama **{rama}**, "
        f"commit [`{corto}`](https://github.com/{repo}/commit/{commit}).",
        "",
        "## Cambios"
        + (f" desde [{anterior}](https://github.com/{repo}/releases/tag/{anterior})" if anterior else ""),
        "",
    ]
    if nota:
        lineas += [nota, ""]
    prs = [t for tipo, t in entradas if tipo == "pr"]
    directos = [t for tipo, t in entradas if tipo == "commit"]
    if prs:
        lineas += [f"- {t}" for t in prs]
    if directos:
        if prs:
            lineas += ["", "Commits directos:", ""]
        lineas += [f"- {t}" for t in directos]
    if not entradas:
        lineas.append("- Sin cambios de código desde la Release anterior (misma punta de rama).")
    if anterior:
        lineas += [
            "",
            f"**Comparación completa**: https://github.com/{repo}/compare/{anterior}...{tag}",
        ]
    lineas += [
        "",
        "## Instalación y actualización",
        "",
        "- **Actualizar**: desde el propio lanzador; descarga solo los componentes que "
        "cambiaron y conserva tus partidas, tu `totk.ini` y tus mods.",
        "- **Instalar desde cero**: descarga el zip completo, descomprímelo y sigue el "
        "instalador con tu propia copia del juego; el ejecutable se compila en tu PC "
        "durante la instalación.",
        "",
        "## Archivos",
        "",
        "| Archivo | Tamaño | Para qué |",
        "| --- | ---: | --- |",
    ]
    assets = sorted(
        (p for p in Path(assets_dir).iterdir() if p.is_file() and p.name != excluir),
        key=lambda p: (p.name != "TotK-Setup-main-windows.zip", p.name),
    ) if Path(assets_dir).is_dir() else []
    for p in assets:
        lineas.append(f"| `{p.name}` | {mib(p.stat().st_size)} | {USO_ASSET.get(p.name, '')} |")
    if not assets:
        lineas.append("| (sin archivos en la carpeta de assets) | | |")
    return "\n".join(lineas) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Generate a fork Release card.")
    ap.add_argument("--rama", default=os.environ.get("GITHUB_REF_NAME", ""),
                    help="built branch (default: $GITHUB_REF_NAME or current branch)")
    ap.add_argument("--tag", required=True, help="tag being published")
    ap.add_argument("--commit", default=os.environ.get("GITHUB_SHA", "HEAD"),
                    help="built commit (default: $GITHUB_SHA or HEAD)")
    ap.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "Gothan15/totk-pc-recomp"),
                    help="owner/repo for links")
    ap.add_argument("--assets", default="build/release",
                    help="folder with the files attached to the Release")
    ap.add_argument("--salida", default="build/release/notas-release.md",
                    help="where to write the card (Markdown)")
    args = ap.parse_args()
    rama = args.rama or git("rev-parse", "--abbrev-ref", "HEAD")
    commit = git("rev-parse", args.commit) or args.commit
    texto = tarjeta(rama, args.tag, commit, args.repo, args.assets,
                    excluir=Path(args.salida).name)
    salida = Path(args.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(texto, encoding="utf-8")
    print(f"{salida}: card for {args.tag} ({rama} @ {commit[:7]})")


if __name__ == "__main__":
    main()
