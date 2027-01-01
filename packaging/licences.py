"""List the licence of every installed package that HyperCut needs. Works offline.

    python packaging/licences.py           compare the saved list with this environment
    python packaging/licences.py --write   write packaging/licences.json and THIRD_PARTY.md

The facts come from the metadata that each package ships. This is an inventory, not legal
advice. Native libraries inside a package can carry further licences.
"""

import importlib.metadata as meta
import json, re, sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SAVED = BASE / "packaging/licences.json"

# Looked up by hand where a package states its licence in words, or bundles more than its own.
STATED = {
    "opencv-python-headless": "Apache-2.0",
    "freetype-py": "BSD-3-Clause",
    "rlottie-python": "LGPL-2.1",
    "python-bidi": "LGPL-3.0-or-later",
    "pyinstaller": "GPL-2.0-or-later with an exception for the programs it builds",
}
NOTES = {
    "av": "Its wheel bundles FFmpeg libraries under the LGPL and further codec licences.",
    "imageio-ffmpeg": "Downloads or bundles an FFmpeg program. Builds with x264 or x265 are GPL.",
    "opencv-python-headless": "Bundles FFmpeg libraries. See LICENSE-3RD-PARTY.txt in the package.",
    "rlottie-python": "Copyleft for changes to the library itself. Keep it replaceable.",
    "python-bidi": "Copyleft for changes to the library itself. Keep it replaceable.",
    "pyinstaller": "Build tool. Its exception allows any licence for the finished program.",
    "faster-whisper": "The code is MIT. Whisper model weights have their own notice.",
}
OTHER = [
    ("Whisper tiny weights", "MIT", "Speech recognition. Downloaded by packaging/models.py, bundled in the Windows build"),
    ("U²-Net small weights", "Apache-2.0", "Foreground cutout. Downloaded by packaging/models.py, bundled in the Windows build"),
    ("RIFE 4.9 weights", "MIT", "Frame interpolation. Downloaded by packaging/models.py, bundled in the Windows build"),
    ("YOLOX weights", "Apache-2.0", "Object detection. Downloaded by packaging/models.py, bundled in the Windows build"),
    ("SigLIP 2 base weights", "Apache-2.0", "Finding shots by description. Optional download, never bundled"),
    ("FFmpeg program", "LGPL or GPL, by build", "Encoding. From the system, or the one inside imageio-ffmpeg"),
]
SHORT = [
    (r"apache", "Apache-2.0"),
    (r"\bmit\b", "MIT"),
    (r"lesser general public|lgpl", "LGPL"),
    (r"general public|\bgpl", "GPL"),
    (r"bsd", "BSD"),
    (r"mozilla|mpl", "MPL-2.0"),
    (r"\bisc\b", "ISC"),
    (r"python software foundation|psf", "PSF-2.0"),
    (r"historical permission|hpnd", "HPND"),
]


def plain(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def pinned(line):
    """(name, version) of one requirements line. The version is None unless it is exact."""
    line = line.split("#")[0].split(";")[0].strip()
    if not line or line.startswith("-"):
        return None, None
    m = re.match(r"([A-Za-z0-9._-]+)(?:\[[^]]*\])?\s*(?:==\s*([\w.!+-]+))?", line)
    return m[1], m[2]


def licence(dist):
    """A short name for the licence, from the most to the least exact statement."""
    d = dist.metadata
    if plain(d["Name"]) in STATED:
        return STATED[plain(d["Name"])]
    if d.get("License-Expression"):
        return d["License-Expression"]
    marks = [c.split("::")[-1].strip() for c in d.get_all("Classifier") or [] if c.startswith("License ::")]
    said = [d.get("License") or "", *marks]
    for text in said:
        if 0 < len(text) <= 40 and "\n" not in text and "OSI Approved" not in text and text.lower() != "unknown":
            return text.removesuffix(" License")
    for text in said:
        for pattern, name in SHORT:
            if re.search(pattern, text[:400], re.I):
                return name
    return ""


def texts(dist):
    return sorted(
        {f.name for f in dist.files or [] if ".dist-info" in str(f) and re.match(r"(?i)(licen[cs]e|copying|notice|authors)", f.name)}
    )


def needed(file):
    """Pinned packages of one file and everything they need, by plain name."""
    from packaging.requirements import Requirement

    found, queue = {}, []
    for line in (BASE / file).read_text(encoding="utf8").splitlines():
        if line.strip().startswith("-r"):
            continue
        name, _ = pinned(line)
        if name:
            queue.append((name, True))
    while queue:
        name, direct = queue.pop(0)
        key = plain(name)
        if key in found:
            found[key] = found[key] or direct
            continue
        try:
            dist = meta.distribution(name)
        except meta.PackageNotFoundError:
            if direct:
                raise SystemExit(f"{name} is not installed in this environment") from None
            continue
        found[key] = direct
        for text in dist.requires or []:
            need = Requirement(text)
            if need.marker is None or need.marker.evaluate({"extra": ""}):
                queue.append((need.name, False))
    return found


def survey():
    """Facts about every package, first those that a user's installation needs."""
    use, dev = needed("requirements.txt"), needed("requirements-dev.txt")
    rows = []
    for key in sorted({*use, *dev}):
        dist = meta.distribution(key)
        rows.append(
            dict(
                name=dist.metadata["Name"],
                version=dist.version,
                licence=licence(dist),
                direct=use.get(key, False) or dev.get(key, False),
                bundled=key in use,
                texts=texts(dist),
                **({"note": NOTES[key]} if key in NOTES else {}),
            )
        )
    return dict(python=".".join(map(str, sys.version_info[:2])), packages=rows)


def document(data):
    head = """# Third-party software

HyperCut uses the packages below. They are not part of this repository. `pip` installs them, and the Windows archive bundles them with their licence texts under `notices/`.

This list was read from the metadata of the installed packages by `python packaging/licences.py --write`. It is an inventory, not legal advice. Review the licences, and those of the codecs, before you distribute a build.

HyperCut itself has no licence yet. See [README](README.md#licence).

"""
    rows = data["packages"]
    out = [head, "## Needed to run\n", "| Package | Version | Licence | Note |", "|---|---|---|---|"]
    for want, title in ((True, None), (False, "\n## Needed only to test or build\n")):
        if title:
            out += [title, "| Package | Version | Licence | Note |", "|---|---|---|---|"]
        for d in rows:
            if d["bundled"] == want:
                name = f"**{d['name']}**" if d["direct"] else d["name"]
                out.append(f"| {name} | {d['version']} | {d['licence'] or 'unknown'} | {d.get('note', '')} |")
    out += ["\nNames in bold are named in the requirements files. The others are needed by them.\n"]
    out += ["## Models and programs\n", "| Item | Licence | Use |", "|---|---|---|"]
    out += [f"| {a} | {b} | {c} |" for a, b, c in OTHER]
    out += ["\nFonts are never bundled. HyperCut reads the fonts that are installed on the computer or in the folder you choose.\n"]
    return "\n".join(out).replace("\n\n\n", "\n\n")


def main(args):
    data = survey()
    unknown = [d["name"] for d in data["packages"] if not d["licence"]]
    if "--write" in args:
        SAVED.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf8", newline="\n")
        (BASE / "THIRD_PARTY.md").write_text(document(data), encoding="utf8", newline="\n")
        print(f"{len(data['packages'])} packages written")
    elif not SAVED.is_file() or json.loads(SAVED.read_text(encoding="utf8")) != data:
        print("packaging/licences.json is out of date. Run python packaging/licences.py --write")
        return 1
    if unknown:
        print("Unknown licence: " + ", ".join(unknown))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
