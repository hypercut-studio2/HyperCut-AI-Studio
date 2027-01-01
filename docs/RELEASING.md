# Making a release

Everything here works on your own computer. No step uploads anything.

## One list decides

`packaging/inventory.py` names the files that may be shared. Everything else is private: videos, songs, fonts, models, projects, keys, notes and whatever is added later. `.gitignore`, the archives and the inspection all follow that list.

A listed file is still refused when its name looks like a credential, project, model, font or medium, when it is larger than 1 MB, when it is not plain text, or when it is a link to another place.

```powershell
.\.venv\Scripts\python.exe packaging\inventory.py              # what would be shared, and what is left out
.\.venv\Scripts\python.exe packaging\inventory.py --gitignore  # after changing the list
.\.venv\Scripts\python.exe packaging\licences.py --write       # after changing requirements
.\.venv\Scripts\python.exe packaging\inspect_release.py        # must say PASSED
```

`inspect_release.py` also takes a folder or a ZIP. It looks for unexpected and private files, disguised and oversized files, links, unsafe archive members, credentials, personal details, models, fonts, missing licences, missing parts and paths that lead nowhere. It names the file and line of a suspected credential and never prints the value. `--max-kb` changes the size limit.

It finds known patterns. Read the list of files yourself before you publish.

## Steps

1. Set `VERSION` in `dsl/schema.py`. An existing release is never overwritten.
2. Run all tests: `python packaging/run_tests.py`.
3. `python packaging/build.py --repository` writes a clean folder.
4. `python packaging/build.py` writes the source archive.
5. On Windows, `powershell -File packaging/windows.ps1` freezes the program, then `python packaging/build.py --windows` packs it and `python packaging/verify.py` starts and tests the packed copy.
6. `powershell -File packaging/android.ps1` builds the Android companion if the Android tools are installed.
7. `python packaging/build.py --manifest` writes checksums.

Results are in `releases/VERSION/`.

## Before the first publication

- Choose a licence and add the LICENSE file. Without one, nobody may use, change or share the code.
- Read [THIRD_PARTY.md](../THIRD_PARTY.md). The Windows archive contains FFmpeg and other native libraries with their own terms.
- Sign the programs, or say that they are unsigned.
