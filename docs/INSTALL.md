# Installation

HyperCut runs on your own computer. Editing, rendering and checking need no account and no internet connection after the first setup.

## Windows, ready to run

1. Extract the whole `windows-x64` archive to a folder you can write to.
2. Run `.\start.bat`. The first start can take half a minute.
3. Open http://127.0.0.1:8765 in Edge or Chrome.

Python is not needed. The program is not signed, so Windows may ask before the first start.

## From source on Windows

Install 64-bit [Python 3.12](https://www.python.org/downloads/), then run `.\start.bat` in this folder. It creates `.venv`, installs `requirements.txt` once and starts the program. Later starts work offline.

## From source on Linux or macOS

Install Python 3.12 with venv, FreeType, and a plain font such as DejaVu Sans or Arial. FFmpeg from the system is recommended. Then run `sh start.sh`. This path is written for both systems, but has not been run on them by the maintainers.

## Docker

```sh
docker build -t hypercut .
export HC_TOKEN=$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')
echo "$HC_TOKEN"
docker run --rm -p 127.0.0.1:8765:8765 -e HC_TOKEN -v hypercut-data:/data hypercut
```

The image has not been built by the maintainers either.

## Optional models

`python packaging/models.py` downloads the models for offline speech recognition, cutouts, frame interpolation and object detection. `python packaging/models.py --search` adds the 412 MB model for finding shots by description. The Windows archive already contains the first group. [Details and licences](MODELS.md).

## Phone and tablet

Start with `.\start.bat mobile` or `sh start.sh mobile` and open the printed address on a device in the same private network. Enter the printed token. The computer does the work. [More about connections](AI_QUICK_CONNECT.md).

## Settings

Environment variables change the workspace folder, ports and limits. [settings.env.example](../examples/settings.env.example) lists them all.

## If something does not start

| What you see | What to do |
|---|---|
| Address already in use | `$env:HC_PORT='8875'`, start again and open that port |
| No suitable Python runtime | Install Python 3.12, or use the Windows archive |
| Enter the HyperCut token | You started in mobile mode or set HC_TOKEN. Use the printed token |
| project.hcut is unreadable | Send `PROJECT recover`. It loads the newest of up to 12 recovery copies |
| No font can draw a character | Copy a font for that script into the workspace folder `fonts/` |

## Removing it

Close the program and delete the folder. Everything it wrote is inside, unless you set `HC_HOME` to another place.
