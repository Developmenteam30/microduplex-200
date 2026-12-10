# MD-029B.4 Windows compatibility reproduction

Date of this check: 2026-12-10.

Verdict: `BLOCKED_DEPENDENCY_INSTALLATION`

Windows is not macOS. No dataset was generated. No canonical artifact was written. No training or optimizer step occurred.

## Existing environment left in place

| Item | Value |
| --- | --- |
| OS | Windows-11-10.0.26200-SP0 |
| Existing Python | 3.12.10 at `C:\Users\USER\AppData\Local\Programs\Python\Python312\python.exe` |
| Existing virtual environment | `.venv-windows-cpu` with torch 2.11.0+cpu |
| Drive D free space | 83,156,148,224 bytes |

Neither the existing interpreter nor `.venv-windows-cpu` was modified.

## Python 3.12.13

The source release exists: `https://www.python.org/ftp/python/3.12.13/Python-3.12.13.tar.xz`.

The Windows x64 installer and embeddable archive are absent. `python-3.12.13-amd64.exe` and `python-3.12.13-embed-amd64.zip` return HTTP 404. Winget’s Python 3.12 package lists versions 3.12.0 through 3.12.10 only.

The executable version could not be verified because there is no Windows x64 executable to run. Installation stopped before a virtual environment or PyTorch wheel was created.

## Not run

- `.venv-md029b4-py31213-torch222`
- torch 2.2.2 CPU and torchaudio 2.2.2 CPU
- EnCodec checkpoint re-check inside that environment
- One-thread and four-thread dataset generation
- `artifacts/md029b4/`

`reports/environment/md029b4_dependency_manifest.txt` records the packages that were actually installed for this attempt. No new packages were installed.
