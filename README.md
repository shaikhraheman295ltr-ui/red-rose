<div align="center">

# 🌹 Red Rose

**Who needs flowers when you can code them? A 3D red rose bouquet built entirely in Python.**

<img src="assets/preview.gif" width="320" alt="Red Rose animation">

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-3D%20math-013243?logo=numpy&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-rendering-5C3EE8?logo=opencv&logoColor=white)
![FFmpeg](https://img.shields.io/badge/FFmpeg-video-007808?logo=ffmpeg&logoColor=white)
[![Live demo](https://img.shields.io/badge/Live%20demo-Vercel-000000?logo=vercel&logoColor=white)](https://red-rose-python.vercel.app)

**🌐 Live demo: [red-rose-python.vercel.app](https://red-rose-python.vercel.app)**

**Developed by [Suhail Khan](https://github.com/suhailxhan)**

</div>

---

## 🌐 Live demo
Watch the animation in the browser: **[red-rose-python.vercel.app](https://red-rose-python.vercel.app)**

The static showcase is `index.html`, deployed on Vercel. It plays the rendered preview GIF; no rendering happens in the browser.

## ✨ Features
- Three full crimson roses with 24 spiralling petals each, plus two tighter 11-petal buds — all arranged with golden-angle phyllotaxis and starting tight before they unfold
- Velvet petals with darker throats, lighter rolled-back lips, fine veins and ruffled edges
- Green sepals, thorny stems and serrated leaves
- Petals appear grain by grain, then bloom, with horizontal light streaks behind
- 1440 × 2560 (QHD) vertical video, 30 fps, 14 seconds
- `--width 540` renders a smaller, faster version for quick tests

## 📋 Requirements
| Tool | Purpose |
|---|---|
| Python 3.10 or newer | Runs the project |
| FFmpeg (on PATH) | Encodes the MP4 |
| NumPy, OpenCV | Installed from `requirements.txt` |
| VS Code (optional) | Plays the video inside the editor |

## ⚡ Quick setup (Windows)
```powershell
git clone <your-repo-url>
cd rose
.\setup.bat
```
`setup.bat` creates a virtual environment, installs the libraries, renders the video and, if VS Code is available, installs the player and opens it.

## 🛠️ Manual setup

### Windows
```powershell
winget install Python.Python.3.12
winget install Gyan.FFmpeg
```
Reopen the terminal, then:
```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe rose.py
```

### Linux / macOS
Install FFmpeg with your package manager, then:
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python rose.py
```

## ▶️ Usage (Windows)
| Command | Result |
|---|---|
| `.\run.bat` | One-click: installs if needed, renders `rose.mp4`, opens it |
| `.\.venv\Scripts\python.exe rose.py` | Renders `rose.mp4` |
| `.\.venv\Scripts\python.exe rose.py --width 540` | Quick low-res render (`rose_540.mp4`) |
| `.\.venv\Scripts\python.exe rose.py --preview` | Saves three still frames |
| `.\.venv\Scripts\python.exe play.py` | Opens the video in VS Code |
| `.\.venv\Scripts\python.exe terminal_play.py` | Plays inside the terminal |

### VS Code player (no video controls)
```powershell
code --install-extension blue-rose-player.vsix --force
```
Then press `Ctrl + Shift + P` → **Reload Window**. The same player handles all the flower projects (`blue_rose`, `orchid`, `lily`, `rose`, `gardenia`).

## 📁 Project structure
```text
rose/
├── rose.py                  # 3D model and renderer
├── play.py                  # play in VS Code
├── terminal_play.py         # play in the terminal
├── blue-rose-player.vsix    # VS Code player extension
├── setup.bat                # one-click Windows setup
├── run.bat                  # one-click render + play
├── index.html               # static Vercel live-demo page
├── vercel.json              # Vercel static-site configuration
├── requirements.txt
├── assets/preview.gif
└── README.md
```

## 🩹 Troubleshooting
| Problem | Fix |
|---|---|
| `ffmpeg` not found | Reopen the terminal, or add FFmpeg to PATH |
| `.venv\Scripts\python.exe` not found | Create the virtual environment again |
| `No module named cv2` | Use the Python inside `.venv` |
| Computer lags while rendering | Change `min(os.cpu_count(), 8)` to `4` in `main()` |

---
<div align="center">Developed by <b>Suhail Khan</b></div>
