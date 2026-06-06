# Active Speaker Detection — 3-Model Comparison

Running three "who is speaking?" models on the same video and comparing their output.

| Model | Type | What it answers | Output |
|---|---|---|---|
| [Light-ASD](https://github.com/Junhua-Liao/Light-ASD) | Audio-visual | Is this face producing the sound *now*? | Annotated video — green box = speaking, red = not |
| [TalkNet-ASD](https://github.com/TaoRuijie/TalkNet-ASD) | Audio-visual | Is this face producing the sound *now*? | Annotated video — green = speaking, red = not |
| [VSDLM](https://github.com/PINTO0309/VSDLM) | Visual-only | Is this mouth *open* (moving like speech)? | Annotated video — mouth box green = open, red = closed |

> A fourth model (lip-movement-net) was evaluated and **dropped** (weak results on this footage). See the full write-up in **[perbandingan-model-asd.md](perbandingan-model-asd.md)** (Bahasa Indonesia).

---

## Prerequisites

- **Windows** with an **NVIDIA GPU** (tested on RTX 3060) + recent driver (CUDA 12 capable)
- **[ffmpeg](https://www.gyan.dev/ffmpeg/builds/)** on `PATH`
- **git**
- **Python** via the `py` launcher (3.10–3.12 available)
- **[uv](https://docs.astral.sh/uv/)** (for VSDLM): `uv --version`
- ⚠️ **The input video must contain an audio track** for the two audio-visual models. A silent video will fail at the audio-extraction step.

> **Note on this repo:** large files are **git-ignored** (`.venv`/`env`, model weights `*.onnx`/`*.model`/`*.pth`, videos, and per-run outputs). After cloning you must recreate the environments and download the weights as below. The portability fixes described in [§ Code changes](#code-changes-already-applied) are already in the tracked `.py` files.

---

## A) Light-ASD + TalkNet-ASD (shared environment)

Both are audio-visual and share one venv (`env/`, Python 3.12 + CUDA PyTorch).

**Why one environment?** Light-ASD was built on top of TalkNet-ASD and uses the same stack (PyTorch + S3FD face detection + PySceneDetect + python_speech_features). Installing one venv covers both. `Light-ASD/requirements.txt` and `TalkNet-ASD/requirements.txt` are **identical** — install either once.

### 1. Create the shared venv

```powershell
py -3.12 -m venv env
.\env\Scripts\python.exe -m pip install --upgrade pip
.\env\Scripts\python.exe -m pip install -r .\Light-ASD\requirements.txt
```

This pulls the pinned dependencies plus the CUDA build of PyTorch (`torch==2.5.1+cu121`, via the `--extra-index-url` declared inside the requirements file).

Verify CUDA:
```powershell
.\env\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # expect: ... True
```

### 2. Download the model weights (git-ignored)

```powershell
# S3FD face detector — needed by BOTH repos (same file)
.\env\Scripts\python.exe -m gdown 1KafnHz7ccT-3IyddBsL5yi2xGtxAKypt -O .\Light-ASD\model\faceDetector\s3fd\sfd_face.pth
Copy-Item .\Light-ASD\model\faceDetector\s3fd\sfd_face.pth .\TalkNet-ASD\model\faceDetector\s3fd\sfd_face.pth

# TalkNet TalkSet weights
.\env\Scripts\python.exe -m gdown 1AbN9fCf9IexMxEKXLQY2KYBlb-IhSEea -O .\TalkNet-ASD\pretrain_TalkSet.model
```

> **Light-ASD weights** (`Light-ASD/weight/*.model`) ship inside the upstream Junhua-Liao/Light-ASD repo. If missing here, copy them from a fresh clone of that repo into `Light-ASD/weight/`.

### 3. Run Light-ASD

```powershell
# Put a video WITH AUDIO at Light-ASD/demo/0001.mp4 (e.g. trim from a source):
ffmpeg -y -ss 0 -t 60 -i combined.mp4 -c:v libx264 -c:a aac -r 25 .\Light-ASD\demo\0001.mp4

Push-Location Light-ASD
..\env\Scripts\python.exe Columbia_test.py --videoName 0001 --videoFolder demo
Pop-Location
# Output: Light-ASD/demo/0001/pyavi/video_out.avi
```

### 4. Run TalkNet-ASD

```powershell
Copy-Item .\Light-ASD\demo\0001.mp4 .\TalkNet-ASD\demo\001.mp4

# IMPORTANT: the repo ships a sample demo/001.avi; its video glob (001.*) would pick
# the .avi over your .mp4. Remove any bundled sample so only your file matches:
Remove-Item .\TalkNet-ASD\demo\001.avi, .\TalkNet-ASD\demo\001_result.avi -ErrorAction SilentlyContinue

Push-Location TalkNet-ASD
..\env\Scripts\python.exe demoTalkNet.py --videoName 001 --videoFolder demo
Pop-Location
# Output: TalkNet-ASD/demo/001/pyavi/video_out.avi
```

To process a full-length video, just use it as the input file (e.g. name it `0002.mp4` / `002.mp4`).

---

## B) VSDLM (visual-only, separate `uv` environment)

**Why a separate environment?** VSDLM pins a different Python (3.11.12) and a conflicting stack (onnxruntime-gpu, mediapipe, jax) that must not be mixed with the audio-visual `env/`. It ships a `pyproject.toml` + `uv.lock`, so `uv` reproduces the author's exact, tested environment.

### 1. Create the env

**Option A — uv (recommended, uses the lockfile):**
```powershell
cd VSDLM
uv sync
cd ..
```

**Option B — plain pip/venv (uses `VSDLM/requirements.txt`):**
```powershell
py -3.11 -m venv VSDLM\.venv
VSDLM\.venv\Scripts\python.exe -m pip install -r VSDLM\requirements.txt
```

### 2. Download the ONNX models (git-ignored)

```powershell
$base = "https://github.com/PINTO0309/VSDLM/releases/download/onnx"
curl.exe -L -o ".\VSDLM\deimv2_dinov3_s_wholebody34_1750query_n_batch_640x640.onnx" "$base/deimv2_dinov3_s_wholebody34_1750query_n_batch_640x640.onnx"
curl.exe -L -o ".\VSDLM\vsdlm_l.onnx" "$base/vsdlm_l.onnx"
```

### 3. CUDA DLLs for onnxruntime-gpu

onnxruntime-gpu 1.23 needs CUDA 12 + cuDNN 9 DLLs (`cudnn64_9.dll`, `cudart64_12.dll`, …) on `PATH`. The CUDA PyTorch installed in `env/` already bundles them, so just prepend that folder to `PATH` for the run (see command below). If you don't have it, use `-ep cpu` instead (slower).

### 4. Run VSDLM (headless, only body + face + mouth boxes)

```powershell
$torchlib = "$PWD\env\Lib\site-packages\torch\lib"   # CUDA/cuDNN DLLs
cd VSDLM
$env:PATH = "$torchlib;$env:PATH"
$env:VSDLM_HEADLESS = "1"                              # run without an OpenCV window
uv run python demo_vsdlm.py `
  -v ..\combined.mp4 `
  -m deimv2_dinov3_s_wholebody34_1750query_n_batch_640x640.onnx `
  -vm vsdlm_l.onnx `
  -ep cuda -dwk -dgm -dti `
  -drc 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 17 18 20 21 22 23 24 25 26 27 28 29 30 31 32 33
cd ..
# Output: VSDLM/output.mp4
```

- `-v` accepts a **video file path** or a webcam index (`0`).
- `-drc` lists the detector class IDs whose boxes are **hidden**; the list above leaves only **body (0)**, **face (16)**, and **mouth (19)**.
- Swap `-ep cuda` → `-ep cpu` to run without the GPU.

---

## Outputs

| Model | Output file |
|---|---|
| Light-ASD | `Light-ASD/demo/<name>/pyavi/video_out.avi` |
| TalkNet-ASD | `TalkNet-ASD/demo/<name>/pyavi/video_out.avi` |
| VSDLM | `VSDLM/output.mp4` |

---

## Code changes already applied

These upstream repos are from 2021–2025 and needed small fixes to run on a modern Windows + NumPy stack. The fixes are already committed in the tracked source:

- **Light-ASD & TalkNet-ASD**
  - `np.int` → `int` (NumPy ≥1.24 removed the alias) in `model/faceDetector/s3fd/box_utils.py` (+ a `np.float` in `utils/`).
  - `file.split('/')[-1]` → `os.path.basename(file)` (the `/`-split breaks on Windows paths) in `Columbia_test.py` / `demoTalkNet.py`.
- **VSDLM**
  - Added a `VSDLM_HEADLESS` env-var guard around `cv2.imshow`/`waitKey` in `demo_vsdlm.py` so it runs windowless.

---

## See also

- **[perbandingan-model-asd.md](perbandingan-model-asd.md)** — detailed comparison of all models, the audio-visual vs visual-only distinction, and notes from these runs (Bahasa Indonesia).
- **[model-explore.md](model-explore.md)** — original setup notes for all four candidate models.
