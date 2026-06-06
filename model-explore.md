# Active Speaker Detection — Setup & Run Guide for 4 Repos

Goal: run the **same video** through four "who is speaking" models and compare. Two are **audio-visual** (use mouth motion + audio), two are **visual-only** (lip motion alone).

| Repo | Type | Output | Notes |
|---|---|---|---|
| Light-ASD | Audio-visual | Video, green box = speaking, red = not | Fastest, CVPR 2023 |
| TalkNet-ASD | Audio-visual | Video, green box = speaking, red = not | Most popular, ACM MM 2021 |
| VSDLM | Visual-only | Per-frame mouth open/closed probability | Modern (ONNX/TensorRT), 2025 |
| lip-movement-net | Visual-only | Per-window speech/silence probability | Oldest (Keras/TF + dlib), RNN |

> **Important conceptual note:** the two audio-visual models answer *"is this face producing the sound right now?"* The two visual-only models answer *"is this mouth moving like speech?"* — they do **not** use audio at all. On clips with off-screen voices, background noise, chewing, or silent mouthing, expect the visual-only and audio-visual outputs to diverge. That divergence is the interesting part of the comparison.

---

## ⚠️ Use separate environments

These repos have conflicting dependencies. Do **not** install them all into one env:

- **Light-ASD + TalkNet-ASD** → can share one Python 3.7.9 conda env (Light-ASD is built on TalkNet and uses the same stack).
- **VSDLM** → its own env, managed by `uv` (modern PyTorch + ONNX/TensorRT). Python pinned by repo's `.python-version`.
- **lip-movement-net** → its own env, old TensorFlow/Keras + dlib. This is the most fragile; expect dependency wrangling (see its section).

All four assume an NVIDIA CUDA GPU below (you confirmed you have one).

---

## 1. TalkNet-ASD (audio-visual)

**Repo:** https://github.com/TaoRuijie/TalkNet-ASD

### Setup
```bash
git clone https://github.com/TaoRuijie/TalkNet-ASD.git
cd TalkNet-ASD
conda create -n TalkNet python=3.7.9 anaconda
conda activate TalkNet
pip install -r requirement.txt
```

### Run on your own video
Put your video in the `demo` folder as `001.mp4`, then:
```bash
python demoTalkNet.py --videoName 001
```
- The pretrained TalkSet model downloads automatically to `pretrain_TalkSet.model`.
- Output video: `demo/001/pyavi/video_out.avi` (green = active speaker, red = non-active).

### CPU-only fallback (if needed)
Edit `demoTalkNet.py` and `talkNet.py`: change all `cuda` → `cpu`, and replace line 83 in `talkNet.py` with:
```python
loadedState = torch.load(path, map_location=torch.device('cpu'))
```

---

## 2. Light-ASD (audio-visual)

**Repo:** https://github.com/Junhua-Liao/Light-ASD

> The README has no separate dependency list — it's built on TalkNet-ASD and credits that repo. Easiest path: **reuse the TalkNet conda env** above. If you hit a missing package, `pip install` it into that env.

### Setup
```bash
git clone https://github.com/Junhua-Liao/Light-ASD.git
cd Light-ASD
conda activate TalkNet      # reuse the env from section 1
```
Model weights are already included in the repo's `weight/` folder (no download needed).

### Run on your own video
Put your video in the `demo` folder as `0001.mp4`, then:
```bash
python Columbia_test.py --videoName 0001 --videoFolder demo
```
By default it loads weights trained on AVA-ActiveSpeaker. To instead use the TalkSet-finetuned weights (better on in-the-wild video — higher reported F1):
```bash
python Columbia_test.py --videoName 0001 --videoFolder demo --pretrainModel weight/finetuning_TalkSet.model
```
- Output video: `demo/0001/pyavi/video_out.avi` (green = active speaker, red = non-active).

> Note: same `Columbia_test.py` script as their benchmark; the `--videoName`/`--videoFolder` flags switch it into demo mode on your file.

---

## 3. VSDLM (visual-only)

**Repo:** https://github.com/PINTO0309/VSDLM

This one classifies **mouth open vs closed** per frame from lip movement — no audio. It ships several ONNX model sizes (P→L); `vsdlm_l.onnx` is the most accurate.

### Setup
```bash
git clone https://github.com/PINTO0309/VSDLM.git && cd VSDLM
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
source .venv/bin/activate
```

### Run (webcam / live, `-v 0` = camera index 0)
```bash
# CUDA
uv run python demo_vsdlm.py \
  -v 0 \
  -m deimv2_dinov3_s_wholebody34_1750query_n_batch_640x640.onnx \
  -vm vsdlm_l.onnx \
  -ep cuda

# TensorRT (faster, if set up)
uv run python demo_vsdlm.py \
  -v 0 \
  -m deimv2_dinov3_s_wholebody34_1750query_n_batch_640x640.onnx \
  -vm vsdlm_l.onnx \
  -ep tensorrt
```
- `-m` = the whole-body/face detector ONNX; `-vm` = the VSDLM mouth classifier.
- The live overlay shows open-mouth probability + predicted label per face.

### Running on a video file instead of webcam
The headline demo (`demo_vsdlm.py -v 0`) is **webcam-oriented**. For a recorded file there are two routes:
- Try passing a video path to `-v` instead of `0` (OpenCV `VideoCapture` accepts both; confirm in their `demo_vsdlm.py` arg handling).
- Or use the package's `predict` mode, which writes a CSV of probabilities (`prob_open`) — better for lining up against the other models:
```bash
uv run python -m vsdlm predict \
  --checkpoint <path-to-.pt-checkpoint> \
  --inputs <file-or-directory-of-frames> \
  --output predictions.csv
```
> Caveat: `predict` expects already-cropped mouth frames / a checkpoint rather than the end-to-end detector pipeline, so getting per-face frame-level output comparable to TalkNet may need a small wrapper around the detector + classifier. Budget a little glue code here.

---

## 4. lip-movement-net (visual-only)

**Repo:** https://github.com/sachinsdate/lip-movement-net

An RNN that watches **lip-separation distance** over a 25-frame (1 sec) sliding window and outputs (speech, silence) probabilities. Pretrained `.h5` models are included in `models/`.

> **Heads-up — this is the most environment-sensitive of the four.** It uses an older Keras/TensorFlow + dlib stack and the README does not pin versions. Give it its own env. dlib needs CMake + a C++ compiler to build, and you'll need the dlib shape-predictor file (the 68-point facial landmarks model) separately.

### Setup (rough — expect to adjust versions)
```bash
git clone https://github.com/sachinsdate/lip-movement-net.git
cd lip-movement-net
conda create -n lipmove python=3.7
conda activate lipmove
# system build deps for dlib:
#   (Linux) sudo apt-get install build-essential cmake
pip install dlib numpy opencv-python imutils
pip install tensorflow        # an older 1.x/2.x build is typically needed for the .h5 models; pin if you hit Keras API errors
```
You also need a dlib 68-landmark predictor file (commonly `shape_predictor_68_face_landmarks.dat`) — download from the dlib model page and note its path.

### Run on a test video
```bash
python lip_movement_net.py \
  -v <path to test video file> \
  -p <path to shape_predictor_68_face_landmarks.dat> \
  -m models/2_64_False_False_0.5_lip_motion_net_model.h5
```
- `-v` video, `-p` dlib landmark predictor, `-m` one of the 10 pretrained `.h5` models.
- The repo's `videos/` folder has sample clips, and `scripts/test_video.sh` shows a sample command.
- Model filename encodes config: `<numLayers>_<neurons>_<bidirectional>_<isGRU>_<dropout>.h5`.

---

## Suggested comparison workflow

1. Pick **one short test clip** with a clearly visible face (ideally 25 fps for lip-movement-net's window assumption).
2. Run it through **TalkNet** and **Light-ASD** first — they're the easiest and give directly comparable green/red annotated videos.
3. Run **VSDLM** and **lip-movement-net** to see what visual-only does on the same clip.
4. Watch where they disagree:
   - off-screen/background speech → audio-visual marks "not speaking," visual-only may still fire on any mouth motion.
   - chewing / smiling / silent mouthing → classic visual-only false positives (lip-movement-net was specifically trained to suppress some of these; VSDLM is a raw open/closed signal).
   - multiple faces → check each handles per-face tracking the way you expect.

> The two audio-visual repos output annotated video; the two visual-only ones output per-frame/per-window probabilities. To compare them on equal footing you'll likely want to convert all four into a common per-frame "speaking?" label and align by timestamp — but you asked for just setup + run, so that normalization step is left out here.