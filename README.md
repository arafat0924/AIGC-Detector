<p align="center">
  <a href="https://aigc.arafatcodes.dev"><img src="docs/readme/banner.jpg" width="100%" alt="AIGC Detector"></a>
</p>

<h1 align="center">AIGC Detector</h1>

<p align="center">Is this image made by AI? Two models answer side by side.</p>

<p align="center">
  <img src="docs/readme/badge_python.svg">
  <img src="docs/readme/badge_pytorch.svg">
  <img src="docs/readme/badge_modal.svg">
  <img src="docs/readme/badge_fastapi.svg">
</p>

<p align="center"><a href="https://aigc.arafatcodes.dev"><b>aigc.arafatcodes.dev</b></a></p>

<hr>

<h3 align="center">About</h3>

<table align="center">
  <tr><td>🧠 <b>My model</b></td><td>ResNet18, fine tuned on real and AI images</td></tr>
  <tr><td>🧊 <b>Baseline</b></td><td>SwinV2, pretrained and frozen</td></tr>
  <tr><td>⚡ <b>Inference</b></td><td>Modal T4 GPU, both models in one pass</td></tr>
  <tr><td>🔒 <b>Privacy</b></td><td>Images stay in memory, nothing is stored</td></tr>
  <tr><td>🖼️ <b>Formats</b></td><td>JPEG, PNG, WebP, HEIC, GIF, BMP, TIFF up to 15 MB</td></tr>
  <tr><td>👤 <b>Made by</b></td><td><a href="https://arafatcodes.dev">Md. Arafat Hosen</a></td></tr>
</table>

<p align="justify">
AI images now look real enough to fool most people, and they spread faster than anyone can check them.
I wanted a tool that gives an honest answer instead of a confident guess. So I fine tuned my own ResNet18
and put it next to a strong pretrained SwinV2 detector. You upload one picture and both models score it
at the same time. When they agree you can trust the result more, and when they disagree the page shows you
that too, because a single number hides how uncertain this problem really is.
</p>

<hr>

<h3 align="center">Screenshots</h3>

<table align="center">
  <tr>
    <td align="center" colspan="2"><img src="docs/readme/result_ai.jpg" width="760"><br><sub>An AI picture: both models agree</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/readme/result_real.jpg" width="375"><br><sub>A real photo</sub></td>
    <td align="center"><img src="docs/readme/method.jpg" width="375"><br><sub>Method popup</sub></td>
  </tr>
  <tr>
    <td align="center" colspan="2"><img src="docs/readme/phones.jpg" width="520"><br><sub>On a phone</sub></td>
  </tr>
</table>

<hr>

<h3 align="center">Two Models</h3>

<table align="center">
  <tr><th></th><th>ResNet18</th><th>SwinV2</th></tr>
  <tr><td><b>Trained by</b></td><td>me</td><td><a href="https://huggingface.co/haywoodsloan/ai-image-detector-deploy">haywoodsloan</a></td></tr>
  <tr><td><b>Training</b></td><td>ImageNet start, fine tuned</td><td>used as is</td></tr>
  <tr><td><b>Input</b></td><td>224 px</td><td>256 px</td></tr>
  <tr><td><b>Calls it AI</b></td><td>score ≥ 0.61</td><td>score ≥ 0.99</td></tr>
  <tr><td><b>Validation AUC</b></td><td>0.999</td><td></td></tr>
</table>

<p align="justify">
I trained the ResNet18 on a balanced part of the public <code>Thilak5434/AI-vs-Real</code> set. Every picture was
cropped to a square and saved the same way, so the network cannot cheat by looking at file type or shape.
During training each picture was also recompressed as JPEG at a random quality between 50 and 95, the way
chat apps squeeze photos. The best of six epochs was the third one, and its 0.61 cut off was picked on
validation images. SwinV2 keeps the wide bands from its own benchmark: above 0.99 it says likely AI, below
0.10 it says no strong AI signal, and anything between is honestly inconclusive.
</p>

<hr>

<h3 align="center">How It Works</h3>

<p align="center">
  <code>browser</code> → <code>nginx</code> → <code>FastAPI</code> → <code>Modal GPU</code> → <code>ResNet18 + SwinV2</code>
</p>

<p align="justify">
The web app in <code>app/</code> receives the upload, checks the file, converts HEIC and other formats to PNG,
reads provenance metadata such as C2PA Content Credentials and EXIF, and limits each visitor to 30 checks an
hour. It then sends the image to <code>modal_app.py</code>, which runs on a Modal T4 GPU. Both models are loaded
from a memory snapshot, so a cold start takes seconds, and the GPU switches itself off after five quiet
minutes so an idle site costs nothing. SwinV2 also scores a 4 × 4 grid of tiles, which the API returns as a
heatmap of where the signal comes from.
</p>

<hr>

<h3 align="center">Run It</h3>

```bash
pip install modal
modal setup
modal secret create aigc-detector-key AIGC_KEY=<any long random string>
modal deploy modal_app.py
```

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env        # MODAL_URL from the deploy, MODAL_API_KEY = the same key
set -a; . ./.env; set +a
.venv/bin/uvicorn app.server:app
```

<p align="justify">
Open <code>http://127.0.0.1:8000</code>. The API is documented at <code>/api/docs</code>. To train the ResNet18
again, follow <a href="course/README.md">course/README.md</a>.
</p>

<hr>

<h3 align="center">Project</h3>

<table align="center">
  <tr><td><code>app/</code></td><td>FastAPI web app, page, metadata and C2PA checks</td></tr>
  <tr><td><code>modal_app.py</code></td><td>GPU backend that runs both models</td></tr>
  <tr><td><code>course/</code></td><td>ResNet18 training code and weights</td></tr>
  <tr><td><code>tests/</code></td><td>pytest suite</td></tr>
</table>

<hr>

<h3 align="center">Limits</h3>

<p align="justify">
A score is a probability, not proof, so it should never be the only reason to accuse anyone. Recompression
from WhatsApp, WeChat or screenshots pulls scores down, so the original file always works best. The newest
generators such as Midjourney v7, FLUX and Firefly 4 can slip past every public detector, which means a low
score does not clear an image. Metadata that names a generator is strong evidence, while missing metadata
means nothing, because most platforms strip it.
</p>

<hr>

<p align="center">Built by <a href="https://arafatcodes.dev"><b>Md. Arafat Hosen</b></a></p>
