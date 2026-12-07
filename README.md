<div align="center">

## VideoPkg: Bringing Code-as-Action to Small Video Agents

Chengqi Duan\*, Zhekai Chen\*, Donglei Yu, Auden†, Yueman Feng, Zirun Guo,<br>
Weiyang Jin, Ruichuan An, Binxiao Xu, Steve Yves, Xihui Liu‡

The University of Hong Kong · Tencent · Zhejiang University · Peking University<br>
<sub>\* Equal contribution · † Project Lead · ‡ Corresponding Author</sub>

<a href="https://github.com/HKU-MMLab/VideoPkg"><img src="https://img.shields.io/badge/GitHub-Code-181717?style=for-the-badge&logo=github" alt="GitHub code"></a>
<a href="https://huggingface.co/gogoduan/VideoPkg-2B"><img src="https://img.shields.io/badge/Hugging_Face-VideoPkg--2B-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Download VideoPkg-2B"></a>
<a href="https://huggingface.co/gogoduan/CAVH-Sandbox"><img src="https://img.shields.io/badge/Hugging_Face-CAVH_Sandbox-0EA5E9?style=for-the-badge&logo=docker&logoColor=white" alt="Download CAVH Sandbox"></a>
<br>
<a href="#data"><img src="https://img.shields.io/badge/DATA-Coming_Soon-8B5CF6?style=for-the-badge&logo=huggingface&logoColor=white" alt="Data coming soon"></a>
<a href="https://arxiv.org/abs/2612.06392"><img src="https://img.shields.io/badge/arXiv-Coming_Soon-B31B1B?style=for-the-badge&logo=arxiv" alt="arXiv:2612.06392"></a>
<a href="https://www.apache.org/licenses/LICENSE-2.0"><img src="https://img.shields.io/badge/License-Apache_2.0-10B981?style=for-the-badge&logo=apache&logoColor=white" alt="Apache 2.0 license"></a>

[Overview](#overview) · [Results](#results) · [Trajectories](#videopkg-in-action) · [Downloads](#downloads) · [Data](#data) · [Quick Start](#quick-start) · [Examples](#examples) · [Configuration](#configuration-and-external-services)

</div>

## Overview

**VideoPkg makes Code-as-Action easier for small video agents to learn.** Instead of repeatedly writing low-level video decoding and file-handling code, an agent can compose ten reusable video helpers inside Python, while remaining free to use loops, conditional logic, and custom computations beyond those helpers.

The project brings together three components:

- **VideoPkg:** video processing and perception helpers for finding relevant clips, inspecting local details, and extracting visual or spoken evidence.
- **CAVH (Code-as-Action Video Harness):** isolated Python execution connected to host-side video and perception services, with persistent files, session state, and explicit image/video publication. Web Search and Link Reader support questions that need external evidence.
- **VideoPkg-2B:** a video agent initialized from Qwen3-VL-2B-Instruct and trained through supervised trajectory distillation followed by reinforcement learning.

<p align="center">
  <img src="https://raw.githubusercontent.com/HKU-MMLab/VideoPkg/main/assets/videopkg-overview.png" width="100%" alt="VideoPkg and CAVH: a video agent combines video helpers and custom Python, accesses host-side perception services, and publishes selected visual evidence.">
  <br>
  <sub>Video helpers handle routine operations; Python remains available for question-specific computation. Overview from the paper.</sub>
</p>

### What can the agent do?

| Capability | Helpers | Purpose |
| :--- | :--- | :--- |
| **Navigate** | `list_clips`<br>`split_clips`<br>`search_clips` | Organize the timeline and retrieve relevant segments. |
| **Inspect** | `build_overview`<br>`watch_clip`<br>`locate_in_frame`<br>`crop_frame` | Preview a segment, watch an action, localize an object, and enlarge a region from the original video. |
| **Extract** | `describe_clip`<br>`transcribe_clip`<br>`inspect_frame` | Obtain clip descriptions, timestamped speech, and single-frame answers. |
| **Compute** | Custom&nbsp;Python | Combine helper outputs with loops, image processing, measurements, and other task-specific logic. |
| **Research** | `web_search`<br>`link_reader` | Search from visual clues and read supporting web pages. These are separate top-level tools. |

CAVH exposes three top-level tools: **`python`**, **`web_search`**, and **`link_reader`**. Python runs without direct network or GPU access; registered helpers reach host-side perception services through a controlled bridge. Files and clip state persist across actions, while Python variables do not. Only images and videos explicitly selected through `agent_io.publish_image` or `publish_video` become visual observations.

## Results

Accuracy (%) reported in the paper for the 2B model:

| Model / stage | LongVideoBench | LVBench | VideoDR&#8209;Bench | VideoDR |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3&#8209;VL&#8209;2B&#8209;Instruct<br><sub>Without tools</sub> | 48.4 | 43.7 | 3.0 | 4.8 |
| VideoPkg&#8209;2B<br><sub>SFT</sub> | 53.7 | 48.4 | 12.5 | 16.0 |
| **VideoPkg&#8209;2B**<br><sub>**SFT + RL**</sub> | **56.6** | **50.7** | **16.0** | **21.4** |

All rows above use a **32K initial video token budget**; later tool observations add to the context. The paper evaluates with a **256K sequence limit**, sampling videos at 2 fps with at most 2,048 frames, and uses subtitles for LongVideoBench.

## VideoPkg in Action

**Find the evidence with video helpers. Put it to work with Python.**

The paper's visualized trajectories show how agents combine targeted video inspection, custom computation, and web research. Click any figure to view it at full resolution.

### Coding beyond helpers

Detect candidate lights and verify them visually, compare screen brightness over time, or measure an object against a known-size reference. Python turns the collected observations into evidence tailored to the question.

<p align="center">
<a href="https://raw.githubusercontent.com/HKU-MMLab/VideoPkg/main/assets/trajectories/coding-beyond-helpers.png"><img src="https://raw.githubusercontent.com/HKU-MMLab/VideoPkg/main/assets/trajectories/coding-beyond-helpers.png" width="100%" alt="Three examples of custom Python: counting lights, comparing brightness, and checking object dimensions"></a>
</p>

<details>
<summary><b>Color reasoning — inspect a backpack and compare its color with the background</b></summary>

Speech timestamps guide the agent to the relevant interval. It localizes and enlarges the backpack, then compares RGB and HSV measurements with a nearby wall to resolve the color under warm lighting.

<p align="center">
<a href="https://raw.githubusercontent.com/HKU-MMLab/VideoPkg/main/assets/trajectories/backpack-color.png"><img src="https://raw.githubusercontent.com/HKU-MMLab/VideoPkg/main/assets/trajectories/backpack-color.png" width="560" alt="Backpack color trajectory: transcribe, localize, crop, and compare RGB and HSV values"></a>
</p>
</details>

<details>
<summary><b>Video understanding — follow an action and inspect a small visual detail</b></summary>
<br>
<table>
<tr>
<td width="50%" valign="top">
<h4>From a subtitle cue to a hand movement</h4>
<p>The agent uses a Python loop to collect crops from nearby frames for comparison, then magnifies the hand and card to identify the action.</p>
<a href="https://raw.githubusercontent.com/HKU-MMLab/VideoPkg/main/assets/trajectories/card-action.png"><img src="https://raw.githubusercontent.com/HKU-MMLab/VideoPkg/main/assets/trajectories/card-action.png" width="100%" alt="From a subtitle cue to a hand movement"></a>
</td>
<td width="50%" valign="top">
<h4>From a long cartoon to a tiny bow tie</h4>
<p>The agent localizes the mantis, enlarges its chest region, and uses frame-level visual question answering to confirm the bow-tie color.</p>
<a href="https://raw.githubusercontent.com/HKU-MMLab/VideoPkg/main/assets/trajectories/mantis-bow-tie.png"><img src="https://raw.githubusercontent.com/HKU-MMLab/VideoPkg/main/assets/trajectories/mantis-bow-tie.png" width="100%" alt="From a long cartoon to a tiny bow tie"></a>
</td>
</tr>
</table>
</details>

<details>
<summary><b>Video deep research — connect visual clues to web evidence</b></summary>
<br>
<table>
<tr>
<td width="50%" valign="top">
<h4>Read a road sign, then research the state</h4>
<p>A crop reveals the state name. The agent searches for population estimates and checks the requested reference year.</p>
<a href="https://raw.githubusercontent.com/HKU-MMLab/VideoPkg/main/assets/trajectories/road-sign-research.png"><img src="https://raw.githubusercontent.com/HKU-MMLab/VideoPkg/main/assets/trajectories/road-sign-research.png" width="100%" alt="Read a road sign, then research the state"></a>
</td>
<td width="50%" valign="top">
<h4>Identify an incident, then verify the death toll</h4>
<p>Targeted crops reveal the video title and production credit. The agent searches for the identified incident and cross-checks its final death toll.</p>
<a href="https://raw.githubusercontent.com/HKU-MMLab/VideoPkg/main/assets/trajectories/incident-research.png"><img src="https://raw.githubusercontent.com/HKU-MMLab/VideoPkg/main/assets/trajectories/incident-research.png" width="100%" alt="Identify an incident, then verify the death toll"></a>
</td>
</tr>
</table>
</details>

## Downloads

<p align="center">
  <a href="https://huggingface.co/gogoduan/VideoPkg-2B/tree/main"><img src="https://img.shields.io/badge/Download-Model_Weights-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Browse model weight downloads"></a>
  <a href="https://huggingface.co/gogoduan/CAVH-Sandbox/tree/main"><img src="https://img.shields.io/badge/Download-Sandbox_Image-0EA5E9?style=for-the-badge&logo=docker&logoColor=white" alt="Browse sandbox image downloads"></a>
</p>

| Resource | Download | Local&nbsp;path |
| :--- | :--- | :--- |
| **VideoPkg-2B** | [VideoPkg&#8209;2B](https://huggingface.co/gogoduan/VideoPkg-2B) | `models/VideoPkg-2B/` |
| **CAVH&nbsp;Sandbox** | [CAVH&#8209;Sandbox](https://huggingface.co/gogoduan/CAVH-Sandbox) | `docker/CAVH-Sandbox.tar` |
| **Perception&nbsp;experts** | [Expert weights](#perception-expert-weights) | `models/experts/` |
| **Training&nbsp;data** | [Coming&nbsp;Soon](#data) | — |

### Perception expert weights

Run `scripts/download_experts.py` in the inference environment to download the four Hugging Face repositories and the TransNetV2 shot-detector weights. The Hugging Face revisions are pinned and stored under `models/experts/` (`tools.experts.weights_dir`). TransNetV2 is extracted from a pinned PyPI package, verified by SHA-256, and placed alongside its implementation.

Set `HF_ENDPOINT` to use a Hugging Face mirror, or use `--dir` and update `tools.experts.weights_dir` to store the Hugging Face models elsewhere.

| Expert | Purpose | Weights / revision |
| :--- | :--- | :--- |
| Whisper&nbsp;base | Speech transcription | [Hugging Face](https://huggingface.co/openai/whisper-base)&nbsp;·&nbsp;`e37978b` |
| Grounding&nbsp;DINO&nbsp;tiny | Object localization | [Hugging Face](https://huggingface.co/IDEA-Research/grounding-dino-tiny)&nbsp;·&nbsp;`a2bb814` |
| LanguageBind&nbsp;Video&nbsp;FT | Visual clip retrieval | [Hugging Face](https://huggingface.co/LanguageBind/LanguageBind_Video_FT)&nbsp;·&nbsp;`13f52c2` |
| LanguageBind&nbsp;tokenizer | Retrieval text encoding | [Hugging Face](https://huggingface.co/lb203/LanguageBind_Image)&nbsp;·&nbsp;`d8c2e37` |
| TransNetV2 | Shot boundary detection | [PyPI](https://pypi.org/project/transnetv2-pytorch/1.0.5/)&nbsp;·&nbsp;`1.0.5` |

<details>
<summary><b>Manual expert downloads and cache layout</b></summary>

The automatic downloader is recommended. To download the same pinned revisions with the Hugging Face CLI:

```bash
E=models/experts
hf download openai/whisper-base --revision e37978b90ca9030d5170a5c07aadb050351a65bb \
    --local-dir $E/hf_whisper_base --exclude "*.msgpack" --exclude "*.h5" --exclude pytorch_model.bin
hf download IDEA-Research/grounding-dino-tiny --revision a2bb814dd30d776dcf7e30523b00659f4f141c71 \
    --local-dir $E/grounding-dino-tiny --exclude pytorch_model.bin
hf download LanguageBind/LanguageBind_Video_FT --revision 13f52c20ce666a7d017bcd00522039f4ab034a66 \
    --cache-dir $E/languagebind
hf download lb203/LanguageBind_Image --revision d8c2e37b439f4fc47c649dc8b90cdcd3a4e0c80e \
    --cache-dir $E/languagebind/tok \
    tokenizer.json tokenizer_config.json vocab.json merges.txt special_tokens_map.json
# LanguageBind is loaded offline from the cache, which needs refs/main
for r in languagebind/models--LanguageBind--LanguageBind_Video_FT:13f52c20ce666a7d017bcd00522039f4ab034a66 \
         languagebind/tok/models--lb203--LanguageBind_Image:d8c2e37b439f4fc47c649dc8b90cdcd3a4e0c80e; do
    mkdir -p $E/${r%%:*}/refs && printf %s ${r##*:} > $E/${r%%:*}/refs/main
done
```

</details>

The downloader places `transnetv2-pytorch-weights.pth` in `src/cavh/video/vendor/transnetv2_pytorch/`. To download only this file, run `python scripts/download_experts.py --transnet-only`. Use `videopkg-infer doctor` to check the expert setup.

`describe_clip` and `inspect_frame` use a VLM endpoint; by default, they reuse the VideoPkg-2B model server. Perception runs on the host, not inside the GPU-free Python sandbox.

## Quick Start

### 1. Install

The supplied environments target **Linux x86_64**, Python 3.12, FFmpeg/ffprobe, Docker, and an NVIDIA GPU with a CUDA 13-capable driver for serving. Inference and serving use separate environments because vLLM and the perception experts require different PyTorch/Transformers versions. See the [serving script](https://github.com/HKU-MMLab/VideoPkg/blob/main/scripts/serve_vllm.sh) for driver requirements and [env/](https://github.com/HKU-MMLab/VideoPkg/tree/main/env) for pinned dependencies.

```bash
git clone https://github.com/HKU-MMLab/VideoPkg.git
cd VideoPkg

# Agent loop, tools, and perception experts.
conda env create -f env/environment.inference.yaml -n videopkg-infer
conda activate videopkg-infer
pip install -e .

# Model serving, used in a separate terminal.
conda env create -f env/environment.serving.yaml -n videopkg-serve
```

### 2. Download weights and load the sandbox

Run in the `videopkg-infer` environment from the repository root:

```bash
hf download gogoduan/VideoPkg-2B --local-dir models/VideoPkg-2B
python scripts/download_experts.py

hf download gogoduan/CAVH-Sandbox CAVH-Sandbox.tar --local-dir docker
docker load -i docker/CAVH-Sandbox.tar
docker image inspect cavh-sandbox:latest
```

Already have the complete release directory? Reuse its existing weights and image instead of downloading them again. Load the image with `docker load` if it has not yet been imported into Docker.

<details>
<summary><b>Prefer to build the sandbox yourself?</b></summary>

```bash
docker build -t cavh-sandbox:latest docker/sandbox
```

The [Dockerfile](https://github.com/HKU-MMLab/VideoPkg/blob/main/docker/sandbox/Dockerfile) and [build script](https://github.com/HKU-MMLab/VideoPkg/blob/main/docker/sandbox/build.sh) are included. For a private Docker daemon, see [scripts/start_sandbox_dockerd.sh](https://github.com/HKU-MMLab/VideoPkg/blob/main/scripts/start_sandbox_dockerd.sh).

</details>

### 3. Configure web tools

Use [.env.example](https://github.com/HKU-MMLab/VideoPkg/blob/main/.env.example) as a template and create a **`.env` file in the repository root**, alongside `README.md` and `pyproject.toml`:

```text
VideoPkg/
├── .env              # Your API keys and optional service settings
├── .env.example      # Reference for supported settings
├── README.md
└── pyproject.toml
```

For web search and page reading, add the following to `VideoPkg/.env`, replacing the placeholder values with your own keys:

```dotenv
CAVH_SERPER_API_KEY=your_serper_api_key
CAVH_JINA_API_KEY=your_jina_api_key
```

| Setting in `.env` | What to put here | Used for |
| :--- | :--- | :--- |
| `CAVH_SERPER_API_KEY` | Your API key from [Serper](https://serper.dev) | Google text and image search |
| `CAVH_JINA_API_KEY` | Your API key from [Jina Reader](https://jina.ai/reader/) | Reading web-page content |

To enable reverse-image search on a local crop or video frame through SerpApi, also add:

```dotenv
CAVH_LENS_UPLOAD=serpapi
CAVH_SERPAPI_API_KEY=your_serpapi_api_key
```

Get the optional key from [SerpApi](https://serpapi.com). If your model server requires authentication, set `VIDEOPKG_API_KEY` to that server's API key in the same `.env` file. Other optional settings, including a custom Docker daemon and image-upload backends, are documented in [.env.example](https://github.com/HKU-MMLab/VideoPkg/blob/main/.env.example).

The inference CLI loads the root `.env` automatically. For video-only tasks, use `--toolset video` with both `doctor` and `run` below.

### 4. Start the model server

In a separate terminal, from the repository root:

```bash
conda activate videopkg-serve
CUDA_VISIBLE_DEVICES=0 PORT=8000 bash scripts/serve_vllm.sh
```

The script configures the model name, context budget, video processing, and local media access expected by the agent. GPU memory requirements depend on video length, context, concurrency, and whether perception experts share the device.

### 5. Ask a question

In the inference terminal, after the model server is ready:

```bash
conda activate videopkg-infer
videopkg-infer doctor

videopkg-infer run \
  --base-url http://127.0.0.1:8000/v1 \
  --video my_video.mp4 \
  --question "What happens immediately after the person opens the box?" \
  --output-dir outputs/demo
```

The run saves the **answer, full interaction trace, and published visual evidence** to `outputs/demo/`.

<details>
<summary><b>Python API</b></summary>

```python
from videopkg_infer import VideoPkgInference

engine = VideoPkgInference(
    overrides={"model.base_url": "http://127.0.0.1:8000/v1"},
    output_dir="outputs/api",
)
result = engine.run(
    video="my_video.mp4",
    question="What happens immediately after the person opens the box?",
    id="q1",
)
print(result["answer"])
```

This is the host-side inference API. VideoPkg helper calls are executed by the agent inside its CAVH sandbox.

</details>

<details>
<summary><b>Batch input and remote model servers</b></summary>

Accepts a JSON object, a JSON list, or JSONL. Video paths are relative to the input file:

```json
{"id": "q1", "video": "clip.mp4", "question": "What happens after the door opens?"}
```

The optional `subtitles` field accepts text or a list of timestamped objects such as `[{"start": 12.0, "text": "..."}]`.

```bash
videopkg-infer run --input questions.jsonl \
  --concurrency 2 --output-dir outputs/batch
```

With the default `media.transport: file`, the model server must see videos and `/tmp/videopkg_sessions` at the same filesystem paths as the agent. Use `--transport base64` when they do not share a filesystem. For an OpenAI-compatible server without vLLM's `/tokenize` endpoint, use `--count-tokens none` and configure the server's context limit accordingly.

</details>

## Examples

Four recorded trajectories are included, so you can inspect model turns, tool calls, and visual observations before running the model yourself.

| Task | Evidence-gathering workflow |
| :--- | :--- |
| Identify athletes' country in a 73-minute skating video | Inspect and localize an on-screen banner, then crop it to read the country and names. |
| Determine a character's bow-tie color in a 74&#8209;minute cartoon | Localize the character and inspect an enlarged region. |
| Identify a plate's shape at a specific subtitle line | Locate the subtitle interval and collect nearby-frame crops for comparison. |
| Find the opening year of a railway seen in a travel video | Read station signage from the original 4K frame, identify the line, and search the web. |

```bash
python examples/fetch_videos.py
videopkg-infer run --input examples/samples.jsonl \
  --concurrency 2 --output-dir outputs/examples
```

See the [example guide](https://github.com/HKU-MMLab/VideoPkg/blob/main/examples/README.md) for questions, answers, video sources, and run instructions.

## Configuration and external services

Everything is in `configs/videopkg-2b.yaml`; CLI flags and `overrides` win.
Secrets only come from the environment or `.env` (see `.env.example`).

| Service | Used for | Configuration |
|---|---|---|
| Model&nbsp;server | All tasks | `model.base_url`<br>`model.name`<br>`VIDEOPKG_API_KEY` |
| VLM&nbsp;expert | `describe_clip`<br>`inspect_frame` | `tools.experts.llm_*` (default: the model server) |
| Serper | `web_search` | `CAVH_SERPER_API_KEY` (`https://google.serper.dev`) |
| Jina&nbsp;Reader | `link_reader` | `CAVH_JINA_API_KEY` (`https://r.jina.ai`) |

<details>
<summary><b>Web credentials and optional reverse-image search</b></summary>

### Web keys

The model was trained with `web_search` on [Serper](https://serper.dev) and
`link_reader` on [Jina reader](https://jina.ai/reader); configure both keys for video deep research.
Put the two keys in `.env`. Serper (serper.dev) and SerpApi (serpapi.com) are
different services and their keys are not interchangeable; SerpApi is only an
optional backend for lens on local images (below).

Configure both API keys before running in web-enabled mode. For video-only tasks,
use `--toolset video`. The optional `--on-missing-web-credentials unavailable`
mode retains the web tool schemas and reports unavailable calls explicitly.

### Lens on a local image or video moment

`web_search(search_type="lens")` on an image URL works with the Serper key
alone. Google Lens only accepts a URL, so to lens a local image (a crop the
model saved, or a moment of the video) the image must first be handed to a
service. Choose how with `CAVH_LENS_UPLOAD`:

| Backend | Setup | Image destination |
|---|---|---|
| `none`<br><sub>Default</sub> | nothing | nowhere; the model is told lens on local images is not configured |
| `serpapi`<br><sub>Recommended</sub> | `CAVH_SERPAPI_API_KEY` | SerpApi's Image API for temporary image hosting |
| `s3` | an S3-compatible bucket (AWS S3, Cloudflare R2, MinIO, …), `pip install boto3` | your bucket; presigned link by default |
| `public_dir` | a directory you serve over HTTP(S) | your server, public URL |

Settings for each option are in `.env.example`. Results always come back in
the Serper lens format the model was trained on.

No weights are downloaded at run time (`HF_HUB_OFFLINE=1`).

</details>

## Inference settings

| Setting | Default |
| :--- | :--- |
| Decoding | Greedy (`temperature: 0`) |
| Total&nbsp;token&nbsp;budget | 262,144, including prompt and generation |
| Per&#8209;turn&nbsp;generation | Up to 8,192 tokens |
| Model&nbsp;calls | Up to 20; closure begins after 18 calls |
| Tool&nbsp;calls&nbsp;per&nbsp;turn | Up to 8, executed sequentially |
| Sample&nbsp;time&nbsp;budget | 7,200 seconds, with 180 seconds reserved for closure |
| First&#8209;turn&nbsp;video | Up to 2 fps, at most 2,048 frames, width ≤ 896 px |
| Python&nbsp;sandbox | No network or direct GPU access; 512 MB memory, 1 CPU, 128-process limit |

The first turn uses a lightweight video proxy. Video helpers operate on the **original source video**. The agent stops at its first `\boxed{...}` answer; budget-triggered closure uses a reminder followed, if needed, by a prefilled answer turn. See [configs/videopkg-2b.yaml](https://github.com/HKU-MMLab/VideoPkg/blob/main/configs/videopkg-2b.yaml) for exact limits and behavior.

<details>
<summary><b>Output files and completion status</b></summary>

| File | Contents |
|---|---|
| `results.jsonl` | one summary line per sample |
| `run_manifest.json` | effective config (API keys redacted), tool environment, unavailable tools |
| `<id>/result.json` | `id`, `status`, `answer`, `finish_reason`, `error`, plus tool statuses, helper calls and failures, `completion_origin`, counts, wall time |
| `<id>/trace.jsonl` | `sample_start`, every `model_call` (text, usage, finish reason, timing), every `tool_call` (name, arguments, status, output summary, media refs, timing), closure events, `sample_end` |
| `<id>/artifacts/` | every image / video that was published back into the model context |
| `<id>/messages.json` | the full conversation (media replaced by artifact refs) |
| `<id>/sandbox_cell/` | python cells, produced files and `package_trace.json` (one record per VideoPkg helper call) |

`status`: `completed`; `completed_degraded` (answer produced with tool or service errors); `no_answer` (no `\boxed{}` answer, even after closure);
`error` (the run itself failed: bad video, model server down, …; see `error`).
`finish_reason`: `answer` or the budget that triggered the closure
(`turn_budget`, `context_budget`, `time_budget`, `generation_timeout`, …).

</details>

## Repository Layout

```text
VideoPkg/
├── configs/        Inference settings and system prompts
├── schemas/        Tool definitions shown to the agent
├── src/
│   ├── videopkg_infer/   Agent loop, model client, CLI, and Python API
│   └── cavh/             Sandbox bridge, video helpers, experts, and web tools
├── models/         Downloaded model and perception expert weights
├── docker/         Sandbox Dockerfile and downloaded image archive
├── env/            Conda environments and pinned dependencies
├── scripts/        Serving, sandbox setup, and expert downloads
├── examples/       Questions, recorded trajectories, and run scripts
└── assets/         README figures
```

## Data

**Coming Soon.** Training data and teacher trajectories for video understanding and video deep research will be released here.

## Paper

**VideoPkg: Bringing Code-as-Action to Small Video Agents**

The paper introduces the helper package and CAVH, describes teacher-trajectory construction with correctness and evidence-grounding filtering, and studies SFT and RL for a 2B video agent. It compares structured tool calling, Python-only execution, and Python with VideoPkg, and analyzes learning from failed interactions and computations beyond predefined helpers.

**arXiv: coming soon.** The paper link and BibTeX citation will be added here when the preprint is available.

## License

VideoPkg code and VideoPkg-2B are released under the **[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)**.
