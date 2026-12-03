# Examples

Four questions from long-video benchmarks that VideoPkg-2B answers correctly.
`trajectories/` holds the run recorded with this release (vLLM 0.25, greedy
decoding, real Serper / Jina web search), so you can read what the model did
without running anything.

| Benchmark | Video | Question | Answer |
| :--- | :--- | :--- | :--- |
| LVBench | Figure skating<br><sub>73&nbsp;min</sub> | Which country's athletes are the two protagonists? | C&nbsp;(Canada) |
| LVBench | Cartoon<br><sub>74&nbsp;min</sub> | What color is the bow tie on Miss Mantis's chest? | B&nbsp;(black) |
| LongVideoBench | Cooking talk with subtitles<br><sub>19&nbsp;min</sub> | Shape of the plate in the picture shown while a given subtitle line is spoken? | B&nbsp;(circle) |
| VideoDR | 4K travel vlog<br><sub>10&nbsp;min</sub> | In which year was the railway line of the train to the city centre completed? | 1998 |

## What the trajectories show

The first turn shows the model a 2 fps proxy of the whole video (at most 2048
frames, width ≤ 896). Every tool works on the original video, so the model
finds the moment in the proxy and then looks at it at full resolution.

* **`lvbench_4303`** (4 model calls). The model picks two moments with a score
  banner from the 73-minute proxy (210 s and 885 s) and crops them; the first
  crops miss the banner. It then asks `locate_in_frame` (Grounding-DINO) for
  "the on-screen graphic banner", passes the returned box straight to
  `crop_frame`, and reads `CAN – Tessa VIRTUE / Scott MOIR`.
* **`lvbench_778`** (4 model calls). The model jumps to 38:30 of a 74-minute
  cartoon, grounds "the green mantis character" with `locate_in_frame`, crops
  the chest at full resolution (black bow tie), and checks two neighbouring
  frames before answering.
* **`longvideobench_vEy6tcU6eLU_1`** (5 model calls). The subtitle line is
  located in the time-aligned transcript (~590 s). The model crops the food
  picture at that moment ("Palak Paneer! (Try it!)" on a round white plate) and
  re-checks 588 / 590 / 592 s so the picture is on screen while the line is said.
* **`videodr_222`** (3 model calls). The model finds the platform at 485 s of
  the vlog, crops the sign from the 4K original (`往市區 2 → to city`, with the
  line diagram Tsing Yi – Kowloon – Hong Kong and the airport), identifies the
  MTR Airport Express, runs two web searches in parallel and answers 1998
  (opened 6 July 1998), citing the sources.

Each directory has `result.json` (answer, status, tool statistics),
`trace.jsonl` (every model call and tool call with timing), `messages.json` (the
conversation, media replaced by references) and `artifacts/` (the images the
model was shown). Paths in them are relative to the release root.

## Running them

```bash
python examples/fetch_videos.py           # yt-dlp + ffmpeg; writes examples/videos/
CUDA_VISIBLE_DEVICES=0 PORT=8000 scripts/serve_vllm.sh      # serving env
examples/run_existing_server.sh                             # inference env
```

or `examples/run_local_vllm.sh` (starts vLLM, runs, stops it), or
`python examples/python_api.py`. `videodr_222` needs the web keys in `.env`.

`samples.jsonl` contains the example questions, subtitles, and system prompt indices.
`videos.json` lists the source URLs and SHA-256 hashes of the videos used for the
recorded trajectories. Download the videos with `python examples/fetch_videos.py`,
then run the examples using the commands above. Source videos belong to their
respective owners; the benchmarks' terms apply.
