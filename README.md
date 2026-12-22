# Master Your Padel: episode pipeline
Builds a finished 1080 x 1920 Reel, cover and script from one text file. Runs on an ordinary computer with no paid services.

    pip install -r requirements.txt        # ffmpeg is also needed
    # restore assets/ (see assets/README.md)
    python3 produce.py ep01_bandeja        # audio, video, cover, script, then quality checks
    python3 produce.py ep01_bandeja cover  # or any single step

Results go to `output/<episode>/`.

## Making another episode
Copy `episodes/ep01_bandeja/` and edit `episode.yaml`:
- **scenes**: duration, narration text, titles, sound effects and shots
- **shots**: `photo` (a still with depth and camera movement), `footage` (video with optional court graphics), `court` (tactical board with ball flight)
- **graphics**: `label`, `line`, `ring` and `arc`, placed in the photo's own pixels so they follow the player
- **cover**: photo, framing and text

`brand/brand.yaml` holds the name, colours, fonts, logo, narrator voice and pronunciation fixes for every episode.
Nothing here publishes to Instagram.
