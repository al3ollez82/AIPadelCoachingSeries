# Episode 01 production report: The Perfect Bandeja

**Status:** pilot rendered and playable, waiting for Coach Ali's review. Not published.

## How it was made
Coach Ali is shown in their own photographs, not a generated likeness. Five photos form a real sequence: ready, shoulder turn, racket up, strike, follow-through. The player is cut out from the court in most shots so the camera can move through the scene with depth. Licensed footage, a tactical court drawn to regulation size, narration, music and subtitles complete the edit.

| Job | Tool | Cost |
|---|---|---|
| Player cut-outs | BiRefNet, run locally | 0 |
| Narration | Kokoro voice `af_heart`, run locally. Not a clone of anyone | 0 |
| Footage, music, ball sounds | Adobe Stock free collection, through the connected Adobe account | 0 |
| Editing, graphics, render | Python, OpenCV, FFmpeg | 0 |
| **Total** | | **0** |

## Production options compared
| Option | Movement | Technique risk | Cost for one episode |
|---|---|---|---|
| **Real photos with depth (used)** | Camera, ball and graphics move; the body is still | Low: real positions | 0 |
| AI video from the photos | Full body movement | High: rackets, hands and swing path can be wrong; every clip needs review | Estimate: 25 s of clips at 3 takes each is 75 s, about $9 (Veo 3.1 Fast, $0.12/s) to $30 (Veo 3.1, $0.40/s) |
| Phone footage of Coach Ali | Full body movement | Lowest | 0 plus filming time |

Prices are August 2026 figures from https://invideo.io/blog/ai-video-model-pricing and should be rechecked before buying.

## Quality checks
Automatic, all passed: 1080 x 1920, H.264, AAC, 40.00 s, all 1,200 frames decode, no black frames or borders, -14.0 LUFS, cover size. A speech recogniser understood 57 of 60 narration words in the final mix; the three misses were "to", "padel" and "bandeja".

By eye, on still frames: faces, hands and rackets are intact, text stays clear of Instagram's side buttons and lower controls, and the cover text sits inside the 3:4 profile crop.

Not checked: nobody has listened to the voice, music or pronunciation by ear.

## Coach Ali must verify
1. **The strike photo (GJ3A1600).** Is this a bandeja, or a smash? The ball is above head height and the back leg is kicking. Published guidance puts bandeja contact at [eye](https://ltapadel.org.uk/play/padel-tips-and-techniques/overheads-bandeja-and-the-smash/) to [forehead](https://thepadelschool.com/padel-tips/the-bandeja-in-padel) height. The reel makes no contact-height claim for this reason.
2. **Ball movement before the strike (13 to 15 s).** The ball is the real one from the photo, but its slow-motion arrival is animated.
3. **Tactical board (18 to 23 s).** The cross-court target and ball flight are illustrations. The LTA guidance supports landing past the service line; the exact corner is a creative choice.
4. **Net zone (26 to 30 s).** Drawn 0.9 to 3.2 m from the net as an illustration.

"Turn your shoulders", "racket up early", "finish across the body" and "recover to the net" follow the two guides linked above.

## Limitations
- Coach Ali's body does not move within a shot. This does not meet the brief's request for a full-motion demonstration.
- The photos are from an outdoor night court, not an indoor academy.
- Adidas and HEAD marks, and faint "PADEL COURT" lettering on the glass, are visible.
- The person in the drone clip is a stock player, not Coach Ali.
- Two photos are black and white, so those shots have a cool monochrome look.
- The wordmark is temporary type, not a logo.

## Recommended improvements
1. Add the official logo and colours in `brand/brand.yaml`.
2. Test AI movement on one shot before paying for a whole episode.
3. Build a photo library of 5 to 8 positions per stroke for future episodes.
