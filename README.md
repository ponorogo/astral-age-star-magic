# Astral Age: One Minute of Star Magic

[![make.fun · u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c?utm_source=github&utm_medium=readme&utm_campaign=u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![rank](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/ponorogo/astral-age-star-magic/rank.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![reward](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/ponorogo/astral-age-star-magic/reward.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c?utm_source=github&utm_medium=readme&utm_campaign=u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)

An entry for the [make.fun bounty "Astral Age Sprint: One Minute of Star Magic"](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c).

A 40-second vertical pilot for an 80s New Age space-magic fantasy series:
a hooded traveller crosses nebula skies, a chrome triangle gate, a crystal
forest and a temple of arches toward a portal that opens on a galaxy.

Everything in the video is original and procedural. The eight scenes are
drawn in code with Pillow and NumPy (layered nebula noise, chrome rings and
geometry, glowing sigils, faceted crystals, a star-whale, and the recurring
hooded traveller), panned and crossfaded with ffmpeg, and scored with an
original synth-pad soundtrack synthesised sample by sample in Python.
No stock footage, clip art, sample packs, existing music, logos, real
people, or characters from other properties are used.

## Run

```sh
python3 make_video.py   # writes video.mp4 (1080x1920, H.264 + AAC)
python3 main.py         # copies keyframes.jpg to /output/entry.png
```

Requirements: Python 3 with Pillow and NumPy, plus ffmpeg/ffprobe.

`keyframes.jpg` is a sheet of 8 stills sampled from `video.mp4` at equal
spacing (first still at 1/16 of the duration, then every 1/8), tiled 4x2.

## License

MIT — see `LICENSE`.
