# Voice references

This folder holds recordings of one real person's voice: the author, Vishnu. They are used to condition the local
text-to-speech model so the films are narrated in his voice.

## What is tracked

| Path | Contents |
| --- | --- |
| `vishnu_emotions/01_excited_thrilled.wav` + `.txt` | reference clip and its verbatim transcript |
| `vishnu_emotions/02_warm_nostalgic.wav` + `.txt` | same |
| `vishnu_emotions/03_playful_amused.wav` + `.txt` | same |
| `vishnu_emotions/04_tense_fearful_excitement.wav` + `.txt` | same |
| `vishnu_emotions/raw_combined.wav` | the single take the four clips were cut from |
| `creator_*/*.json` | manifests only (transcripts, quality scores, training metadata) |

Each `.wav` must stay with its `.txt`. The model conditions on both.

## What is not tracked

The other reference clips (`creator_dji_mic/`, `creator_field_emotions_v083/`, `creator_youtube_*/` audio) and the
fine-tuned voice adapters (`*.safetensors`, about 42 MB each) exist only on the author's machine. `.gitignore` blocks
`*.wav` and `*.safetensors`; the four emotion clips above were added on purpose with `git add -f`.

Tests that need the untracked clips skip on a fresh clone.

## Biometric data notice

A voice recording identifies a person and can be used to imitate them. These files are public because the author chose
to publish them with this project, for this project.

- Do not use them to clone, imitate or impersonate the author's voice anywhere else.
- Do not add recordings of anyone else's voice to this folder without their clear consent.
- No license in this repository grants rights to these recordings.

To the author: publishing is hard to undo. Git history, forks and caches keep copies even if the files are deleted
later. If you ever want them withdrawn, removing them needs a history rewrite and will not reach existing clones.
