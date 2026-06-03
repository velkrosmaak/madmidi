# madmidi

**madmidi** is a generative patch explorer for the Korg microKORG synthesizer. It automatically randomizes MIDI CC and NRPN parameters, records the resulting audio, and stores everything in a SQLite database so you can easily browse and recreate your favorite generated sounds.

## Features

- **Full Parameter Randomization:** Controls all documented CC and NRPN parameters.
- **Audio Capture:** Automatically records a note press and the release tail.
- **Musical Constraints:** Includes a `--musical` flag to keep randomization within useful scales and envelope ranges.
- **Vocoder Support:** Optional `--include-vocoder` flag to toggle vocoder-specific parameters.
- **SQLite Database:** Stores patch settings alongside file paths for easy retrieval.
- **ASCII Waveforms:** Displays a visual representation of the recorded audio in the terminal.
- **Web Explorer:** A Flask-based browser to visually audit and download your patches.

## Requirements

- Python 3.8+
- PortAudio (for `sounddevice`)
- A microKORG connected via MIDI and Audio

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run the script to start generating patches:

```bash
python madmidi.py --count 10 --musical
```

### Options

- `--musical`: Force "musically safe" values (octaves, fifths, snappy envelopes).
- `--include-vocoder`: Include vocoder parameters (off by default to avoid silence).
- `--gap`: Set the delay between recording patches.