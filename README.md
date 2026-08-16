# madmidi

**madmidi** is a generative patch explorer for the Korg microKORG synthesizer. It automatically randomizes MIDI CC and NRPN parameters, records the resulting audio, and stores everything in a SQLite database so you can easily browse, listen to, and recreate your favorite generated sounds.

---

## Features

- **Full Parameter Randomization:** Controls all documented CC and NRPN parameters on the microKORG.
- **Audio Capture:** Automatically records note presses and release tails as `.wav` files.
- **Musical Constraints:** Optional `--musical` flag to constrain values to harmonic intervals and practical envelope ranges.
- **Vocoder Support:** Optional `--include-vocoder` flag to enable vocoder-specific parameters and external input routing.
- **Automatic Category Subfolders:** Automatically saves recordings into category-specific subfolders (`recordings/bass/`, `recordings/pad/`, `recordings/pluck_stab/`, `recordings/lead/`, `recordings/sfx_noise/`).
- **Retrospective Database & File Migration:** Automatically reorganizes existing `.wav` recordings on disk into their respective category subfolders and updates database paths upon launch.
- **Auto-Initializing SQLite Database:** Automatically creates `microkorg_patches.db` with the correct schema if it doesn't exist yet and retroactively classifies un-categorized patches.
- **Cross-Platform Compatibility:** Full Windows, macOS, and Linux support (path normalization and Python 3.7+ compatibility).
- **ASCII Waveforms:** Displays a visual ASCII representation of recorded audio directly in the terminal.
- **Web Explorer & Live Feed App:** Includes `flask_app.py`, a sleek web dashboard to filter by archetype, preview waveforms, listen to recordings, stream newly generated patches in real-time, and send patches directly back to your synth over MIDI.

---

## Requirements & Dependencies

- **Python:** 3.7+
- **System Dependencies:**
  - **macOS:** `brew install portaudio`
  - **Linux:** `sudo apt install libportaudio2`
  - **Windows:** PortAudio is automatically bundled with `sounddevice` binaries.

All Python library dependencies are listed in [`requirements.txt`](file:///Users/velkrosmaak/Documents/code/madmidi/requirements.txt):
- `mido` & `python-rtmidi` (MIDI port communication)
- `sounddevice`, `numpy`, `scipy` (Audio recording and signal processing)
- `rich` (Terminal formatting and UI)
- `flask`, `matplotlib` (Web explorer & waveform generation)

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Usage

### 1. Generating Patches (`madmidi.py`)

Run the script to start generating and recording patches:

```bash
python madmidi.py --count 10 --musical
```

#### Command-Line Arguments (`madmidi.py`)

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `-h`, `--help` | Flag | N/A | Show help message and exit. |
| `--midi-device` | `int` | `None` | MIDI output device index (run `--list-devices` to list numbered MIDI ports). |
| `--midi-port` | `str` | `None` (first available) | Name of the MIDI output port (partial match allowed, e.g., `--midi-port microKORG`). |
| `--midi-channel` | `int` | `1` | MIDI channel (1–16). |
| `--audio-device` | `int` | `None` (system default) | Audio input device index (run `--list-devices` to list numbered audio inputs). |
| `--sample-rate` | `int` | `44100` | Audio recording sample rate (Hz). |
| `--audio-channels` | `int` | `1` | Audio input channel count (`1` = mono, `2` = stereo). |
| `--output-dir` | `str` | `recordings` | Directory path where `.wav` audio recordings are saved. |
| `--db-path` | `str` | `microkorg_patches.db` | Path to the SQLite database file (located automatically in the script directory by default). |
| `--num-params` | `int` | `None` (all) | Number of parameters to randomise (1-69). Defaults to all available parameters. |
| `--count` | `int` | `0` (infinite loop) | Number of patches to generate before stopping. |
| `--gap` | `float` | `1.0` | Delay in seconds between generating consecutive patches. |
| `--seed` | `int` | `None` | Seed value for random number generator to allow reproducible patch sets. |
| `--include-vocoder` | Flag | `False` | Include vocoder parameters and 'Audio In' OSC1 waveform (off by default to prevent silent patches). |
| `--musical` | Flag | `False` | Constrain randomization to musically safe ranges (octaves, fifths, snappy envelopes). |
| `--list-devices` | Flag | `False` | Print numbered tables of available MIDI output ports and Audio input devices, then exit. |

---

### 2. Web Explorer (`flask_app.py`)

To visually inspect saved patches, view waveforms, play back audio, and trigger MIDI dumps back to your microKORG:

```bash
python flask_app.py
```

Then open your browser to [http://127.0.0.1:5001](http://127.0.0.1:5001).

---

## Recent Improvements

- **Database Auto-Creation:** If `microkorg_patches.db` is missing, both `madmidi.py` and `flask_app.py` automatically create it in the script directory with the required table schema.
- **Cross-Platform Path Resolution:** File and database paths use `os.path` normalization to work transparently on Windows, macOS, and Linux.
- **Type Annotation Fixes:** Fixed `TypeError: 'type' object is not subscriptable` when running under Python versions prior to 3.9 on Windows.