#!/usr/bin/env python3
"""
╔╦╗╦╔═╗╦═╗╔═╗╦╔═╔═╗╦═╗╔═╗  ╔═╗═╗ ╦╔═╗╦  ╔═╗╦═╗╔═╗╦═╗
║║║║║  ╠╦╝║ ║╠╩╗║ ║╠╦╝║ ╦  ║╣ ╔╩╦╝╠═╝║  ║ ║╠╦╝║╣ ╠╦╝
╩ ╩╩╚═╝╩╚═╚═╝╩ ╩╚═╝╩╚═╚═╝  ╚═╝╩ ╚═╩  ╩═╝╚═╝╩╚═╚═╝╩╚═

Generative patch explorer for the Korg microKORG synthesizer.
Randomises all CC and NRPN parameters, records audio, and stores
everything in a SQLite database so you can recreate any great patch.
"""

from __future__ import annotations
import argparse
import random
import sqlite3
import sys
import time
import threading
import datetime
import os
import shutil
import wave
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, List, Tuple

import mido
import numpy as np
import sounddevice as sd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
from rich.text import Text
from rich import box
from rich.columns import Columns
from rich.live import Live
from rich.layout import Layout
from rich.rule import Rule

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR             = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MIDI_CHANNEL   = 1       # 1-based; microKORG default
DEFAULT_MIDI_PORT      = None    # None = first available
DEFAULT_AUDIO_DEVICE   = None    # None = system default
DEFAULT_SAMPLE_RATE    = 44100
DEFAULT_CHANNELS       = 1
DEFAULT_OUTPUT_DIR     = "recordings"
DEFAULT_DB_PATH        = os.path.join(SCRIPT_DIR, "microkorg_patches.db")
NOTE_ON_DURATION       = 3.0     # seconds
TAIL_DURATION          = 3.0     # seconds
CC_SEND_DELAY          = 0.015   # seconds between CC messages (don't flood)
NRPN_SEND_DELAY        = 0.020   # seconds between NRPN clusters

console = Console()

# ─────────────────────────────────────────────────────────────────────────────
# microKORG MIDI CC PARAMETER TABLE
# Source: official MIDI Implementation Rev 1.4 + midi.guide
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CCParam:
    name: str
    cc: int
    min_val: int = 0
    max_val: int = 127
    description: str = ""
    centered: bool = False   # centre = 64 is neutral

MICROKORG_CC_PARAMS = [
    # Pitch / Performance
    CCParam("Portamento",           5,   description="Portamento time"),
    CCParam("Amp Level",            7,   description="Overall amp level"),
    CCParam("Panpot",              10,   description="Pan position", centered=True),
    CCParam("Mod FX LFO Speed",    12,   description="Modulation FX LFO rate"),
    CCParam("Delay Time",          13,   description="Delay FX time"),
    CCParam("OSC1 Control 1",      14,   description="OSC1 waveform control 1"),
    CCParam("OSC1 Control 2",      15,   description="OSC1 waveform control 2 / DWGS wave"),
    # OSC2
    CCParam("OSC2 Semitone",       18,   description="OSC2 semitone offset"),
    CCParam("OSC2 Tune",           19,   description="OSC2 fine tune", centered=True),
    # Mixer
    CCParam("OSC1 Level",          20,   description="OSC1 mix level"),
    CCParam("OSC2 Level",          21,   description="OSC2 mix level"),
    CCParam("Noise Level",         22,   description="Noise generator level"),
    # Filter EG
    CCParam("Filter EG Attack",    23,   description="Filter EG attack time"),
    CCParam("Filter EG Decay",     24,   description="Filter EG decay time"),
    CCParam("Filter EG Sustain",   25,   description="Filter EG sustain level"),
    CCParam("Filter EG Release",   26,   description="Filter EG release time"),
    # LFO1
    CCParam("LFO1 Frequency",      27,   description="LFO1 rate"),
    # Patch intensities (centred: 64 = zero modulation)
    CCParam("Patch1 Intensity",    28,   description="Virtual patch 1 intensity", centered=True),
    CCParam("Patch2 Intensity",    29,   description="Virtual patch 2 intensity", centered=True),
    CCParam("Patch3 Intensity",    30,   description="Virtual patch 3 intensity", centered=True),
    CCParam("Patch4 Intensity",    31,   description="Virtual patch 4 intensity", centered=True),
    # Amp EG
    CCParam("Amp EG Sustain",      70,   description="Amp EG sustain level"),
    CCParam("Filter Resonance",    71,   description="Filter resonance / Q"),
    CCParam("Amp EG Release",      72,   description="Amp EG release time"),
    CCParam("Amp EG Attack",       73,   description="Amp EG attack time"),
    CCParam("Filter Cutoff",       74,   description="Filter cutoff frequency"),
    CCParam("Amp EG Decay",        75,   description="Amp EG decay time"),
    CCParam("LFO2 Frequency",      76,   description="LFO2 rate"),
    CCParam("OSC1 Wave",           77,   description="OSC1 waveform (0-15:Saw 16-31:Sq 32-47:Tri 48-63:Sin 64-79:Vox 80-95:DWGS 96-111:Noise 112-127:AudioIn)"),
    CCParam("OSC2 Wave",           78,   description="OSC2 waveform (0-42:Saw 43-85:Square 86-127:Tri)"),
    CCParam("Filter EG Intensity", 79,   description="Filter EG modulation depth", centered=True),
    CCParam("OSC2 Mod",            82,   description="OSC mod (0-31:Off 32-63:Ring 64-95:Sync 96-127:RingSync)"),
    CCParam("Filter Type",         83,   description="Filter type (0-31:-24LPF 32-63:-12LPF 64-95:-12BPF 96-127:-12HPF)"),
    CCParam("LFO1 Wave",           87,   description="LFO1 waveform (0-31:Saw 32-63:Square 64-95:Tri 96-127:S/H)"),
    CCParam("LFO2 Wave",           88,   description="LFO2 waveform (0-31:Saw 32-63:Square(+) 64-95:Sin 96-127:S/H)"),
    CCParam("Sync Control",        90,   description="MIDI clock sync (0-63:Off 64-127:On)"),
    CCParam("Distortion",          92,   description="Distortion on/off (0-63:Off 64-127:On)"),
    CCParam("Mod FX Depth",        93,   description="Modulation FX depth"),
    CCParam("Delay Depth",         94,   description="Delay FX depth"),
    CCParam("Timbre Select",       95,   description="Timbre select (0:T1 1:T1&T2 2+:T2)"),
]

# ─────────────────────────────────────────────────────────────────────────────
# microKORG NRPN PARAMETER TABLE
# Source: official MIDI Implementation Rev 1.4
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class NRPNParam:
    name: str
    msb: int
    lsb: int
    min_val: int = 0
    max_val: int = 127
    description: str = ""

MICROKORG_NRPN_PARAMS = [
    # Arpeggiator
    NRPNParam("Arpeggio On/Off",          0x00, 0x02, 0,  127, "0-63:Off 64-127:On"),
    NRPNParam("Arpeggio Octaves",         0x00, 0x03, 0,    3, "0-3 = 1-4 octaves"),
    NRPNParam("Arpeggio Latch",           0x00, 0x04, 0,  127, "0-63:Off 64-127:On"),
    NRPNParam("Arpeggio Type",            0x00, 0x07, 0,  127, "0-21:Up 22-42:Down 43-63:Alt1 64-85:Alt2 86-106:Random 107-127:Trigger"),
    NRPNParam("Arpeggio Gate",            0x00, 0x0A, 0,  127, "Maps 0-127 to gate values 0-100"),
    # Virtual patch sources (Synth mode)
    NRPNParam("Patch1 Source",            0x04, 0x00, 0,  127, "0-15:EG1 16-31:EG2 32-47:LFO1 48-63:LFO2 64-79:Velocity 80-95:KBD 96-111:PBend 112-127:Mod"),
    NRPNParam("Patch2 Source",            0x04, 0x01, 0,  127, "As above"),
    NRPNParam("Patch3 Source",            0x04, 0x02, 0,  127, "As above"),
    NRPNParam("Patch4 Source",            0x04, 0x03, 0,  127, "As above"),
    # Virtual patch destinations
    NRPNParam("Patch1 Destination",       0x04, 0x08, 0,  127, "0-15:Pitch 16-31:OSC2pitch 32-47:OSC1ctrl1 48-63:NoiseLevel 64-79:Cutoff 80-95:Amp 96-111:Pan 112-127:LFO2freq"),
    NRPNParam("Patch2 Destination",       0x04, 0x09, 0,  127, "As above"),
    NRPNParam("Patch3 Destination",       0x04, 0x0A, 0,  127, "As above"),
    NRPNParam("Patch4 Destination",       0x04, 0x0B, 0,  127, "As above"),
    # Vocoder band levels (useful to randomise for interesting vocoder textures)
    NRPNParam("Vocoder Band1 Level",      0x04, 0x10, 0,  127, "Vocoder channel 1 level"),
    NRPNParam("Vocoder Band2 Level",      0x04, 0x12, 0,  127, "Vocoder channel 2 level"),
    NRPNParam("Vocoder Band3 Level",      0x04, 0x14, 0,  127, "Vocoder channel 3 level"),
    NRPNParam("Vocoder Band4 Level",      0x04, 0x16, 0,  127, "Vocoder channel 4 level"),
    NRPNParam("Vocoder Band5 Level",      0x04, 0x18, 0,  127, "Vocoder channel 5 level"),
    NRPNParam("Vocoder Band6 Level",      0x04, 0x1A, 0,  127, "Vocoder channel 6 level"),
    NRPNParam("Vocoder Band7 Level",      0x04, 0x1C, 0,  127, "Vocoder channel 7 level"),
    NRPNParam("Vocoder Band8 Level",      0x04, 0x1E, 0,  127, "Vocoder channel 8 level"),
    # Vocoder band pans
    NRPNParam("Vocoder Band1 Pan",        0x04, 0x20, 0,  127, "Vocoder channel 1 pan (64=centre)"),
    NRPNParam("Vocoder Band2 Pan",        0x04, 0x22, 0,  127, "Vocoder channel 2 pan"),
    NRPNParam("Vocoder Band3 Pan",        0x04, 0x24, 0,  127, "Vocoder channel 3 pan"),
    NRPNParam("Vocoder Band4 Pan",        0x04, 0x26, 0,  127, "Vocoder channel 4 pan"),
    NRPNParam("Vocoder Band5 Pan",        0x04, 0x28, 0,  127, "Vocoder channel 5 pan"),
    NRPNParam("Vocoder Band6 Pan",        0x04, 0x2A, 0,  127, "Vocoder channel 6 pan"),
    NRPNParam("Vocoder Band7 Pan",        0x04, 0x2C, 0,  127, "Vocoder channel 7 pan"),
    NRPNParam("Vocoder Band8 Pan",        0x04, 0x2E, 0,  127, "Vocoder channel 8 pan"),
]

# ─────────────────────────────────────────────────────────────────────────────
# DATABASE
def classify_patch(cc_dict: dict) -> str:
    """Auto-categorize a patch into an archetype based on CC parameter values."""
    def g(key, cc_num):
        val = cc_dict.get(key)
        if val is None:
            val = cc_dict.get(cc_num)
        return val if val is not None else 64

    atk   = g("cc_ampeg_atk", 73)
    dec   = g("cc_ampeg_dec", 75)
    sus   = g("cc_ampeg_sus", 70)
    rel   = g("cc_ampeg_rel", 72)
    cut   = g("cc_filter_cut", 74)
    res   = g("cc_filter_res", 71)
    semi  = g("cc_osc2_semi", 18)
    noise = g("cc_noise_level", 22)
    delay = g("cc_delay_depth", 94)
    mod   = g("cc_modfx_depth", 93)
    lfo1  = g("cc_lfo1_freq", 27)

    scores = {
        "Bass": 0,
        "Pad": 0,
        "Pluck / Stab": 0,
        "Lead": 0,
        "SFX / Noise": 0
    }

    if semi < 55:             scores["Bass"] += 35
    if cut < 75:              scores["Bass"] += 25
    if atk < 30:              scores["Bass"] += 20
    if noise < 30:            scores["Bass"] += 10

    if atk > 35:              scores["Pad"] += 35
    if rel > 40:              scores["Pad"] += 25
    if sus > 45:              scores["Pad"] += 15
    if delay > 25 or mod > 25: scores["Pad"] += 15

    if atk < 15:              scores["Pluck / Stab"] += 30
    if dec < 50:              scores["Pluck / Stab"] += 25
    if sus < 35:              scores["Pluck / Stab"] += 25
    if rel < 40:              scores["Pluck / Stab"] += 15

    if cut > 60:              scores["Lead"] += 30
    if atk < 25:              scores["Lead"] += 25
    if sus > 55:              scores["Lead"] += 25
    if semi >= 55:            scores["Lead"] += 15

    if res > 80:              scores["SFX / Noise"] += 40
    if noise > 50:            scores["SFX / Noise"] += 30
    if lfo1 > 90:             scores["SFX / Noise"] += 20

    return max(scores, key=scores.get)


def get_category_slug(category: str) -> str:
    """Convert category string to URL/folder safe slug."""
    if not category:
        return "uncategorized"
    slug = category.lower().strip()
    return slug.replace(" / ", "_").replace("/", "_").replace(" ", "_")


def migrate_recordings_and_db(conn: sqlite3.Connection, base_dir: str):
    """
    Retrospectively organize audio files into category subfolders (e.g. recordings/pad/)
    and update DB filename records accordingly.
    """
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM patches").fetchall()

    for r in rows:
        row = dict(r)
        cat = row.get("category") or classify_patch(row)
        cat_slug = get_category_slug(cat)

        orig_filename = row.get("filename")
        if not orig_filename:
            continue

        basename = os.path.basename(orig_filename)
        recordings_root = os.path.join(base_dir, "recordings")
        target_dir = os.path.join(recordings_root, cat_slug)
        target_path = os.path.join(target_dir, basename)
        rel_target_path = os.path.join("recordings", cat_slug, basename)

        current_file_path = None
        candidate_paths = [
            orig_filename,
            os.path.join(base_dir, orig_filename),
            os.path.join(recordings_root, basename),
        ]
        for cand in candidate_paths:
            if cand and os.path.exists(cand) and not os.path.isdir(cand):
                current_file_path = cand
                break

        if current_file_path:
            norm_curr = os.path.normpath(os.path.abspath(current_file_path))
            norm_target = os.path.normpath(os.path.abspath(target_path))

            if norm_curr != norm_target:
                Path(target_dir).mkdir(parents=True, exist_ok=True)
                shutil.move(norm_curr, norm_target)

            conn.execute(
                "UPDATE patches SET filename = ?, category = ? WHERE id = ?",
                (rel_target_path, cat, row["id"])
            )
        else:
            conn.execute(
                "UPDATE patches SET category = ? WHERE id = ? AND (category IS NULL OR category = '')",
                (cat, row["id"])
            )

    conn.commit()


def init_db(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS patches (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp       TEXT    NOT NULL,
            filename        TEXT    NOT NULL,
            duration_sec    REAL    NOT NULL,
            midi_channel    INTEGER NOT NULL,
            category        TEXT,
            -- CC values (named columns for easy lookup)
            cc_portamento   INTEGER,
            cc_amp_level    INTEGER,
            cc_panpot       INTEGER,
            cc_modfx_speed  INTEGER,
            cc_delay_time   INTEGER,
            cc_osc1_ctrl1   INTEGER,
            cc_osc1_ctrl2   INTEGER,
            cc_osc2_semi    INTEGER,
            cc_osc2_tune    INTEGER,
            cc_osc1_level   INTEGER,
            cc_osc2_level   INTEGER,
            cc_noise_level  INTEGER,
            cc_filteg_atk   INTEGER,
            cc_filteg_dec   INTEGER,
            cc_filteg_sus   INTEGER,
            cc_filteg_rel   INTEGER,
            cc_lfo1_freq    INTEGER,
            cc_patch1_int   INTEGER,
            cc_patch2_int   INTEGER,
            cc_patch3_int   INTEGER,
            cc_patch4_int   INTEGER,
            cc_ampeg_sus    INTEGER,
            cc_filter_res   INTEGER,
            cc_ampeg_rel    INTEGER,
            cc_ampeg_atk    INTEGER,
            cc_filter_cut   INTEGER,
            cc_ampeg_dec    INTEGER,
            cc_lfo2_freq    INTEGER,
            cc_osc1_wave    INTEGER,
            cc_osc2_wave    INTEGER,
            cc_filteg_int   INTEGER,
            cc_osc2_mod     INTEGER,
            cc_filter_type  INTEGER,
            cc_lfo1_wave    INTEGER,
            cc_lfo2_wave    INTEGER,
            cc_sync_ctrl    INTEGER,
            cc_distortion   INTEGER,
            cc_modfx_depth  INTEGER,
            cc_delay_depth  INTEGER,
            cc_timbre_sel   INTEGER,
            -- NRPN values stored as JSON blob for flexibility
            nrpn_json       TEXT,
            -- Notes
            notes           TEXT
        )
    """)
    conn.commit()

    # Ensure category column exists in pre-existing DB tables
    try:
        conn.execute("ALTER TABLE patches ADD COLUMN category TEXT")
        conn.commit()
    except sqlite3.OperationalError:
        pass

    base_dir = os.path.dirname(os.path.abspath(path))
    migrate_recordings_and_db(conn, base_dir)

    return conn


def save_patch(conn: sqlite3.Connection, patch_data: dict):
    cc = patch_data["cc"]
    category = classify_patch(cc)
    conn.execute("""
        INSERT INTO patches (
            timestamp, filename, duration_sec, midi_channel, category,
            cc_portamento, cc_amp_level, cc_panpot, cc_modfx_speed,
            cc_delay_time, cc_osc1_ctrl1, cc_osc1_ctrl2, cc_osc2_semi,
            cc_osc2_tune, cc_osc1_level, cc_osc2_level, cc_noise_level,
            cc_filteg_atk, cc_filteg_dec, cc_filteg_sus, cc_filteg_rel,
            cc_lfo1_freq, cc_patch1_int, cc_patch2_int, cc_patch3_int,
            cc_patch4_int, cc_ampeg_sus, cc_filter_res, cc_ampeg_rel,
            cc_ampeg_atk, cc_filter_cut, cc_ampeg_dec, cc_lfo2_freq,
            cc_osc1_wave, cc_osc2_wave, cc_filteg_int, cc_osc2_mod,
            cc_filter_type, cc_lfo1_wave, cc_lfo2_wave, cc_sync_ctrl,
            cc_distortion, cc_modfx_depth, cc_delay_depth, cc_timbre_sel,
            nrpn_json, notes
        ) VALUES (
            :timestamp, :filename, :duration_sec, :midi_channel, :category,
            :cc_5, :cc_7, :cc_10, :cc_12,
            :cc_13, :cc_14, :cc_15, :cc_18,
            :cc_19, :cc_20, :cc_21, :cc_22,
            :cc_23, :cc_24, :cc_25, :cc_26,
            :cc_27, :cc_28, :cc_29, :cc_30,
            :cc_31, :cc_70, :cc_71, :cc_72,
            :cc_73, :cc_74, :cc_75, :cc_76,
            :cc_77, :cc_78, :cc_79, :cc_82,
            :cc_83, :cc_87, :cc_88, :cc_90,
            :cc_92, :cc_93, :cc_94, :cc_95,
            :nrpn_json, :notes
        )
    """, {
        "timestamp":   patch_data["timestamp"],
        "filename":    patch_data["filename"],
        "duration_sec": patch_data["duration_sec"],
        "midi_channel": patch_data["midi_channel"],
        "category":    category,
        **{f"cc_{p.cc}": cc.get(p.cc) for p in MICROKORG_CC_PARAMS},
        "nrpn_json":   patch_data["nrpn_json"],
        "notes":       patch_data.get("notes", ""),
    })
    conn.commit()

# ─────────────────────────────────────────────────────────────────────────────
# ASCII WAVEFORM
# ─────────────────────────────────────────────────────────────────────────────

def render_waveform(audio_path: str, width: int = 80, height: int = 10) -> str:
    """Render a rough ASCII waveform from a WAV file."""
    try:
        with wave.open(audio_path, "r") as wf:
            n_frames = wf.getnframes()
            n_ch     = wf.getnchannels()
            sw       = wf.getsampwidth()
            raw      = wf.readframes(n_frames)

        dtype = {1: np.int8, 2: np.int16, 4: np.int32}.get(sw, np.int16)
        samples = np.frombuffer(raw, dtype=dtype)
        if n_ch > 1:
            samples = samples[::n_ch]   # mono-ify

        # Normalise
        peak = np.abs(samples).max()
        if peak == 0:
            return "[dim]  (silence)[/dim]"
        samples = samples.astype(float) / peak

        # Downsample to width chunks
        chunk = max(1, len(samples) // width)
        peaks = []
        for i in range(width):
            seg = samples[i * chunk: (i + 1) * chunk]
            peaks.append(float(np.abs(seg).max()) if len(seg) else 0.0)

        # Build ASCII columns
        chars = " ▁▂▃▄▅▆▇█"
        rows  = []
        for row in range(height, 0, -1):
            line = ""
            threshold = row / height
            for p in peaks:
                if p >= threshold:
                    line += "█"
                elif p >= threshold - (1 / height):
                    idx = int((p - (threshold - 1 / height)) / (1 / height) * (len(chars) - 1))
                    line += chars[idx]
                else:
                    line += " "
            rows.append(line)

        # Add centre line
        centre_row = height // 2
        rows_out = []
        for i, r in enumerate(rows):
            if i == centre_row:
                rows_out.append("[dim]" + r + "[/dim]")
            else:
                rows_out.append("[cyan]" + r + "[/cyan]")

        rms = float(np.sqrt(np.mean(samples ** 2)))
        header = f"[bold]Peak: {peak:>7.0f}  RMS: {rms:.4f}  Samples: {len(samples):,}[/bold]"
        return header + "\n" + "\n".join(rows_out)

    except Exception as e:
        return f"[red]Waveform error: {e}[/red]"

# ─────────────────────────────────────────────────────────────────────────────
# MIDI HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def list_midi_ports():
    ins  = mido.get_input_names()
    outs = mido.get_output_names()
    return ins, outs


def send_cc(port, channel: int, cc: int, value: int):
    port.send(mido.Message("control_change", channel=channel - 1, control=cc, value=value))


def send_nrpn(port, channel: int, msb: int, lsb: int, value: int):
    """Send an NRPN message: CC99 (NRPN MSB), CC98 (NRPN LSB), CC6 (Data Entry MSB)."""
    ch = channel - 1
    port.send(mido.Message("control_change", channel=ch, control=99, value=msb))
    port.send(mido.Message("control_change", channel=ch, control=98, value=lsb))
    port.send(mido.Message("control_change", channel=ch, control=6,  value=value))


def note_on(port, channel: int, note: int = 60, velocity: int = 100):
    port.send(mido.Message("note_on", channel=channel - 1, note=note, velocity=velocity))


def note_off(port, channel: int, note: int = 60):
    port.send(mido.Message("note_off", channel=channel - 1, note=note, velocity=0))


def all_notes_off(port, channel: int):
    port.send(mido.Message("control_change", channel=channel - 1, control=123, value=0))

# ─────────────────────────────────────────────────────────────────────────────
# AUDIO RECORDING
# ─────────────────────────────────────────────────────────────────────────────

class AudioRecorder:
    def __init__(self, device, sample_rate: int, channels: int):
        self.device      = device
        self.sample_rate = sample_rate
        self.channels    = channels
        self._frames: list = []
        self._stream      = None
        self._recording   = False

    def _callback(self, indata, frames, time_info, status):
        if self._recording:
            self._frames.append(indata.copy())

    def start(self):
        self._frames    = []
        self._recording = True
        self._stream = sd.InputStream(
            device=self.device,
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="int16",
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> np.ndarray:
        self._recording = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        if self._frames:
            return np.concatenate(self._frames, axis=0)
        return np.zeros((0, self.channels), dtype=np.int16)

    def save_wav(self, audio: np.ndarray, path: str):
        with wave.open(path, "w") as wf:
            wf.setnchannels(self.channels)
            wf.setsampwidth(2)  # int16
            wf.setframerate(self.sample_rate)
            wf.writeframes(audio.tobytes())

# ─────────────────────────────────────────────────────────────────────────────
# PATCH RANDOMISER
# ─────────────────────────────────────────────────────────────────────────────

TOTAL_PARAMS = len(MICROKORG_CC_PARAMS) + len(MICROKORG_NRPN_PARAMS)


def randomise_patch_params(
    num_params: Optional[int] = None,
    include_vocoder: bool = False,
    musical: bool = False
) -> Tuple[Dict[int, int], List[Tuple[int, int, int, str]]]:
    """Randomise CC & NRPN parameters, optionally limited to num_params count."""
    eligible_ccs = list(MICROKORG_CC_PARAMS)
    eligible_nrpns = [
        p for p in MICROKORG_NRPN_PARAMS
        if include_vocoder or "Vocoder" not in p.name
    ]

    all_eligible = [("cc", p) for p in eligible_ccs] + [("nrpn", p) for p in eligible_nrpns]

    if num_params is not None and 1 <= num_params < len(all_eligible):
        selected_indices = set(random.sample(range(len(all_eligible)), num_params))
        selected_cc_names = {all_eligible[i][1].name for i in selected_indices if all_eligible[i][0] == "cc"}
        selected_nrpn_names = {all_eligible[i][1].name for i in selected_indices if all_eligible[i][0] == "nrpn"}
    else:
        selected_cc_names = {p.name for p in eligible_ccs}
        selected_nrpn_names = {p.name for p in eligible_nrpns}

    cc_values = {}
    for p in eligible_ccs:
        if p.name not in selected_cc_names:
            continue
        v = random.randint(p.min_val, p.max_val)
        if p.cc == 7:
            v = random.randint(80, 127)
        elif p.cc == 95:
            v = random.choice([0, 0, 0, 1, 2])
        elif p.cc == 90:
            v = random.randint(0, 63)
        elif p.cc == 77 and not include_vocoder:
            v = random.randint(0, 111)

        if musical:
            if p.cc == 18:
                v = random.choice([40, 52, 57, 64, 71, 76, 88])
            elif p.cc == 19:
                v = random.randint(58, 70)
            elif p.cc == 74:
                v = max(v, 45)
            elif p.cc == 71:
                v = min(v, 85)
            elif p.cc == 73:
                v = min(v, 40)
            elif p.cc == 72:
                v = max(v, 20)

        cc_values[p.cc] = v

    nrpn_values = []
    for p in eligible_nrpns:
        if p.name not in selected_nrpn_names:
            continue
        v = random.randint(p.min_val, p.max_val)
        if musical:
            if "Gate" in p.name:
                v = max(v, 40)
        nrpn_values.append((p.msb, p.lsb, v, p.name))

    return cc_values, nrpn_values


def randomise_cc_params(include_vocoder: bool = False, musical: bool = False) -> Dict[int, int]:
    """Return a dict of {cc_number: random_value} for all CC params."""
    cc_vals, _ = randomise_patch_params(include_vocoder=include_vocoder, musical=musical)
    return cc_vals


def randomise_nrpn_params(include_vocoder: bool = False, musical: bool = False) -> List[Tuple]:
    """Return list of (msb, lsb, value, name) tuples."""
    _, nrpn_vals = randomise_patch_params(include_vocoder=include_vocoder, musical=musical)
    return nrpn_vals

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING HELPERS
# ─────────────────────────────────────────────────────────────────────────────

SECTION_COLORS = {
    "OSC":     "bright_cyan",
    "Filter":  "bright_yellow",
    "Amp":     "bright_green",
    "LFO":     "bright_magenta",
    "Patch":   "bright_blue",
    "Delay":   "orange1",
    "Mod":     "orchid",
    "Arp":     "gold1",
    "Vocoder": "steel_blue1",
    "Other":   "grey74",
}

def param_color(name: str) -> str:
    for key, col in SECTION_COLORS.items():
        if key.lower() in name.lower():
            return col
    return "grey74"


def cc_section(cc: int) -> str:
    if cc in (5,): return "Pitch"
    if cc in (7, 10, 92): return "Amp"
    if cc in (12, 13, 93, 94): return "Mod/Delay"
    if cc in (14, 15, 77, 78, 18, 19, 20, 21, 22, 82): return "OSC"
    if cc in (23, 24, 25, 26, 79, 71, 74, 83): return "Filter"
    if cc in (70, 72, 73, 75): return "Amp EG"
    if cc in (27, 76, 87, 88): return "LFO"
    if cc in (28, 29, 30, 31): return "Patch"
    return "Other"


def build_cc_table(cc_values: dict) -> Table:
    t = Table(box=box.SIMPLE, show_header=True, header_style="bold bright_white",
              title="[bold]CC Parameters[/bold]", title_style="bright_white",
              expand=True)
    t.add_column("CC#", style="dim", width=4)
    t.add_column("Parameter", width=22)
    t.add_column("Value", justify="right", width=5)
    t.add_column("Bar", width=30)
    t.add_column("Section", width=10)

    for p in MICROKORG_CC_PARAMS:
        if p.cc not in cc_values:
            continue
        v   = cc_values[p.cc]
        bar = "█" * int(v / 127 * 28)
        col = param_color(p.name)
        t.add_row(
            str(p.cc),
            f"[{col}]{p.name}[/{col}]",
            f"[bold]{v}[/bold]",
            f"[{col}]{bar:<28}[/{col}]",
            f"[dim]{cc_section(p.cc)}[/dim]",
        )
    return t


def build_nrpn_table(nrpn_values: list) -> Table:
    t = Table(box=box.SIMPLE, show_header=True, header_style="bold bright_white",
              title="[bold]NRPN Parameters[/bold]", title_style="bright_white",
              expand=True)
    t.add_column("MSB", style="dim", width=4)
    t.add_column("LSB", style="dim", width=4)
    t.add_column("Parameter", width=28)
    t.add_column("Value", justify="right", width=5)
    t.add_column("Bar", width=22)

    for msb, lsb, v, name in nrpn_values:
        col = param_color(name)
        bar = "█" * int(v / 127 * 20)
        t.add_row(
            hex(msb), hex(lsb),
            f"[{col}]{name}[/{col}]",
            f"[bold]{v}[/bold]",
            f"[{col}]{bar:<20}[/{col}]",
        )
    return t

# ─────────────────────────────────────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────────────────────────────────────

BANNER = """
[bold bright_cyan]
  ╔╦╗╦╔═╗╦═╗╔═╗╦╔═╔═╗╦═╗╔═╗  ╔═╗═╗ ╦╔═╗╦  ╔═╗╦═╗╔═╗╦═╗
  ║║║║║  ╠╦╝║ ║╠╩╗║ ║╠╦╝║ ╦  ║╣ ╔╩╦╝╠═╝║  ║ ║╠╦╝║╣ ╠╦╝
  ╩ ╩╩╚═╝╩╚═╚═╝╩ ╩╚═╝╩╚═╚═╝  ╚═╝╩ ╚═╩  ╩═╝╚═╝╩╚═╚═╝╩╚═[/bold bright_cyan]
[dim]  Generative patch explorer for the Korg microKORG synthesizer[/dim]
"""


def run(args):
    console.print(BANNER)

    # ── Show available MIDI / audio devices ──────────────────────────────────
    midi_ins, midi_outs = list_midi_ports()
    audio_devices = sd.query_devices()

    dev_table = Table(box=box.ROUNDED, expand=False)
    dev_table.add_column("#", style="dim", width=4)
    dev_table.add_column("MIDI Outputs", style="bright_cyan")
    for i, name in enumerate(midi_outs):
        dev_table.add_row(str(i), name)
    console.print(dev_table)

    audio_table = Table(box=box.ROUNDED, expand=False)
    audio_table.add_column("#",    style="dim", width=4)
    audio_table.add_column("Audio Device", style="bright_green")
    audio_table.add_column("In", justify="right", width=4)
    for i, d in enumerate(audio_devices):
        if d["max_input_channels"] > 0:
            flag = " ◄ [bold]DEFAULT[/bold]" if i == sd.default.device[0] else ""
            audio_table.add_row(str(i), d["name"] + flag, str(d["max_input_channels"]))
    console.print(audio_table)

    # ── Resolve MIDI port ────────────────────────────────────────────────────
    if args.midi_device is not None:
        if 0 <= args.midi_device < len(midi_outs):
            port_name = midi_outs[args.midi_device]
        else:
            console.print(f"[bold red]Invalid --midi-device index {args.midi_device}. Available indexes: 0 to {len(midi_outs) - 1}[/bold red]")
            sys.exit(1)
    elif args.midi_port:
        port_name = args.midi_port
    elif midi_outs:
        port_name = midi_outs[0]
        console.print(f"[dim]Auto-selected MIDI port:[/dim] [bold]{port_name}[/bold]")
    else:
        console.print("[bold red]No MIDI output ports found. Exiting.[/bold red]")
        sys.exit(1)

    # ── Prepare output dir & DB ──────────────────────────────────────────────
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    conn = init_db(args.db_path)
    console.print(f"[dim]SQLite database:[/dim] [bold]{args.db_path}[/bold]")
    console.print(f"[dim]Recording directory:[/dim] [bold]{args.output_dir}[/bold]")
    console.print()

    recorder  = AudioRecorder(
        device=args.audio_device,
        sample_rate=args.sample_rate,
        channels=args.audio_channels,
    )
    total_start = time.time()
    patch_count = 0

    try:
        with mido.open_output(port_name) as midi_out:
            console.print(f"[bold bright_green]✓ MIDI port open:[/bold bright_green] {port_name}")
            console.print(Rule(style="dim"))

            while args.count == 0 or patch_count < args.count:
                patch_count += 1
                patch_start  = time.time()
                timestamp    = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

                # ── Randomise ────────────────────────────────────────────────
                cc_values, nrpn_values = randomise_patch_params(
                    num_params=args.num_params,
                    include_vocoder=args.include_vocoder,
                    musical=args.musical,
                )
                category = classify_patch(cc_values)
                category_slug = get_category_slug(category)

                cat_output_dir = os.path.join(args.output_dir, category_slug)
                Path(cat_output_dir).mkdir(parents=True, exist_ok=True)
                filename = os.path.join(cat_output_dir, f"mk_{timestamp}_{patch_count:04d}.wav")

                # ── Header ──────────────────────────────────────────────────
                elapsed_total = time.time() - total_start
                console.print()
                console.print(Panel(
                    f"[bold]Patch #{patch_count}[/bold] [{category}]  |  "
                    f"[dim]Elapsed:[/dim] {elapsed_total:.0f}s  |  "
                    f"[dim]Output:[/dim] [bright_white]{filename}[/bright_white]  |  "
                    f"[dim]MIDI ch:[/dim] {args.midi_channel}",
                    style="bright_blue", box=box.HEAVY
                ))

                console.print(build_cc_table(cc_values))
                console.print(build_nrpn_table(nrpn_values))

                # ── Send CCs ─────────────────────────────────────────────────
                console.print("[bold bright_yellow]⟶ Sending CC parameters…[/bold bright_yellow]")
                for p in MICROKORG_CC_PARAMS:
                    if p.cc not in cc_values:
                        continue
                    v = cc_values[p.cc]
                    send_cc(midi_out, args.midi_channel, p.cc, v)
                    console.print(
                        f"  [dim]CC[/dim] [bright_cyan]{p.cc:>3}[/bright_cyan] "
                        f"[{param_color(p.name)}]{p.name:<25}[/{param_color(p.name)}] "
                        f"= [bold]{v}[/bold]",
                        highlight=False
                    )
                    time.sleep(CC_SEND_DELAY)

                # ── Send NRPNs ────────────────────────────────────────────────
                console.print("[bold bright_yellow]⟶ Sending NRPN parameters…[/bold bright_yellow]")
                for msb, lsb, v, name in nrpn_values:
                    send_nrpn(midi_out, args.midi_channel, msb, lsb, v)
                    console.print(
                        f"  [dim]NRPN[/dim] [bright_magenta]{hex(msb)}/{hex(lsb)}[/bright_magenta] "
                        f"[{param_color(name)}]{name:<30}[/{param_color(name)}] "
                        f"= [bold]{v}[/bold]",
                        highlight=False
                    )
                    time.sleep(NRPN_SEND_DELAY)

                # ── Short settling pause ──────────────────────────────────────
                time.sleep(0.1)

                # ── Start recording ───────────────────────────────────────────
                console.print()
                console.print(f"[bold bright_red]◉ REC[/bold bright_red]  Starting audio capture → [bright_white]{filename}[/bright_white]")
                recorder.start()

                # ── Note ON ───────────────────────────────────────────────────
                note = 60  # middle C
                velocity = random.randint(70, 110)
                note_on(midi_out, args.midi_channel, note, velocity)
                console.print(
                    f"[bold bright_green]♪  Note ON[/bold bright_green]  "
                    f"note=C4 ({note})  vel={velocity}  "
                    f"duration={NOTE_ON_DURATION}s"
                )

                # Wait for note duration with a proper live countdown
                with Live(console=console, auto_refresh=False) as live:
                    for i in range(int(NOTE_ON_DURATION * 10) + 1):
                        remaining = max(0, NOTE_ON_DURATION - i / 10)
                        bar = "▓" * int(min(1.0, i / (NOTE_ON_DURATION * 10)) * 30)
                        live.update(f"  [bright_green]Playing… [{bar:<30}] {remaining:.1f}s[/bright_green]")
                        live.refresh()
                        time.sleep(0.1)

                # ── Note OFF ──────────────────────────────────────────────────
                note_off(midi_out, args.midi_channel, note)
                console.print("[bold bright_yellow]♩  Note OFF — waiting for tail…[/bold bright_yellow]")

                with Live(console=console, auto_refresh=False) as live:
                    for i in range(int(TAIL_DURATION * 10) + 1):
                        remaining = max(0, TAIL_DURATION - i / 10)
                        bar = "░" * int(min(1.0, i / (TAIL_DURATION * 10)) * 30)
                        live.update(f"  [dim]Tail… [{bar:<30}] {remaining:.1f}s[/dim]")
                        live.refresh()
                        time.sleep(0.1)

                # ── Stop recording ────────────────────────────────────────────
                audio_data = recorder.stop()
                rec_duration = NOTE_ON_DURATION + TAIL_DURATION
                console.print(f"[bold bright_red]■ STOP[/bold bright_red]  Recording complete  ({len(audio_data):,} samples)")
                recorder.save_wav(audio_data, filename)
                console.print(f"[bold bright_green]💾 Saved:[/bold bright_green] {filename}")

                # ── ASCII Waveform ─────────────────────────────────────────────
                console.print()
                waveform_text = render_waveform(filename, width=70, height=8)
                console.print(Panel(
                    waveform_text,
                    title="[bold]Audio Waveform[/bold]",
                    border_style="bright_cyan",
                    box=box.ROUNDED,
                ))

                # ── Save to DB ────────────────────────────────────────────────
                import json
                nrpn_json = json.dumps([
                    {"msb": hex(m), "lsb": hex(l), "value": v, "name": n}
                    for m, l, v, n in nrpn_values
                ])
                save_patch(conn, {
                    "timestamp":    timestamp,
                    "filename":     str(Path(filename).resolve()),
                    "duration_sec": rec_duration,
                    "midi_channel": args.midi_channel,
                    "cc":           cc_values,
                    "nrpn_json":    nrpn_json,
                    "notes":        "",
                })
                patch_elapsed = time.time() - patch_start
                console.print(
                    f"[bold bright_green]✓ Patch #{patch_count} saved to DB[/bold bright_green]  "
                    f"[dim](patch took {patch_elapsed:.1f}s)[/dim]"
                )

                # ── Stats ──────────────────────────────────────────────────────
                total_elapsed = time.time() - total_start
                console.print(Rule(style="dim"))
                stats = Table(box=box.SIMPLE, show_header=False, expand=False)
                stats.add_column("Key",   style="dim", width=25)
                stats.add_column("Value", style="bold bright_white")
                stats.add_row("Patches recorded",    str(patch_count))
                stats.add_row("Total elapsed time",  f"{total_elapsed:.0f}s  ({total_elapsed/60:.1f} min)")
                stats.add_row("Avg time per patch",  f"{total_elapsed/patch_count:.1f}s")
                stats.add_row("Database",            args.db_path)
                stats.add_row("Last recording",      filename)
                console.print(stats)
                console.print(Rule(style="dim"))

                if args.count and patch_count >= args.count:
                    break

                # Small gap between patches
                console.print(f"\n[dim]Waiting {args.gap}s before next patch…[/dim]")
                time.sleep(args.gap)

    except KeyboardInterrupt:
        console.print("\n[bold yellow]⚠  Interrupted by user.[/bold yellow]")
        all_notes_off(midi_out if 'midi_out' in dir() else None, args.midi_channel)
    finally:
        conn.close()
        total_elapsed = time.time() - total_start
        console.print(
            Panel(
                f"[bold]Session complete[/bold]\n"
                f"Patches: [bright_green]{patch_count}[/bright_green]  |  "
                f"Time: [bright_green]{total_elapsed:.0f}s[/bright_green]  |  "
                f"DB: [bright_white]{args.db_path}[/bright_white]",
                style="bright_blue", box=box.DOUBLE
            )
        )

# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="microKORG Explorer — randomises all MIDI CC & NRPN params, records audio, stores in SQLite.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--midi-port",     default=DEFAULT_MIDI_PORT,
                        help="MIDI output port name (partial match OK). Defaults to first available.")
    parser.add_argument("--midi-device",   type=int, default=None,
                        help="MIDI output device index (see --list-devices)")
    parser.add_argument("--midi-channel",  type=int, default=DEFAULT_MIDI_CHANNEL,
                        help="MIDI channel (1–16)")
    parser.add_argument("--audio-device",  type=int, default=DEFAULT_AUDIO_DEVICE,
                        help="Audio input device index (see --list-devices)")
    parser.add_argument("--sample-rate",   type=int, default=DEFAULT_SAMPLE_RATE,
                        help="Audio sample rate")
    parser.add_argument("--audio-channels",type=int, default=DEFAULT_CHANNELS,
                        help="Audio input channel count (1=mono, 2=stereo)")
    parser.add_argument("--output-dir",    default=DEFAULT_OUTPUT_DIR,
                        help="Directory for WAV recordings")
    parser.add_argument("--db-path",       default=DEFAULT_DB_PATH,
                        help="SQLite database file path")
    parser.add_argument("--num-params",    type=int, default=None,
                        help=f"Number of parameters to randomise (1-{TOTAL_PARAMS}). Defaults to all.")
    parser.add_argument("--count",         type=int, default=0,
                        help="Number of patches to generate (0 = infinite)")
    parser.add_argument("--gap",           type=float, default=1.0,
                        help="Seconds to wait between patches")
    parser.add_argument("--seed",          type=int, default=None,
                        help="Random seed for reproducibility")
    parser.add_argument("--include-vocoder", action="store_true",
                        help="Include vocoder parameters and 'Audio In' OSC1 waveform. Off by default to avoid silence without an external source.")
    parser.add_argument("--musical",       action="store_true",
                        help="Constrain randomization to musically safe ranges (octaves, fifths, snappy envelopes).")
    parser.add_argument("--list-devices",  action="store_true",
                        help="List MIDI and audio devices then exit")

    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        console.print(f"[dim]Random seed set to {args.seed}[/dim]")

    if args.num_params is not None and (args.num_params < 1 or args.num_params > TOTAL_PARAMS):
        console.print(f"[bold red]Invalid --num-params value {args.num_params}. Must be between 1 and {TOTAL_PARAMS}.[/bold red]")
        sys.exit(1)

    if args.list_devices:
        ins, outs = list_midi_ports()

        midi_table = Table(box=box.ROUNDED, expand=False, title="[bold]MIDI Output Devices[/bold]")
        midi_table.add_column("#", style="dim", width=4)
        midi_table.add_column("MIDI Output Port", style="bright_cyan")
        for i, name in enumerate(outs):
            midi_table.add_row(str(i), name)
        console.print(midi_table)

        audio_devices = sd.query_devices()
        audio_table = Table(box=box.ROUNDED, expand=False, title="[bold]Audio Input Devices[/bold]")
        audio_table.add_column("#", style="dim", width=4)
        audio_table.add_column("Audio Device Name", style="bright_green")
        audio_table.add_column("In", justify="right", width=4)
        for i, d in enumerate(audio_devices):
            if d["max_input_channels"] > 0:
                flag = " ◄ [bold]DEFAULT[/bold]" if i == sd.default.device[0] else ""
                audio_table.add_row(str(i), d["name"] + flag, str(d["max_input_channels"]))
        console.print(audio_table)
        sys.exit(0)

    run(args)


if __name__ == "__main__":
    main()