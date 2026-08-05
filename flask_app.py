from __future__ import annotations
import sqlite3
import json
import os
import wave
import io
import numpy as np
import matplotlib
import mido
import time
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from flask import Flask, render_template_string, send_file, abort, jsonify, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "microkorg_patches.db")

# Mapping of database columns to microKORG CC numbers for reconstruction
COL_TO_CC = {
    "cc_portamento": 5, "cc_amp_level": 7, "cc_panpot": 10, "cc_modfx_speed": 12,
    "cc_delay_time": 13, "cc_osc1_ctrl1": 14, "cc_osc1_ctrl2": 15, "cc_osc2_semi": 18,
    "cc_osc2_tune": 19, "cc_osc1_level": 20, "cc_osc2_level": 21, "cc_noise_level": 22,
    "cc_filteg_atk": 23, "cc_filteg_dec": 24, "cc_filteg_sus": 25, "cc_filteg_rel": 26,
    "cc_lfo1_freq": 27, "cc_patch1_int": 28, "cc_patch2_int": 29, "cc_patch3_int": 30,
    "cc_patch4_int": 31, "cc_ampeg_sus": 70, "cc_filter_res": 71, "cc_ampeg_rel": 72,
    "cc_ampeg_atk": 73, "cc_filter_cut": 74, "cc_ampeg_dec": 75, "cc_lfo2_freq": 76,
    "cc_osc1_wave": 77, "cc_osc2_wave": 78, "cc_filteg_int": 79, "cc_osc2_mod": 82,
    "cc_filter_type": 83, "cc_lfo1_wave": 87, "cc_lfo2_wave": 88, "cc_sync_ctrl": 90,
    "cc_distortion": 92, "cc_modfx_depth": 93, "cc_delay_depth": 94, "cc_timbre_sel": 95,
}

def init_db(path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS patches (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp       TEXT    NOT NULL,
            filename        TEXT    NOT NULL,
            duration_sec    REAL    NOT NULL,
            midi_channel    INTEGER NOT NULL,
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
    return conn

# Automatically ensure database and table exist at startup
init_db(DB_PATH)

def get_db():
    conn = init_db(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def resolve_file_path(filename: str) -> str | None:
    if not filename:
        return None
    normalized = os.path.normpath(filename)
    if os.path.exists(normalized):
        return normalized
    rel_to_base = os.path.normpath(os.path.join(BASE_DIR, filename))
    if os.path.exists(rel_to_base):
        return rel_to_base
    basename = os.path.basename(filename)
    in_recordings = os.path.normpath(os.path.join(BASE_DIR, "recordings", basename))
    if os.path.exists(in_recordings):
        return in_recordings
    return None

@app.route('/')
def index():
    db = get_db()
    patches = db.execute('SELECT * FROM patches ORDER BY id DESC').fetchall()
    db.close()
    ports = mido.get_output_names()
    return render_template_string(HTML_TEMPLATE, patches=patches, ports=ports)

@app.route('/audio/<int:patch_id>')
def get_audio(patch_id):
    db = get_db()
    patch = db.execute('SELECT filename FROM patches WHERE id = ?', (patch_id,)).fetchone()
    db.close()
    if patch:
        audio_path = resolve_file_path(patch['filename'])
        if audio_path:
            return send_file(audio_path)
    abort(404)

@app.route('/waveform/<int:patch_id>.png')
def get_waveform(patch_id):
    db = get_db()
    patch = db.execute('SELECT filename FROM patches WHERE id = ?', (patch_id,)).fetchone()
    db.close()
    
    if not patch:
        abort(404)

    audio_path = resolve_file_path(patch['filename'])
    if not audio_path:
        abort(404)

    try:
        with wave.open(audio_path, 'rb') as wav:
            frames = wav.readframes(-1)
            samples = np.frombuffer(frames, dtype=np.int16)
            if wav.getnchannels() > 1:
                samples = samples[::wav.getnchannels()]
            
        # Generate the plot
        plt.figure(figsize=(10, 2), dpi=80)
        plt.plot(samples, color='#00e5ff', linewidth=0.5)
        plt.axis('off')
        plt.fill_between(range(len(samples)), samples, color='#00e5ff', alpha=0.3)
        plt.tight_layout(pad=0)
        
        img = io.BytesIO()
        plt.savefig(img, format='png', facecolor='#121212', transparent=True)
        img.seek(0)
        plt.close()
        return send_file(img, mimetype='image/png')
    except Exception:
        abort(500)

@app.route('/send/<int:patch_id>')
def send_patch(patch_id):
    db = get_db()
    patch = db.execute('SELECT * FROM patches WHERE id = ?', (patch_id,)).fetchone()
    db.close()

    if not patch:
        return jsonify(success=False, error="Patch not found")

    # Use port from request if provided, otherwise auto-detect
    port_name = request.args.get('port')

    if not port_name:
        # Find MIDI output (prefer anything with 'microkorg', otherwise first available)
        outs = mido.get_output_names()
        port_name = next((name for name in outs if "microkorg" in name.lower()), outs[0] if outs else None)

    if not port_name:
        return jsonify(success=False, error="No MIDI output port found")

    try:
        channel = patch['midi_channel'] - 1
        with mido.open_output(port_name) as port:
            # Send CCs
            for col, cc_num in COL_TO_CC.items():
                val = patch[col]
                if val is not None:
                    port.send(mido.Message('control_change', channel=channel, control=cc_num, value=val))
                    time.sleep(0.015) # Delay to avoid buffer overflow
            
            # Send NRPNs
            nrpns = json.loads(patch['nrpn_json'])
            for n in nrpns:
                port.send(mido.Message('control_change', channel=channel, control=99, value=int(n['msb'], 16)))
                port.send(mido.Message('control_change', channel=channel, control=98, value=int(n['lsb'], 16)))
                port.send(mido.Message('control_change', channel=channel, control=6,  value=n['value']))
                time.sleep(0.020)
        return jsonify(success=True, port=port_name)
    except Exception as e:
        return jsonify(success=False, error=str(e))

@app.template_filter('parse_json')
def parse_json(s):
    return json.loads(s)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>madmidi // explorer</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        :root {
            --bg: #0a0a0c;
            --card: #16161a;
            --accent: #00e5ff;
            --pink: #ff007f;
            --text: #e0e0e0;
            --dim: #707070;
        }
        body { 
            background: var(--bg); 
            color: var(--text); 
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; 
            margin: 0; padding: 20px;
        }
        header { border-bottom: 1px solid #333; padding-bottom: 20px; margin-bottom: 40px; }
        h1 { color: var(--accent); letter-spacing: -1px; margin: 0; }
        .patch-grid { display: flex; flex-direction: column; gap: 20px; max-width: 1000px; margin: 0 auto; }
        .patch-card { 
            background: var(--card); 
            border-radius: 12px; 
            padding: 24px; 
            border: 1px solid #222;
            transition: border-color 0.2s;
        }
        .patch-card:hover { border-color: #444; }
        .patch-header { display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 15px; }
        .patch-title { font-size: 1.2rem; font-weight: bold; }
        .patch-meta { color: var(--dim); font-size: 0.8rem; font-family: monospace; }
        
        .waveform { width: 100%; height: 80px; background: #000; border-radius: 6px; margin: 15px 0; }
        audio { width: 100%; margin-top: 10px; filter: invert(100%) hue-rotate(180deg) brightness(1.5); }
        
        .params-container { 
            display: grid; 
            grid-template-columns: repeat(auto-fill, minmax(100px, 1fr)); 
            gap: 15px; 
            margin-top: 20px;
            background: #000;
            padding: 20px;
            border-radius: 8px;
        }
        .param-item { 
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 8px;
        }
        .param-name { color: var(--dim); font-size: 0.65rem; text-transform: uppercase; font-weight: bold; text-align: center; height: 20px; }
        .param-val { color: var(--dim); font-size: 0.7rem; font-family: monospace; margin-top: 2px; }

        /* Knob Styling */
        .knob-container {
            position: relative;
            width: 50px;
            height: 50px;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .knob-gauge {
            position: absolute;
            width: 100%;
            height: 100%;
            transform: rotate(135deg);
        }
        .knob-gauge circle {
            fill: none;
            stroke-width: 3;
            stroke-linecap: round;
        }
        .knob-gauge .bg { stroke: #222; stroke-dasharray: 84.8, 113.1; }
        .knob-gauge .value {
            stroke: var(--accent);
            stroke-dasharray: 84.8, 113.1;
            stroke-dashoffset: calc(84.8 - (var(--val) / 127) * 84.8);
            transition: stroke-dashoffset 0.3s ease;
        }
        .knob {
            width: 32px;
            height: 32px;
            background: linear-gradient(145deg, #222, #000);
            border-radius: 50%;
            box-shadow: 0 4px 6px rgba(0,0,0,0.5), inset 0 1px 1px rgba(255,255,255,0.1);
            position: relative;
            z-index: 2;
        }
        .knob-pointer {
            position: absolute;
            width: 2px;
            height: 10px;
            background: var(--accent);
            top: 3px;
            left: 50%;
            transform-origin: 50% 13px;
            transform: translateX(-50%) rotate(calc((var(--val) / 127) * 270deg - 135deg));
            transition: transform 0.3s ease;
        }
        
        .nrpn-tag { 
            display: inline-block; 
            background: #251020; 
            color: var(--pink); 
            padding: 2px 8px; 
            border-radius: 4px; 
            font-size: 0.7rem; 
            margin: 2px;
            border: 1px solid #4a1030;
        }

        .btn {
            background: var(--accent);
            color: #000;
            text-decoration: none;
            padding: 8px 16px;
            border-radius: 6px;
            font-weight: bold;
            font-size: 0.8rem;
        }
        .port-selector-container {
            display: flex;
            align-items: center;
            gap: 10px;
            margin-top: 10px;
        }
        select {
            background: #000;
            color: var(--accent);
            border: 1px solid #333;
            padding: 5px 10px;
            border-radius: 4px;
            font-size: 0.8rem;
            outline: none;
        }
        select:focus { border-color: var(--accent); }
    </style>
</head>
<body>
    {% macro knob(label, val) %}
    <div class="param-item">
        <span class="param-name">{{ label }}</span>
        <div class="knob-container" style="--val: {{ val }}">
            <svg class="knob-gauge" viewBox="0 0 40 40">
                <circle class="bg" cx="20" cy="20" r="18"></circle>
                <circle class="value" cx="20" cy="20" r="18"></circle>
            </svg>
            <div class="knob">
                <div class="knob-pointer"></div>
            </div>
        </div>
        <span class="param-val">{{ val }}</span>
    </div>
    {% endmacro %}

    <header>
        <div style="max-width: 1000px; margin: 0 auto; display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap;">
            <div>
                <h1>MADMIDI // PATCH EXPLORER</h1>
                <p style="color: var(--dim); margin-bottom: 0;">Browsing {{ patches|length }} generated patches from the microKORG vault.</p>
            </div>
            <div class="port-selector-container">
                <span style="font-size: 0.7rem; color: var(--dim); text-transform: uppercase;">MIDI Out:</span>
                <select id="midi-port-selector">
                    {% for port in ports %}
                    <option value="{{ port }}" {% if 'microkorg' in port.lower() %}selected{% endif %}>{{ port }}</option>
                    {% endfor %}
                    {% if not ports %}
                    <option value="">No ports found</option>
                    {% endif %}
                </select>
            </div>
        </div>
    </header>

    <div class="patch-grid">
        {% for p in patches %}
        <div class="patch-card">
            <div class="patch-header">
                <div>
                    <div class="patch-title">Patch #{{ p.id }}</div>
                    <div class="patch-meta">{{ p.timestamp }} | CH: {{ p.midi_channel }} | {{ p.duration_sec }}s</div>
                </div>
                <div style="display: flex; gap: 10px;">
                    <button onclick="sendToSynth({{ p.id }}, this)" class="btn" style="background: var(--pink); color: white;">SEND TO SYNTH</button>
                    <a href="/audio/{{ p.id }}" class="btn" download>DOWNLOAD .WAV</a>
                </div>
            </div>

            <img src="/waveform/{{ p.id }}.png" class="waveform">
            <audio controls src="/audio/{{ p.id }}"></audio>

            <div class="params-container">
                {{ knob("Osc1 Wave", p.cc_osc1_wave) }}
                {{ knob("Osc2 Wave", p.cc_osc2_wave) }}
                {{ knob("Cutoff", p.cc_filter_cut) }}
                {{ knob("Resonance", p.cc_filter_res) }}
                {{ knob("Attack", p.cc_ampeg_atk) }}
                {{ knob("Release", p.cc_ampeg_rel) }}
                {{ knob("Distort", p.cc_distortion) }}
                {{ knob("Timbre", p.cc_timbre_sel) }}
            </div>

            <div style="margin-top: 15px;">
                {% set nrpns = p.nrpn_json | parse_json %}
                {% for n in nrpns %}
                    <span class="nrpn-tag">{{ n.name }}: {{ n.value }}</span>
                {% endfor %}
            </div>
        </div>
        {% endfor %}
    </div>
</body>
<script>
    async function sendToSynth(patchId, btn) {
        const originalText = btn.innerText;
        const selectedPort = document.getElementById('midi-port-selector').value;

        if (!selectedPort) {
            alert('Please select a MIDI output port first.');
            return;
        }

        btn.innerText = 'SENDING...';
        btn.disabled = true;
        try {
            const response = await fetch(`/send/${patchId}?port=${encodeURIComponent(selectedPort)}`);
            const data = await response.json();
            if (data.success) {
                btn.innerText = 'SENT!';
                setTimeout(() => { btn.innerText = originalText; btn.disabled = false; }, 2000);
            } else {
                alert('MIDI Error: ' + data.error);
                btn.innerText = originalText;
                btn.disabled = false;
            }
        } catch (err) {
            alert('Request failed');
            btn.innerText = originalText;
            btn.disabled = false;
        }
    }
</script>
</html>
"""

if __name__ == '__main__':
    app.run(debug=True, port=5001)