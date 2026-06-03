import sqlite3
import json
import os
import wave
import io
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from flask import Flask, render_template_string, send_file, abort

app = Flask(__name__)
DB_PATH = "/Users/velkrosmaak/Documents/code/madmidi/microkorg_patches.db"

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

@app.route('/')
def index():
    db = get_db()
    patches = db.execute('SELECT * FROM patches ORDER BY id DESC').fetchall()
    db.close()
    return render_template_string(HTML_TEMPLATE, patches=patches)

@app.route('/audio/<int:patch_id>')
def get_audio(patch_id):
    db = get_db()
    patch = db.execute('SELECT filename FROM patches WHERE id = ?', (patch_id,)).fetchone()
    db.close()
    if patch and os.path.exists(patch['filename']):
        return send_file(patch['filename'])
    abort(404)

@app.route('/waveform/<int:patch_id>.png')
def get_waveform(patch_id):
    db = get_db()
    patch = db.execute('SELECT filename FROM patches WHERE id = ?', (patch_id,)).fetchone()
    db.close()
    
    if not patch or not os.path.exists(patch['filename']):
        abort(404)

    try:
        with wave.open(patch['filename'], 'rb') as wav:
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
            grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)); 
            gap: 8px; 
            margin-top: 20px;
        }
        .param-item { 
            background: #000; 
            padding: 8px 12px; 
            border-radius: 4px; 
            font-size: 0.75rem;
            border-left: 2px solid var(--accent);
        }
        .param-name { color: var(--dim); display: block; margin-bottom: 2px; text-transform: uppercase; }
        .param-val { color: var(--accent); font-weight: bold; font-family: monospace; }
        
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
    </style>
</head>
<body>
    <header>
        <div style="max-width: 1000px; margin: 0 auto;">
            <h1>MADMIDI // PATCH EXPLORER</h1>
            <p style="color: var(--dim)">Browsing {{ patches|length }} generated patches from the microKORG vault.</p>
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
                <a href="/audio/{{ p.id }}" class="btn" download>DOWNLOAD .WAV</a>
            </div>

            <img src="/waveform/{{ p.id }}.png" class="waveform">
            <audio controls src="/audio/{{ p.id }}"></audio>

            <div class="params-container">
                <div class="param-item"><span class="param-name">Osc1 Wave</span><span class="param-val">{{ p.cc_osc1_wave }}</span></div>
                <div class="param-item"><span class="param-name">Osc2 Wave</span><span class="param-val">{{ p.cc_osc2_wave }}</span></div>
                <div class="param-item"><span class="param-name">Cutoff</span><span class="param-val">{{ p.cc_filter_cut }}</span></div>
                <div class="param-item"><span class="param-name">Resonance</span><span class="param-val">{{ p.cc_filter_res }}</span></div>
                <div class="param-item"><span class="param-name">Attack</span><span class="param-val">{{ p.cc_ampeg_atk }}</span></div>
                <div class="param-item"><span class="param-name">Release</span><span class="param-val">{{ p.cc_ampeg_rel }}</span></div>
                <div class="param-item"><span class="param-name">Distortion</span><span class="param-val">{{ "ON" if p.cc_distortion > 63 else "OFF" }}</span></div>
                <div class="param-item" style="border-left-color: var(--pink)"><span class="param-name">Timbre</span><span class="param-val">{{ p.cc_timbre_sel }}</span></div>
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
</html>
"""

if __name__ == '__main__':
    app.run(debug=True, port=5001)