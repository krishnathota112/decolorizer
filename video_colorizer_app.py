"""
DeOldify Video Colorizer — Streamlit App
Enhanced with saturation, warmth, and color intensity controls.
Run: streamlit run video_colorizer_app.py
"""

import streamlit as st
import os
import sys
import subprocess
import tempfile
import shutil
from pathlib import Path
import numpy as np

# Script directory (so all paths work regardless of CWD)
SCRIPT_DIR = Path(__file__).parent

# Add DeOldify folder to sys.path
DEOLDIFY_PATH = SCRIPT_DIR / "DeOldify"
if DEOLDIFY_PATH.exists() and str(DEOLDIFY_PATH) not in sys.path:
    sys.path.insert(0, str(DEOLDIFY_PATH))

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DeOldify · Video Colorizer",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500&display=swap');

/* Root palette */
:root {
    --ink:    #0f0d0b;
    --cream:  #f5f0e8;
    --amber:  #c8860a;
    --rust:   #b84a1e;
    --sage:   #3d5a45;
    --warm-gray: #8a8278;
    --card-bg: #fffdf8;
    --border:  #e0d8cc;
}

html, body, [class*="css"] {
    background-color: var(--cream);
    color: var(--ink);
    font-family: 'DM Sans', sans-serif;
}

/* Header */
.app-header {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    border-bottom: 2px solid var(--border);
    margin-bottom: 2rem;
}
.app-header h1 {
    font-family: 'Playfair Display', serif;
    font-size: 3rem;
    letter-spacing: -0.02em;
    color: var(--ink);
    margin: 0 0 0.3rem;
}
.app-header .tagline {
    font-family: 'DM Mono', monospace;
    font-size: 0.8rem;
    color: var(--warm-gray);
    letter-spacing: 0.15em;
    text-transform: uppercase;
}

/* Cards */
.card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1.5rem;
    margin-bottom: 1.2rem;
    box-shadow: 2px 3px 0 #e0d8cc;
}
.card-title {
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--amber);
    margin-bottom: 0.8rem;
}

/* Slider labels */
.stSlider label {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.78rem !important;
    color: var(--ink) !important;
}

/* Buttons */
.stButton > button {
    font-family: 'DM Mono', monospace;
    font-size: 0.82rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    background: var(--ink);
    color: var(--cream);
    border: none;
    border-radius: 2px;
    padding: 0.65rem 2rem;
    width: 100%;
    transition: background 0.2s ease;
}
.stButton > button:hover {
    background: var(--amber);
    color: var(--ink);
}

/* Status boxes */
.status-ok    { background: #edf5ee; border-left: 3px solid var(--sage);  padding: 0.7rem 1rem; border-radius: 2px; margin: 0.5rem 0; font-size: 0.88rem; }
.status-warn  { background: #fdf5e6; border-left: 3px solid var(--amber); padding: 0.7rem 1rem; border-radius: 2px; margin: 0.5rem 0; font-size: 0.88rem; }
.status-error { background: #fdf0ee; border-left: 3px solid var(--rust);  padding: 0.7rem 1rem; border-radius: 2px; margin: 0.5rem 0; font-size: 0.88rem; }

/* Section divider */
.section-rule {
    border: none;
    border-top: 1px solid var(--border);
    margin: 1.5rem 0;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #f0ece2;
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] .stMarkdown h3 {
    font-family: 'Playfair Display', serif;
    font-size: 1.1rem;
    color: var(--ink);
}

/* Info box */
.info-pill {
    display: inline-block;
    background: var(--ink);
    color: var(--cream);
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    padding: 0.2rem 0.7rem;
    border-radius: 2px;
    letter-spacing: 0.08em;
    margin: 0.2rem 0.2rem 0.2rem 0;
}
</style>
""", unsafe_allow_html=True)

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
  <h1>🎨 DeOldify</h1>
  <div class="tagline">AI Video Colorization · Enhanced Color Studio</div>
</div>
""", unsafe_allow_html=True)


# ─── Utility: check DeOldify install ─────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def check_deoldify():
    """Return (ok: bool, msg: str)."""
    try:
        import torch
        from deoldify.visualize import get_video_colorizer  # noqa: F401
        model_path = SCRIPT_DIR / "models" / "ColorizeVideo_gen.pth"
        if not model_path.exists():
            return False, f"Model weights not found at {model_path}"
        return True, "DeOldify ready ✓"
    except ImportError as e:
        return False, f"DeOldify not installed: {e}"
    except Exception as e:
        return False, str(e)


# ─── Utility: post-process frame colors ──────────────────────────────────────



def enhance_video(input_path: str, output_path: str,
                  saturation: float, warmth: float,
                  brightness: float, contrast: float,
                  progress_cb=None) -> bool:
    """Re-encode video with frame-level color enhancements via FFmpeg to keep audio and improve speed."""
    import subprocess
    try:
        # ffmpeg eq filter: brightness is offset (-1.0 to 1.0), contrast (0 to 1000)
        # UI brightness 1.0 is neutral. So offset = brightness - 1.0
        ffmpeg_brightness = brightness - 1.0
        
        # eq filter
        eq_filter = f"eq=contrast={contrast}:brightness={ffmpeg_brightness}:saturation={saturation}"
        
        # Warmth using colorbalance
        # shift red up, blue down based on warmth (>1 warm, <1 cool)
        red_shift = (warmth - 1.0) * 1.5
        blue_shift = (warmth - 1.0) * -0.75
        
        # clamp between -1.0 and 1.0
        red_shift = max(min(red_shift, 1.0), -1.0)
        blue_shift = max(min(blue_shift, 1.0), -1.0)
        
        cb_filter = f"colorbalance=rs={red_shift}:rm={red_shift}:rh={red_shift}:bs={blue_shift}:bm={blue_shift}:bh={blue_shift}"
        
        vf_string = f"{eq_filter},{cb_filter}"
        
        # Run FFmpeg - ultrafast preset, map audio if needed, multithreading
        cmd = [
            "ffmpeg", "-y", "-i", input_path,
            "-vf", vf_string,
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "26", "-threads", "0",
            "-c:a", "copy",
            output_path
        ]
        
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        _, stderr = process.communicate()
        
        if process.returncode != 0:
            st.error(f"FFmpeg failed:\\n{stderr}")
            return False
            
        if progress_cb:
            progress_cb(1.0)
            
        return True
    except Exception as e:
        st.error(f"Enhancement failed: {e}")
        return False
            
        if progress_cb:
            progress_cb(1.0)
            
        return True
    except Exception as e:
        st.error(f"Enhancement failed: {e}")
        return False


# ─── Sidebar: color controls ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎛️ Color Controls")
    st.markdown("---")

    # Auto-detect GPU
    import torch as _t
    _has_gpu = _t.cuda.is_available()
    _default_rf = 15 if _has_gpu else 8

    if not _has_gpu:
        st.markdown('<div class="status-error">⚡ CPU Mode — lower render factor for speed</div>', unsafe_allow_html=True)

    render_factor = st.slider(
        "Render Factor",
        min_value=5, max_value=40, value=_default_rf, step=1,
        help="Higher = richer detail but much slower. CPU: use 7–12. GPU: use 12–18."
    )
    st.markdown('<div class="status-warn">↑ Higher render factor drastically increases processing time. Keep it around 12-18 for a balance of speed and quality.</div>', unsafe_allow_html=True)

    st.markdown("<hr class='section-rule'>", unsafe_allow_html=True)
    st.markdown("**Post-Processing Enhancements**")

    saturation = st.slider("Saturation Boost", 0.5, 3.0, 1.4, 0.05,
        help="1.0 = original. >1 pumps up color vividness. Try 1.4–2.0 for pop.")
    warmth = st.slider("Color Warmth", 0.5, 2.0, 1.1, 0.05,
        help="1.0 = neutral. >1 shifts toward warm amber/golden tones.")
    brightness = st.slider("Brightness", 0.5, 1.5, 1.0, 0.05,
        help="Adjust overall brightness of the colorized output.")
    contrast = st.slider("Contrast", 0.5, 2.0, 1.05, 0.05,
        help="Punch up shadows and highlights for a cinematic look.")

    st.markdown("<hr class='section-rule'>", unsafe_allow_html=True)
    watermarked = st.checkbox("Add AI Watermark", value=False,
        help="Adds a small palette icon watermark indicating AI colorization.")

    apply_enhancement = st.checkbox("Apply Color Enhancements", value=False,
        help="Run the saturation/warmth/brightness/contrast pass after DeOldify colorization. Note: this adds a second video processing step.")

    st.markdown("---")
    st.markdown("""
<div style="font-family: 'DM Mono', monospace; font-size: 0.7rem; color: #8a8278; line-height: 1.8;">
<b>Quick Recipe: Vivid Film Look</b><br>
Render: 18 · Sat: 1.8 · Warmth: 1.3<br>
Brightness: 1.05 · Contrast: 1.15<br><br>
<b>Quick Recipe: Natural Tones</b><br>
Render: 24 · Sat: 1.2 · Warmth: 1.0<br>
Brightness: 1.0 · Contrast: 1.0
</div>
""", unsafe_allow_html=True)


# ─── Main panel ──────────────────────────────────────────────────────────────
col_left, col_right = st.columns([1.1, 1], gap="large")

with col_left:
    st.markdown('<div class="card"><div class="card-title">① Input Source</div>', unsafe_allow_html=True)

    input_mode = st.radio("Source type", ["Upload Video File", "Enter URL"], horizontal=True, label_visibility="collapsed")

    video_file = None
    video_url  = ""

    if input_mode == "Upload Video File":
        video_file = st.file_uploader(
            "Upload a black & white or old video",
            type=["mp4", "avi", "mov", "mkv", "gif"],
            label_visibility="collapsed"
        )
        if video_file:
            st.markdown(f'<span class="info-pill">{video_file.name}</span> <span class="info-pill">{video_file.size // 1024} KB</span>', unsafe_allow_html=True)
    else:
        video_url = st.text_input(
            "Video URL",
            placeholder="https://www.youtube.com/watch?v=...",
            label_visibility="collapsed"
        )
        if video_url:
            st.markdown('<div class="status-ok">URL ready — supports YouTube, Vimeo, Imgur, Reddit, etc.</div>', unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # DeOldify status check
    st.markdown('<div class="card"><div class="card-title">② Environment Status</div>', unsafe_allow_html=True)
    with st.spinner("Checking DeOldify..."):
        ok, msg = check_deoldify()
    if ok:
        st.markdown(f'<div class="status-ok">✓ {msg}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="status-error">✗ {msg}</div>', unsafe_allow_html=True)
        st.markdown("""
<div class="status-warn">
<b>Setup required:</b><br>
<code>git clone https://github.com/jantic/DeOldify.git DeOldify && cd DeOldify</code><br>
<code>pip install fastai==1.0.60 -r requirements.txt</code><br>
<code>wget https://data.deepai.org/deoldify/ColorizeVideo_gen.pth -P models/</code>
</div>
""", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # Run button
    can_run = ok and (video_file is not None or video_url.strip() != "")
    run_btn = st.button("▶  Colorize Video", disabled=not can_run)


with col_right:
    st.markdown('<div class="card"><div class="card-title">③ Output Preview</div>', unsafe_allow_html=True)

    output_placeholder = st.empty()
    progress_bar       = st.empty()
    log_area           = st.empty()

    output_placeholder.markdown("""
<div style="text-align:center; padding:3rem 1rem; color:#8a8278; font-family:'DM Mono',monospace; font-size:0.8rem; border:1px dashed #c8c0b0; border-radius:4px;">
colorized video will appear here
</div>
""", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # Enhancement preview info
    if apply_enhancement:
        st.markdown(f"""
<div class="card">
<div class="card-title">Color Enhancement Preview</div>
<div style="display:grid; grid-template-columns:1fr 1fr; gap:0.5rem; font-family:'DM Mono',monospace; font-size:0.78rem;">
  <div>Render Factor <b>{render_factor}</b></div>
  <div>Saturation <b>{saturation:.2f}×</b></div>
  <div>Warmth <b>{warmth:.2f}×</b></div>
  <div>Brightness <b>{brightness:.2f}×</b></div>
  <div>Contrast <b>{contrast:.2f}×</b></div>
  <div>Watermark <b>{"on" if watermarked else "off"}</b></div>
</div>
</div>
""", unsafe_allow_html=True)


# ─── Colorization Logic ───────────────────────────────────────────────────────
if run_btn:
    log_area.info("Initializing colorizer…")
    progress_bar.progress(0)

    try:
        # Patch for Python 3.10+ / torch safety
        import torch, collections, collections.abc
        if sys.version_info >= (3, 10):
            for _n in ['Sized', 'Iterable', 'Mapping', 'Callable']:
                if not hasattr(collections, _n):
                    setattr(collections, _n, getattr(collections.abc, _n))

        if not hasattr(torch, '_orig_load_safe'):
            torch._orig_load_safe = torch.load
            def _safe_load(f, *args, **kwargs):
                kwargs['weights_only'] = False
                return torch._orig_load_safe(f, *args, **kwargs)
            torch.load = _safe_load

        # Patch FastAI if present
        try:
            import fastai.basic_train as _fbt
            if not hasattr(_fbt.Learner, '_patched'):
                _orig_load = _fbt.Learner.load
                def _patched_load(self, name, device=None, strict=True, **kw):
                    if device is None:
                        device = self.data.device
                    state = torch.load(self.path / self.model_dir / f'{name}.pth',
                                       map_location=device, weights_only=False)
                    ms = state['model'] if isinstance(state, dict) and 'model' in state else state
                    self.model.load_state_dict(ms, strict=strict)
                    return self
                _fbt.Learner.load = _patched_load
                _fbt.Learner._patched = True
        except Exception:
            pass

        from deoldify.visualize import get_video_colorizer, show_video_in_notebook  # noqa

        log_area.info("Loading DeOldify model weights…")
        progress_bar.progress(10)
        colorizer = get_video_colorizer()
        progress_bar.progress(20)

        # Save upload to temp file if needed
        if input_mode == "Upload Video File" and video_file:
            suffix = Path(video_file.name).suffix
            tmp_input = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            tmp_input.write(video_file.getbuffer())
            tmp_input.flush()
            tmp_input.close() # Close it so other processes can read it on Windows
            input_source = tmp_input.name
            use_url = False
        else:
            input_source = video_url.strip()
            use_url = True

        log_area.info("Colorizing video (this may take a while)…")
        progress_bar.progress(25)

        out_dir = Path("video/result")
        out_dir.mkdir(parents=True, exist_ok=True)

        if use_url:
            video_path = colorizer.colorize_from_url(
                input_source, "video.mp4", render_factor, watermarked=watermarked
            )
            original_input_path = "video/source/video.mp4" # DeOldify usually saves downloaded video here
        else:
            video_path = colorizer._colorize_from_path(
                Path(input_source), render_factor=render_factor, watermarked=watermarked
            )
            original_input_path = input_source

        progress_bar.progress(70)
        log_area.info("DeOldify colorization complete. Processing audio...")

        # --- Audio Merge Step (Crucial because DeOldify drops audio) ---
        audio_merged_path = str(video_path).replace(".mp4", "_with_audio.mp4")
        
        # Check if original video has audio and merge it
        try:
            cmd_check = ["ffmpeg", "-i", str(original_input_path)]
            process = subprocess.Popen(cmd_check, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            _, stderr = process.communicate()
            
            if "Audio:" in stderr:
                log_area.info("Merging original audio back into colorized video...")
                merge_cmd = [
                    "ffmpeg", "-y",
                    "-i", str(video_path),
                    "-i", str(original_input_path),
                    "-c:v", "copy",
                    "-c:a", "aac",
                    "-map", "0:v:0",
                    "-map", "1:a:0",
                    "-shortest", # End when the shortest stream ends
                    audio_merged_path
                ]
                process = subprocess.Popen(merge_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                _, stderr_merge = process.communicate()
                
                if process.returncode == 0:
                    video_path = Path(audio_merged_path)
                    log_area.info("Audio merge complete ✓")
                else:
                    log_area.warning(f"Audio merge failed, proceeding with silent video: {stderr_merge}")
            else:
                log_area.info("No audio found in original video, skipping audio merge.")
        except Exception as e:
            log_area.warning(f"Audio merge failed, proceeding with silent video: {e}")

        # ── Post-processing enhancement ──
        final_path = str(video_path)

        if apply_enhancement and (
            abs(saturation - 1.0) > 0.02 or abs(warmth - 1.0) > 0.02 or
            abs(brightness - 1.0) > 0.02 or abs(contrast - 1.0) > 0.02
        ):
            log_area.info("Applying color enhancements…")
            enhanced_path = str(video_path).replace(".mp4", "_enhanced.mp4")

            prog_ref = [0.70]
            def update_progress(p):
                prog_ref[0] = 0.70 + p * 0.25
                progress_bar.progress(min(prog_ref[0], 0.95))

            ok_enhance = enhance_video(
                str(video_path), enhanced_path,
                saturation=saturation, warmth=warmth,
                brightness=brightness, contrast=contrast,
                progress_cb=update_progress
            )
            if ok_enhance:
                final_path = enhanced_path
                log_area.info("Color enhancement applied ✓")
            else:
                log_area.warning("Enhancement step failed — showing raw colorization.")

        progress_bar.progress(100)

        # Show in app
        output_placeholder.video(final_path)
        log_area.success("Done! Right-click the video above to save it.")

        with open(final_path, "rb") as vf:
            st.download_button(
                label="⬇  Download Colorized Video",
                data=vf,
                file_name=Path(final_path).name,
                mime="video/mp4",
            )

    except Exception as e:
        progress_bar.empty()
        log_area.error(f"Error: {e}")
        st.exception(e)


# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; font-family:'DM Mono',monospace; font-size:0.7rem; color:#8a8278; padding:1rem 0;">
Powered by <b>DeOldify</b> (jantic) · Enhanced color studio built with Streamlit<br>
<span style="letter-spacing:0.1em;">RENDER FACTOR · SATURATION · WARMTH · BRIGHTNESS · CONTRAST</span>
</div>
""", unsafe_allow_html=True)
