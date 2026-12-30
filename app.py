"""
Multilingual Voice R&D — Live STT -> LLM -> TTS Demo & White-Background Analytics.

Providers wired in:
  STT: Gladia Solaria-3, Speechmatics Melia 1, Smallest AI Pulse, Deepgram Nova-3 / Flux
  LLM: Sarvam 105B, Gnani Evon 3.5, Smallest Electron, Gemini Text
  TTS: Cartesia Sonic 3.6, Smallest AI Lightning v3.1, Google Cloud Chirp 3 HD, Deepgram Aura-2
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from providers.env import get_api_key, load_env_file
from providers.llm import METADATA as LLM_META, REGISTRY as LLM_REGISTRY
from providers.metrics import (
    compute_cer,
    compute_rtf,
    compute_wer,
    estimate_wav_duration,
    score_llm_response,
    word_diff_html,
)
from providers.sample_data import demo_llm_df, demo_stt_df, demo_tts_df
from providers.stt import METADATA as STT_META, REGISTRY as STT_REGISTRY
from providers.tts import METADATA as TTS_META, REGISTRY as TTS_REGISTRY
from ui.charts import (
    LLM_LABELS,
    STT_LABELS,
    TTS_LABELS,
    apply_white_theme,
    llm_delta_chart,
    llm_latency_score_chart,
    llm_radar_chart,
    llm_scenario_heatmap,
    pipeline_waterfall_chart,
    single_run_breakdown_chart,
    stt_scatter_chart,
    stt_wer_by_language_chart,
    tts_latency_chart,
    tts_quality_speed_chart,
)

load_env_file()

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
CASES_PATH = ROOT / "benchmarks" / "llm_test_cases.json"

STT_CSV = RESULTS / "stt_benchmark_log.csv"
LLM_CSV = RESULTS / "llm_benchmark_log.csv"
TTS_CSV = RESULTS / "tts_benchmark_log.csv"
PIPELINE_CSV = RESULTS / "pipeline_log.csv"

st.set_page_config(
    page_title="Multilingual Voice R&D | STT · LLM · TTS Benchmark |",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Crisp pure white theme CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
      .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
          background-color: #FFFFFF !important;
          color: #0F172A !important;
      }
      [data-testid="stSidebar"] {
          background-color: #F8FAFC !important;
          border-right: 1px solid #E2E8F0 !important;
      }
      .block-container {
          padding-top: 1.5rem !important;
          padding-bottom: 2.5rem !important;
          max-width: 1400px;
      }
      h1, h2, h3, h4 {
          color: #0F172A !important;
          letter-spacing: -0.02em;
      }
      .kpi-card {
          background: #FFFFFF;
          border: 1px solid #E2E8F0;
          border-radius: 12px;
          padding: 16px 18px;
          box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
      }
      .kpi-label {
          font-size: 11px;
          font-weight: 600;
          text-transform: uppercase;
          letter-spacing: 0.05em;
          color: #64748B;
          margin-bottom: 6px;
      }
      .kpi-value {
          font-size: 22px;
          font-weight: 700;
          color: #0F172A;
          line-height: 1.2;
      }
      .kpi-sub {
          font-size: 12px;
          color: #475569;
          margin-top: 4px;
      }
      .demo-banner {
          background: #FFFBEB;
          border: 1px solid #FDE68A;
          border-left: 4px solid #D97706;
          border-radius: 8px;
          padding: 10px 14px;
          color: #78350F;
          font-size: 13px;
          margin-bottom: 14px;
      }
      .status-pill {
          display: inline-block;
          padding: 2px 8px;
          border-radius: 999px;
          font-size: 11px;
          font-weight: 600;
          margin-right: 4px;
          margin-bottom: 4px;
      }
      .pill-ok { background: #DCFCE7; color: #166534; border: 1px solid #BBF7D0; }
      .pill-miss { background: #F1F5F9; color: #64748B; border: 1px solid #E2E8F0; }
      .response-card {
          background: #FFFFFF;
          border: 1px solid #E2E8F0;
          border-radius: 10px;
          padding: 14px;
          margin-bottom: 10px;
          min-height: 130px;
      }
      .stTabs [data-baseweb="tab-list"] {
          gap: 6px;
          border-bottom: 1px solid #E2E8F0;
      }
      .stTabs [data-baseweb="tab"] {
          background-color: #FFFFFF;
          border-radius: 8px 8px 0 0;
          color: #475569;
          font-weight: 500;
          padding: 8px 16px;
      }
      .stTabs [aria-selected="true"] {
          color: #2563EB !important;
          font-weight: 600;
          border-bottom: 2px solid #2563EB !important;
      }
      .diff-box {
          background: #F8FAFC;
          border: 1px solid #E2E8F0;
          border-radius: 8px;
          padding: 10px 12px;
          font-size: 14px;
          line-height: 1.6;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def append_csv(path: Path, row: dict[str, Any]) -> None:
    df = pd.DataFrame([row])
    if path.exists():
        try:
            existing_cols = list(pd.read_csv(path, nrows=0).columns)
        except Exception:
            existing_cols = []
        if existing_cols and set(df.columns) != set(existing_cols):
            # Re-align safely when columns evolve so rows never become ragged
            existing_df = pd.read_csv(path)
            combined = pd.concat([existing_df, df], ignore_index=True)
            combined.to_csv(path, index=False)
            return
        if existing_cols:
            df = df.reindex(columns=existing_cols)
        df.to_csv(path, mode="a", header=False, index=False)
    else:
        df.to_csv(path, index=False)


def read_csv_safe(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception as exc:
        st.warning(f"Could not read `{path.name}` ({exc}). Check for mismatched columns.")
        return pd.DataFrame()


def load_cases() -> list[dict[str, Any]]:
    if CASES_PATH.exists():
        with open(CASES_PATH, encoding="utf-8") as f:
            return json.load(f)
    return []


def render_kpi(label: str, value: str, sub: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">{label}</div>
          <div class="kpi-value">{value}</div>
          <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_session_key_overrides() -> dict[str, str]:
    return st.session_state.setdefault("api_keys", {})


def optional_audio_input(label: str, key: str):
    """Gracefully handle older Streamlit builds that lack st.audio_input (<1.40)."""
    audio_fn = getattr(st, "audio_input", None)
    if callable(audio_fn):
        return audio_fn(label, key=key)
    st.caption("Mic recording requires Streamlit >= 1.40; upload an audio file below instead.")
    return None


def card_container():
    """Use bordered container when supported (Streamlit >= 1.30)."""
    try:
        return st.container(border=True)
    except TypeError:
        return st.container()


def resolve_key(env_names: str | tuple[str, ...]) -> str | None:
    return get_api_key(env_names, overrides=get_session_key_overrides())


def key_status_pill(label: str, connected: bool) -> str:
    cls = "pill-ok" if connected else "pill-miss"
    dot = "●" if connected else "○"
    return f'<span class="status-pill {cls}">{dot} {label}</span>'


# ---------------------------------------------------------------------------
# Sidebar: Session API Keys & Data Mode
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### API Keys")
    st.caption("Loaded from `.env` automatically. Paste keys below for this session only (never saved to disk).")

    overrides = get_session_key_overrides()
    key_inputs = [
        ("SARVAM_API_KEY", "Sarvam AI (LLM)"),
        ("GNANI_API_KEY", "Gnani AI (LLM)"),
        ("SMALLEST_API_KEY", "Smallest AI (Pulse / Electron / Lightning)"),
        ("GEMINI_API_KEY", "Gemini Text (LLM)"),
        ("GLADIA_API_KEY", "Gladia (Solaria-3 STT)"),
        ("SPEECHMATICS_API_KEY", "Speechmatics (Melia 1 STT)"),
        ("DEEPGRAM_API_KEY", "Deepgram (Nova-3 / Flux / Aura-2)"),
        ("CARTESIA_API_KEY", "Cartesia (Sonic 3.6 TTS)"),
        ("GOOGLE_CLOUD_TTS_API_KEY", "Google Cloud Chirp 3 HD (TTS)"),
    ]
    with st.expander("Attach / edit keys", expanded=False):
        for env_name, friendly in key_inputs:
            val = st.text_input(
                friendly,
                value=overrides.get(env_name, ""),
                type="password",
                key=f"key_input_{env_name}",
                placeholder=f"env: {env_name}",
            )
            if val.strip():
                overrides[env_name] = val.strip()
            elif env_name in overrides:
                del overrides[env_name]

        sm_region = st.text_input(
            "Speechmatics Region",
            value=os.environ.get("SPEECHMATICS_REGION", "eu1"),
            help="Usually eu1 or us1.",
        )
        if sm_region.strip():
            os.environ["SPEECHMATICS_REGION"] = sm_region.strip()

    # Provider connection pills
    st.markdown("**LLM**")
    st.markdown(
        "".join(
            key_status_pill(LLM_LABELS[p], bool(resolve_key(LLM_META[p]["env_var"])))
            for p in LLM_REGISTRY
        ),
        unsafe_allow_html=True,
    )
    st.markdown("**STT**")
    st.markdown(
        "".join(
            key_status_pill(STT_LABELS[p], bool(resolve_key(STT_META[p]["env_var"])))
            for p in STT_REGISTRY
        ),
        unsafe_allow_html=True,
    )
    st.markdown("**TTS**")
    st.markdown(
        "".join(
            key_status_pill(
                TTS_LABELS[p],
                bool(resolve_key(("GOOGLE_CLOUD_TTS_API_KEY", "GOOGLE_API_KEY") if p == "google_chirp3" else TTS_META[p]["env_var"])),
            )
            for p in TTS_REGISTRY
        ),
        unsafe_allow_html=True,
    )

    st.divider()
    data_mode = st.radio(
        "Analytics data source",
        ["Auto (Live if present, else Demo)", "Live logged data only", "Illustrative demo preview"],
        index=0,
    )
    st.caption(
        "Demo preview uses clearly labeled `[DEMO_SAMPLE]` values so you can "
        "inspect every white-background plot before attaching keys."
    )


def load_analytics_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, bool]:
    live_stt = read_csv_safe(STT_CSV)
    live_llm = read_csv_safe(LLM_CSV)
    live_tts = read_csv_safe(TTS_CSV)

    if data_mode == "Illustrative demo preview":
        return demo_stt_df(), demo_llm_df(), demo_tts_df(), True

    if data_mode == "Live logged data only":
        return live_stt, live_llm, live_tts, False

    # Auto mode: use live data for any modality that has rows, otherwise fill with clearly tagged demo sample
    used_demo = False
    if live_stt.empty:
        live_stt = demo_stt_df()
        used_demo = True
    if live_llm.empty:
        live_llm = demo_llm_df()
        used_demo = True
    if live_tts.empty:
        live_tts = demo_tts_df()
        used_demo = True
    return live_stt, live_llm, live_tts, used_demo


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Multilingual Voice Intelligence | Benchmark & Demo |")
st.caption(
    "STT: Gladia Solaria-3 · Speechmatics Melia 1 · Smallest AI Pulse · Deepgram Nova-3 / Flux   |   "
    "LLM: Sarvam 105B · Gnani Evon 3.5 · Smallest Electron · Gemini Text   |   "
    "TTS: Cartesia Sonic 3.6 · Smallest Lightning v3.1 · Google Chirp 3 HD · Deepgram Aura-2"
)

tab_analytics, tab_pipeline, tab_stt, tab_llm, tab_tts, tab_logs, tab_docs = st.tabs(
    [
        "Analytics ",
        "Live Voice Pipeline",
        "STT Lab",
        "LLM Lab",
        "TTS Lab",
        "Logs & Export",
        "Documentation",
    ]
)

# ===========================================================================
# TAB 1: WHITE-BACKGROUND ANALYTICS & DIFFERENCE PLOTS
# ===========================================================================
with tab_analytics:
    stt_df, llm_df, tts_df, using_demo = load_analytics_frames()
    if using_demo:
        st.markdown(
            '<div class="demo-banner"><strong>DEMO PREVIEW DATA:</strong> One or more modalities have no live logged runs yet, '
            'so illustrative <code>DEMO_SAMPLE</code> numbers are shown to demonstrate the plots and difference analysis. '
            'Attach your API keys in the sidebar and run live benchmarks in the Pipeline / Lab tabs to switch automatically to your real results.</div>',
            unsafe_allow_html=True,
        )

    # Filter OK rows for charts where present
    llm_ok = llm_df[llm_df["ok"] == True].copy() if not llm_df.empty and "ok" in llm_df.columns else llm_df.copy()
    stt_ok = stt_df[stt_df["ok"] == True].copy() if not stt_df.empty and "ok" in stt_df.columns else stt_df.copy()
    tts_ok = tts_df[tts_df["ok"] == True].copy() if not tts_df.empty and "ok" in tts_df.columns else tts_df.copy()

    # KPI Row
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        if not llm_ok.empty:
            fast_llm = llm_ok.groupby("provider")["latency_ms"].mean().sort_values()
            p, ms = fast_llm.index[0], fast_llm.iloc[0]
            render_kpi("Fastest LLM", LLM_LABELS.get(p, p), f"{ms:.0f} ms mean latency")
        else:
            render_kpi("Fastest LLM", "—", "No LLM runs yet")
    with k2:
        if not llm_ok.empty and ("auto_score" in llm_ok.columns or "manual_result" in llm_ok.columns):
            score_col = pd.to_numeric(llm_ok.get("auto_score"), errors="coerce") if "auto_score" in llm_ok.columns else None
            if "manual_result" in llm_ok.columns:
                man = llm_ok["manual_result"].map({"Pass": 100.0, "Partial": 60.0, "Fail": 15.0})
                score_col = man.combine_first(score_col) if score_col is not None else man
            best_q = llm_ok.assign(_s=score_col).groupby("provider")["_s"].mean().sort_values(ascending=False)
            p, sc = best_q.index[0], best_q.iloc[0]
            render_kpi("Highest Quality LLM", LLM_LABELS.get(p, p), f"{sc:.1f} / 100 avg score")
        else:
            render_kpi("Highest Quality LLM", "—", "No scored runs yet")
    with k3:
        if not stt_ok.empty and "wer_pct" in stt_ok.columns and stt_ok["wer_pct"].notna().any():
            best_stt = stt_ok.groupby("provider")["wer_pct"].mean().sort_values()
            p, w = best_stt.index[0], best_stt.iloc[0]
            render_kpi("Lowest WER STT", STT_LABELS.get(p, p), f"{w:.1f}% average WER")
        else:
            render_kpi("Lowest WER STT", "—", "Provide reference transcript")
    with k4:
        if not tts_ok.empty and "ttfb_ms" in tts_ok.columns:
            best_tts = tts_ok.groupby("provider")["ttfb_ms"].mean().sort_values()
            p, t = best_tts.index[0], best_tts.iloc[0]
            render_kpi("Lowest TTFB TTS", TTS_LABELS.get(p, p), f"{t:.0f} ms to first byte")
        else:
            render_kpi("Lowest TTFB TTS", "—", "No TTS runs yet")

    st.markdown("")

    # Section 1: LLM Performance & Difference Analysis
    st.subheader("1. LLM Performance & Difference Analysis")
    if not llm_ok.empty:
        avail_llms = sorted(llm_ok["provider"].unique().tolist())
        baseline_llm = st.selectbox(
            "Select baseline LLM for difference plots",
            avail_llms,
            index=avail_llms.index("sarvam") if "sarvam" in avail_llms else 0,
            format_func=lambda p: LLM_LABELS.get(p, p),
            key="analytics_baseline_llm",
        )
        st.plotly_chart(llm_latency_score_chart(llm_ok), use_container_width=True, theme=None)
        st.plotly_chart(llm_delta_chart(llm_ok, baseline_llm), use_container_width=True, theme=None)

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(llm_scenario_heatmap(llm_ok), use_container_width=True, theme=None)
        with c2:
            st.plotly_chart(llm_radar_chart(llm_ok), use_container_width=True, theme=None)
    else:
        st.info("No LLM benchmark results yet. Run the suite in **LLM Lab** or switch to **Illustrative demo preview**.")

    st.divider()

    # Section 2: STT Performance
    st.subheader("2. STT Comparison - Gladia Solaria-3 · Speechmatics Melia 1 · Smallest Pulse · Deepgram")
    if not stt_ok.empty:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(stt_scatter_chart(stt_ok), use_container_width=True, theme=None)
        with c2:
            st.plotly_chart(stt_wer_by_language_chart(stt_ok), use_container_width=True, theme=None)
        st.caption(
            "Note: Gladia `solaria-3` is specialized for EN/FR/DE/ES/IT. For Tamil/Hindi/Indic code-switching, "
            "compare using `solaria-1` in the STT Lab model selector."
        )
    else:
        st.info("No STT results yet. Run audio comparisons in **STT Lab**.")

    st.divider()

    # Section 3: TTS Performance
    st.subheader("3. TTS Comparison — Cartesia Sonic 3.6 · Smallest Lightning v3.1 · Google Chirp 3 HD · Deepgram")
    if not tts_ok.empty:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(tts_latency_chart(tts_ok), use_container_width=True, theme=None)
        with c2:
            st.plotly_chart(tts_quality_speed_chart(tts_ok), use_container_width=True, theme=None)
    else:
        st.info("No TTS results yet. Run synthesis comparisons in **TTS Lab**.")

    st.divider()

    # Section 4: End-to-End Voice Pipeline Waterfall
    st.subheader("4. End-to-End Voice Pipeline Latency (STT + LLM + TTS TTFB)")
    if not stt_ok.empty and not llm_ok.empty and not tts_ok.empty:
        top_n = st.slider("Number of fastest stacks to plot", 4, 24, 10, key="top_n_stacks")
        st.plotly_chart(pipeline_waterfall_chart(stt_ok, llm_ok, tts_ok, top_n=top_n), use_container_width=True, theme=None)
    else:
        st.info("Need STT, LLM, and TTS results to compute end-to-end voice stack totals.")

    # Exportable Summary Table
    with st.expander("View LLM Summary & Delta Table", expanded=False):
        if not llm_ok.empty:
            summary = llm_ok.copy()
            summary["score_num"] = pd.to_numeric(summary.get("auto_score"), errors="coerce") if "auto_score" in summary.columns else None
            agg = (
                summary.groupby(["provider", "model"], as_index=False)
                .agg(
                    runs=("latency_ms", "count"),
                    mean_latency_ms=("latency_ms", "mean"),
                    p95_latency_ms=("latency_ms", lambda s: s.quantile(0.95)),
                    mean_score=("score_num", "mean"),
                    mean_tokens=("total_tokens", "mean") if "total_tokens" in summary.columns else ("latency_ms", lambda _: None),
                )
                .round(1)
            )
            agg["provider"] = agg["provider"].map(lambda p: LLM_LABELS.get(p, p))
            st.dataframe(agg, use_container_width=True, hide_index=True)
            st.download_button(
                "Download LLM summary CSV",
                agg.to_csv(index=False),
                file_name="llm_summary.csv",
                mime="text/csv",
            )


# ===========================================================================
# TAB 2: LIVE END-TO-END VOICE PIPELINE (STT -> ALL LLMs -> TTS)
# ===========================================================================
with tab_pipeline:
    st.subheader("Live Voice Agent Demo: Audio → STT → Compare All 4 LLMs → TTS")
    st.caption(
        "Record or upload one utterance, transcribe it with your chosen STT, fan out the **exact same transcript** "
        "to Sarvam 105B, Gnani Evon 3.5, Smallest Electron, and Gemini Text side-by-side, and listen to any reply via TTS."
    )

    col_in1, col_in2 = st.columns([1.2, 1])
    with col_in1:
        audio_rec = optional_audio_input("Record voice utterance (browser mic)", key="pipe_mic")
        audio_up = st.file_uploader("Or upload audio file", type=["wav", "mp3", "m4a", "ogg", "webm"], key="pipe_upload")
        pipe_text_override = st.text_input(
            "Or skip STT and type a transcript directly",
            placeholder="e.g. Enakku office ku poganum, oru cab book pannunga please",
            key="pipe_text_override",
        )
    with col_in2:
        pipe_stt = st.selectbox("STT Engine", list(STT_REGISTRY.keys()), format_func=lambda k: STT_LABELS[k], key="pipe_stt")
        pipe_stt_model = st.selectbox("STT Model", STT_META[pipe_stt]["models"], key="pipe_stt_model")
        pipe_lang = st.selectbox("Language Hint", ["multi", "en", "hi", "ta", "gu", "mr", "bn", "ur"], key="pipe_lang")
        pipe_llms = st.multiselect(
            "LLMs to compare side-by-side",
            list(LLM_REGISTRY.keys()),
            default=list(LLM_REGISTRY.keys()),
            format_func=lambda k: LLM_LABELS[k],
            key="pipe_llms",
        )
        pipe_tts = st.selectbox("TTS Engine for playback", list(TTS_REGISTRY.keys()), format_func=lambda k: TTS_LABELS[k], key="pipe_tts")
        pipe_sys = st.text_input(
            "System prompt",
            value="You are a concise, helpful Indian multilingual voice assistant. Reply in the same language mix the user used in 1-2 short spoken sentences.",
            key="pipe_sys",
        )

    if st.button("Run Live Pipeline", type="primary"):
        audio_src = audio_rec or audio_up
        transcript = pipe_text_override.strip()
        stt_ms = 0.0
        stt_error = ""

        if not transcript and audio_src is not None:
            raw_bytes = audio_src.getvalue()
            fname = getattr(audio_src, "name", "recording.wav")
            with st.spinner(f"Transcribing with {STT_LABELS[pipe_stt]} ({pipe_stt_model})..."):
                stt_res = STT_REGISTRY[pipe_stt].transcribe(
                    raw_bytes,
                    filename=fname,
                    language=pipe_lang,
                    model=pipe_stt_model,
                    api_key=resolve_key(STT_META[pipe_stt]["env_var"]),
                )
            stt_ms = stt_res.latency_ms
            if stt_res.ok:
                transcript = stt_res.transcript
                st.success(f"STT ({STT_LABELS[pipe_stt]} · {stt_ms:.0f} ms): **{transcript}**")
            else:
                stt_error = stt_res.error
                st.error(f"STT failed: {stt_error}")
        elif not transcript:
            st.warning("Record audio, upload a file, or type a transcript to run the pipeline.")

        if transcript and pipe_llms:
            messages = [{"role": "system", "content": pipe_sys}, {"role": "user", "content": transcript}]
            cols = st.columns(len(pipe_llms))
            breakdown_rows = []
            for idx, llm_key in enumerate(pipe_llms):
                with cols[idx]:
                    with st.spinner(f"Calling {LLM_LABELS[llm_key]}..."):
                        lres = LLM_REGISTRY[llm_key].generate(
                            messages,
                            api_key=resolve_key(LLM_META[llm_key]["env_var"]),
                        )
                    st.markdown(f"#### {LLM_LABELS[llm_key]}")
                    if lres.ok:
                        st.caption(f"Model: `{lres.model}` · **{lres.latency_ms:.0f} ms** · {lres.total_tokens or '?'} tokens")
                        st.markdown(f'<div class="response-card">{lres.text}</div>', unsafe_allow_html=True)

                        tts_key_env = ("GOOGLE_CLOUD_TTS_API_KEY", "GOOGLE_API_KEY") if pipe_tts == "google_chirp3" else TTS_META[pipe_tts]["env_var"]
                        tres = TTS_REGISTRY[pipe_tts].synthesize(
                            lres.text,
                            language=pipe_lang,
                            api_key=resolve_key(tts_key_env),
                        )
                        if tres.ok and tres.audio_bytes:
                            st.audio(tres.audio_bytes, format=f"audio/{tres.audio_format}")
                            st.caption(f"TTS TTFB: **{tres.ttfb_ms:.0f} ms** · Total: {tres.total_latency_ms:.0f} ms")
                        else:
                            st.caption(f"TTS skipped: {tres.error}")

                        breakdown_rows.append(
                            {
                                "label": LLM_LABELS[llm_key],
                                "STT": round(stt_ms, 0),
                                "LLM": round(lres.latency_ms, 0),
                                "TTS": round(tres.ttfb_ms if tres.ok else 0, 0),
                            }
                        )
                        append_csv(
                            PIPELINE_CSV,
                            {
                                "timestamp": datetime.now(timezone.utc).isoformat(),
                                "stt_provider": pipe_stt if not pipe_text_override.strip() else "typed",
                                "stt_ms": round(stt_ms, 1),
                                "llm_provider": llm_key,
                                "llm_ms": round(lres.latency_ms, 1),
                                "tts_provider": pipe_tts,
                                "tts_ttfb_ms": round(tres.ttfb_ms if tres.ok else 0, 1),
                                "total_ms": round(stt_ms + lres.latency_ms + (tres.ttfb_ms if tres.ok else 0), 1),
                                "transcript": transcript,
                                "response": lres.text,
                            },
                        )
                    else:
                        st.error(lres.error)

            if breakdown_rows:
                st.plotly_chart(single_run_breakdown_chart(breakdown_rows), use_container_width=True, theme=None)


# ===========================================================================
# TAB 3: STT LAB
# ===========================================================================
with tab_stt:
    st.subheader("STT Comparison Lab — Gladia · Speechmatics · Smallest Pulse · Deepgram")

    c1, c2 = st.columns([1.2, 1])
    with c1:
        stt_rec = optional_audio_input("Record test clip", key="stt_mic")
        stt_up = st.file_uploader("Or upload test audio", type=["wav", "mp3", "m4a", "ogg", "webm"], key="stt_upload")
        stt_ref = st.text_area("Reference transcript (for WER / CER & word-diff)", key="stt_ref")
    with c2:
        stt_lang_label = st.selectbox(
            "Test language label (for plots)",
            ["Tamil-English", "Hindi-English", "English", "Gujarati-English", "Marathi-English", "Bengali-English", "Urdu-English", "Other"],
            key="stt_lang_label",
        )
        stt_lang_code = st.selectbox("API language hint", ["multi", "auto", "en", "hi", "ta", "gu", "mr", "bn", "ur"], key="stt_lang_code")
        stt_selected = st.multiselect(
            "STT providers to run",
            list(STT_REGISTRY.keys()),
            default=list(STT_REGISTRY.keys()),
            format_func=lambda k: STT_LABELS[k],
            key="stt_selected",
        )
        model_choices = {}
        for p in stt_selected:
            model_choices[p] = st.selectbox(
                f"{STT_LABELS[p]} model",
                STT_META[p]["models"],
                key=f"stt_model_{p}",
            )

    if st.button("Run STT Comparison", type="primary"):
        src = stt_rec or stt_up
        if src is None:
            st.warning("Upload or record an audio clip first.")
        elif not stt_selected:
            st.warning("Select at least one STT provider.")
        else:
            raw_bytes = src.getvalue()
            fname = getattr(src, "name", "clip.wav")
            wav_dur = estimate_wav_duration(raw_bytes)
            results_rows = []

            for p in stt_selected:
                with st.spinner(f"Transcribing with {STT_LABELS[p]} ({model_choices[p]})..."):
                    res = STT_REGISTRY[p].transcribe(
                        raw_bytes,
                        filename=fname,
                        language=stt_lang_code,
                        model=model_choices[p],
                        api_key=resolve_key(STT_META[p]["env_var"]),
                    )
                dur = res.audio_duration_s or wav_dur
                wer_val = compute_wer(stt_ref, res.transcript) if res.ok and stt_ref.strip() else None
                cer_val = compute_cer(stt_ref, res.transcript) if res.ok and stt_ref.strip() else None
                rtf_val = compute_rtf(res.latency_ms, dur) if res.ok else None

                row = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "provider": p,
                    "model": res.model,
                    "language": stt_lang_label,
                    "ok": res.ok,
                    "latency_ms": round(res.latency_ms, 1),
                    "wer_pct": wer_val,
                    "cer_pct": cer_val,
                    "rtf": rtf_val,
                    "confidence": round(res.confidence, 3) if isinstance(res.confidence, (int, float)) else None,
                    "detected_language": res.detected_language,
                    "reference": stt_ref,
                    "transcript": res.transcript,
                    "error": res.error,
                    "source": "LIVE",
                }
                append_csv(STT_CSV, row)
                results_rows.append(row)

                with card_container():
                    hc1, hc2, hc3, hc4 = st.columns([2, 1, 1, 1])
                    hc1.markdown(f"**{STT_LABELS[p]}** (`{res.model}`)")
                    hc2.metric("Latency", f"{res.latency_ms:.0f} ms")
                    hc3.metric("WER", f"{wer_val:.1f}%" if wer_val is not None else "—")
                    hc4.metric("RTF", f"{rtf_val:.2f}×" if rtf_val is not None else "—")
                    if res.ok:
                        if stt_ref.strip():
                            st.markdown(f'<div class="diff-box">{word_diff_html(stt_ref, res.transcript)}</div>', unsafe_allow_html=True)
                        else:
                            st.write(res.transcript)
                        st.caption(f"Detected language: `{res.detected_language}` · Confidence: `{row['confidence']}`")
                    else:
                        st.error(res.error)

            ok_df = pd.DataFrame([r for r in results_rows if r["ok"]])
            if not ok_df.empty:
                st.success(f"Saved {len(results_rows)} STT result(s) to `{STT_CSV.name}`.")


# ===========================================================================
# TAB 4: LLM LAB
# ===========================================================================
with tab_llm:
    st.subheader("LLM Benchmark Lab | Sarvam 105B · Gnani Evon 3.5 · Smallest Electron · Gemini Text |")
    mode_llm = st.radio(
        "Run mode",
        ["Full Benchmark Suite (8 cases)", "Single Prompt Comparison"],
        horizontal=True,
        key="llm_mode",
    )

    sel_llms = st.multiselect(
        "LLMs to benchmark",
        list(LLM_REGISTRY.keys()),
        default=list(LLM_REGISTRY.keys()),
        format_func=lambda k: LLM_LABELS[k],
        key="lab_llms",
    )

    if mode_llm == "Full Benchmark Suite (8 cases)":
        cases = load_cases()
        case_ids = st.multiselect(
            "Select test cases",
            [c["id"] for c in cases],
            default=[c["id"] for c in cases],
            key="lab_case_ids",
        )
        if st.button("Run Selected Benchmark Suite", type="primary"):
            selected_cases = [c for c in cases if c["id"] in case_ids]
            total_steps = max(1, len(selected_cases) * len(sel_llms))
            prog = st.progress(0, text="Starting benchmark...")
            done = 0
            collected = []

            for case in selected_cases:
                for p in sel_llms:
                    prog.progress(done / total_steps, text=f"{case['id']} → {LLM_LABELS[p]}...")
                    kwargs = {"tools": case["tools"]} if "tools" in case else {}
                    res = LLM_REGISTRY[p].generate(
                        case["messages"],
                        api_key=resolve_key(LLM_META[p]["env_var"]),
                        **kwargs,
                    )
                    scored = score_llm_response(case, res.text, res.raw, ok=res.ok)
                    row = {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "case_id": case["id"],
                        "scenario": case["scenario"],
                        "language": case.get("language", ""),
                        "provider": p,
                        "model": res.model,
                        "ok": res.ok,
                        "latency_ms": round(res.latency_ms, 1),
                        "prompt_tokens": res.prompt_tokens,
                        "completion_tokens": res.completion_tokens,
                        "total_tokens": res.total_tokens,
                        "auto_score": scored["score"],
                        "auto_label": scored["auto_label"],
                        "score_reason": scored["reason"],
                        "error": res.error,
                        "response_text": res.text,
                        "expected_behaviour": case.get("expected_behaviour", ""),
                        "manual_result": "",
                        "source": "LIVE",
                    }
                    append_csv(LLM_CSV, row)
                    collected.append(row)
                    done += 1

            prog.progress(1.0, text="Completed!")
            cdf = pd.DataFrame(collected)
            ok_cdf = cdf[cdf["ok"] == True]
            if not ok_cdf.empty:
                st.plotly_chart(llm_latency_score_chart(ok_cdf), use_container_width=True, theme=None)
                st.plotly_chart(llm_scenario_heatmap(ok_cdf), use_container_width=True, theme=None)
            st.dataframe(
                cdf[["case_id", "scenario", "provider", "ok", "latency_ms", "total_tokens", "auto_score", "auto_label", "response_text", "error"]],
                use_container_width=True,
                hide_index=True,
            )
            st.success(f"Logged {len(collected)} LLM results to `{LLM_CSV.name}`.")
    else:
        sp_scenario = st.selectbox(
            "Scenario tag",
            ["code_mixed_intent", "language_retention", "acknowledgement", "interruption", "context_retention", "tool_calling"],
            key="sp_scenario",
        )
        sp_sys = st.text_area("System prompt", value="You are a helpful Indian multilingual voice assistant. Reply in the same language mix the user used.", key="sp_sys")
        sp_user = st.text_area("User prompt", value="Enakku office ku poganum, oru cab book pannunga please", key="sp_user")
        if st.button("Compare LLMs on This Prompt", type="primary") and sel_llms:
            messages = [{"role": "system", "content": sp_sys}, {"role": "user", "content": sp_user}]
            cols = st.columns(len(sel_llms))
            rows = []
            for idx, p in enumerate(sel_llms):
                with cols[idx]:
                    with st.spinner(f"Calling {LLM_LABELS[p]}..."):
                        res = LLM_REGISTRY[p].generate(messages, api_key=resolve_key(LLM_META[p]["env_var"]))
                    st.markdown(f"**{LLM_LABELS[p]}**")
                    if res.ok:
                        st.metric("Latency", f"{res.latency_ms:.0f} ms")
                        st.markdown(f'<div class="response-card">{res.text}</div>', unsafe_allow_html=True)
                        st.caption(f"Tokens: {res.total_tokens or '?'}")
                    else:
                        st.error(res.error)
                    row = {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "case_id": "custom",
                        "scenario": sp_scenario,
                        "language": "Custom",
                        "provider": p,
                        "model": res.model,
                        "ok": res.ok,
                        "latency_ms": round(res.latency_ms, 1),
                        "prompt_tokens": res.prompt_tokens,
                        "completion_tokens": res.completion_tokens,
                        "total_tokens": res.total_tokens,
                        "auto_score": 70 if res.ok else 0,
                        "auto_label": "Partial" if res.ok else "Fail",
                        "error": res.error,
                        "response_text": res.text,
                        "expected_behaviour": "",
                        "manual_result": "",
                        "source": "LIVE",
                    }
                    append_csv(LLM_CSV, row)
                    rows.append(row)


# ===========================================================================
# TAB 5: TTS LAB
# ===========================================================================
with tab_tts:
    st.subheader("TTS Comparison Lab — Cartesia Sonic 3.6 · Smallest Lightning v3.1 · Google Chirp 3 HD · Deepgram")

    c1, c2 = st.columns([1.3, 1])
    with c1:
        tts_text = st.text_area(
            "Text to synthesize",
            value="Vanakkam! Ungal cab booking confirm aagiduchi, 5 nimishathula pickup point ku varum.",
            height=110,
            key="tts_text",
        )
        tts_lang_label = st.selectbox(
            "Language tag",
            ["Tamil-English", "Hindi-English", "English", "Gujarati-English", "Marathi-English", "Bengali-English", "Urdu-English"],
            key="tts_lang_label",
        )
        tts_lang_code = st.selectbox("API locale hint", ["en-IN", "en-US", "hi-IN", "ta-IN", "gu-IN", "mr-IN", "bn-IN", "ur-IN"], key="tts_lang_code")
    with c2:
        tts_selected = st.multiselect(
            "TTS providers to synthesize",
            list(TTS_REGISTRY.keys()),
            default=list(TTS_REGISTRY.keys()),
            format_func=lambda k: TTS_LABELS[k],
            key="tts_selected",
        )
        voice_overrides: dict[str, str] = {}
        for p in tts_selected:
            voice_overrides[p] = st.text_input(
                f"{TTS_LABELS[p]} voice",
                value=TTS_META[p]["default_voice"],
                key=f"tts_voice_{p}",
                help=TTS_META[p]["notes"],
            )

    if st.button("Synthesize & Compare", type="primary") and tts_selected and tts_text.strip():
        cols = st.columns(len(tts_selected))
        for idx, p in enumerate(tts_selected):
            env_name = ("GOOGLE_CLOUD_TTS_API_KEY", "GOOGLE_API_KEY") if p == "google_chirp3" else TTS_META[p]["env_var"]
            with cols[idx]:
                with st.spinner(f"Synthesizing {TTS_LABELS[p]}..."):
                    res = TTS_REGISTRY[p].synthesize(
                        tts_text,
                        voice=voice_overrides.get(p),
                        language=tts_lang_code,
                        api_key=resolve_key(env_name),
                    )
                st.markdown(f"#### {TTS_LABELS[p]}")
                if res.ok and res.audio_bytes:
                    st.audio(res.audio_bytes, format=f"audio/{res.audio_format}")
                    st.metric("TTFB", f"{res.ttfb_ms:.0f} ms")
                    st.caption(
                        f"Total: **{res.total_latency_ms:.0f} ms** · "
                        f"Speed: **{(res.chars_per_sec or 0):.0f} chars/s** · Voice: `{res.voice}`"
                    )
                    rating = st.slider("Naturalness rating", 1, 5, 4, key=f"tts_rate_{p}")
                    st.session_state[f"last_tts_{p}"] = (res, rating)
                else:
                    st.error(res.error)
                append_csv(
                    TTS_CSV,
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "provider": p,
                        "model": res.model,
                        "language": tts_lang_label,
                        "voice": res.voice,
                        "ok": res.ok,
                        "ttfb_ms": round(res.ttfb_ms, 1),
                        "total_latency_ms": round(res.total_latency_ms, 1),
                        "chars_per_sec": round(res.chars_per_sec, 1) if res.chars_per_sec else None,
                        "char_count": res.char_count,
                        "rating": 4 if res.ok else None,
                        "text": tts_text,
                        "error": res.error,
                        "source": "LIVE",
                    },
                )
        st.success(f"Logged {len(tts_selected)} TTS run(s) to `{TTS_CSV.name}`.")


# ===========================================================================
# TAB 6: LOGS & EXPORT
# ===========================================================================
with tab_logs:
    st.subheader("Collected Live Benchmark Logs")
    log_choice = st.selectbox(
        "Dataset",
        ["LLM log", "STT log", "TTS log", "Pipeline log"],
        key="log_choice",
    )
    path_map = {
        "LLM log": LLM_CSV,
        "STT log": STT_CSV,
        "TTS log": TTS_CSV,
        "Pipeline log": PIPELINE_CSV,
    }
    target_path = path_map[log_choice]
    ldf = read_csv_safe(target_path)
    if ldf.empty:
        st.info(f"No rows in `{target_path.name}` yet.")
    else:
        st.dataframe(ldf, use_container_width=True, hide_index=True)
        c1, c2 = st.columns([1, 4])
        c1.download_button(
            "Download CSV",
            ldf.to_csv(index=False),
            file_name=target_path.name,
            mime="text/csv",
        )
        if c2.button(f"Clear {target_path.name}"):
            target_path.unlink(missing_ok=True)
            st.rerun()


# ===========================================================================
# TAB 7: DOCUMENTATION (Dual Non-Technical & Technical Guide)
# ===========================================================================
def _render_doc_markdown(md_text: str) -> None:
    """Render markdown cleanly on white BG, replacing mermaid fences with an inline flow visual."""
    marker_start = "```mermaid"
    if marker_start not in md_text:
        st.markdown(md_text)
        return

    before, rest = md_text.split(marker_start, 1)
    if before.strip():
        st.markdown(before)

    if "```" in rest:
        mermaid_src, after = rest.split("```", 1)
    else:
        mermaid_src, after = rest, ""

    st.markdown(
        """
        <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:12px;padding:18px 16px;margin:12px 0;">
          <div style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;color:#64748B;margin-bottom:12px;">
            End-to-End Voice Pipeline Architecture
          </div>
          <div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;font-size:13px;">
            <div style="background:#FFFFFF;border:1px solid #CBD5E1;border-radius:8px;padding:10px 12px;min-width:140px;">
              <div style="font-weight:700;color:#0F172A;">1. User Audio</div>
              <div style="color:#475569;font-size:11px;">Mic / Upload</div>
            </div>
            <div style="color:#64748B;font-weight:700;">→</div>
            <div style="background:#FFFFFF;border:1px solid #0D9488;border-radius:8px;padding:10px 12px;min-width:170px;">
              <div style="font-weight:700;color:#0F766E;">2. STT (Listener)</div>
              <div style="color:#475569;font-size:11px;">Gladia · Speechmatics · Pulse · Deepgram</div>
            </div>
            <div style="color:#64748B;font-weight:700;">→</div>
            <div style="background:#FFFFFF;border:1px solid #2563EB;border-radius:8px;padding:10px 12px;min-width:170px;">
              <div style="font-weight:700;color:#1D4ED8;">3. LLM (Brain)</div>
              <div style="color:#475569;font-size:11px;">Sarvam · Gnani · Electron · Gemini Text</div>
            </div>
            <div style="color:#64748B;font-weight:700;">→</div>
            <div style="background:#FFFFFF;border:1px solid #7C3AED;border-radius:8px;padding:10px 12px;min-width:170px;">
              <div style="font-weight:700;color:#6D28D9;">4. TTS (Speaker)</div>
              <div style="color:#475569;font-size:11px;">Cartesia · Lightning · Chirp 3 · Aura-2</div>
            </div>
            <div style="color:#64748B;font-weight:700;">→</div>
            <div style="background:#FFFFFF;border:1px solid #CBD5E1;border-radius:8px;padding:10px 12px;min-width:140px;">
              <div style="font-weight:700;color:#0F172A;">5. Output &amp; Logs</div>
              <div style="color:#475569;font-size:11px;">Audio · CSV · White-BG Plots</div>
            </div>
          </div>
          <div style="margin-top:10px;font-size:11px;color:#475569;">
            All 3 stages feed <code>providers/metrics.py</code> (WER, CER, RTF, Diff, Auto-Score) → <code>results/*.csv</code> → <code>ui/charts.py</code> (with <code>DEMO_SAMPLE</code> preview fallback when live logs are empty).
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.expander("View raw Mermaid diagram source", expanded=False):
        st.code(mermaid_src.strip(), language="mermaid")

    if after.strip():
        _render_doc_markdown(after)


def _split_doc_sections(md_text: str) -> list[tuple[str, str]]:
    """Split markdown into (heading, content) pairs by top-level ## sections."""
    lines = md_text.splitlines()
    sections: list[tuple[str, str]] = []
    current_title = "Overview"
    buf: list[str] = []
    in_code = False

    for line in lines:
        if line.strip().startswith("```"):
            in_code = not in_code
        if not in_code and line.startswith("## "):
            if buf:
                content = "\n".join(buf).strip()
                if content:
                    sections.append((current_title, content))
            current_title = line[3:].strip()
            buf = [line]
        else:
            buf.append(line)

    if buf:
        content = "\n".join(buf).strip()
        if content:
            sections.append((current_title, content))
    return sections


with tab_docs:
    doc_path = ROOT / "DOCUMENTATION.md"
    if not doc_path.exists():
        st.warning("`DOCUMENTATION.md` was not found in the project root.")
    else:
        doc_text = doc_path.read_text(encoding="utf-8")
        sections = _split_doc_sections(doc_text)
        section_titles = ["All sections"] + [t for t, _ in sections]

        dc1, dc2, dc3 = st.columns([2, 2, 1])
        with dc1:
            selected_section = st.selectbox(
                "Jump to section",
                section_titles,
                key="doc_section_select",
            )
        with dc2:
            doc_query = st.text_input(
                "Search documentation",
                placeholder="e.g. WER, TTFB, solaria-3, Sarvam, tool_calls",
                key="doc_search_query",
            ).strip()
        with dc3:
            st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
            st.download_button(
                "Download .md",
                doc_text,
                file_name="DOCUMENTATION.md",
                mime="text/markdown",
                use_container_width=True,
            )

        if doc_query:
            q_low = doc_query.lower()
            matches = [(t, c) for t, c in sections if q_low in t.lower() or q_low in c.lower()]
            if not matches:
                st.info(f"No sections matched `{doc_query}`.")
            else:
                st.caption(f"Showing {len(matches)} section(s) matching `{doc_query}`")
                for _, body in matches:
                    _render_doc_markdown(body)
                    st.divider()
        elif selected_section == "All sections":
            _render_doc_markdown(doc_text)
        else:
            for title, body in sections:
                if title == selected_section:
                    _render_doc_markdown(body)
                    break
