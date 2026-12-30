"""
Publication-grade pure white-background Plotly charts for STT, LLM, TTS,
and end-to-end voice pipeline benchmarking.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Crisp, accessible color palette tuned for white backgrounds
LLM_COLORS = {
    "sarvam": "#2563EB",            # Royal Blue
    "gnani": "#0D9488",             # Teal
    "smallest_electron": "#EA580C", # Burnt Orange
    "gemini_text": "#7C3AED",       # Violet
}
LLM_LABELS = {
    "sarvam": "Sarvam 105B",
    "gnani": "Gnani Evon 3.5",
    "smallest_electron": "Smallest Electron",
    "gemini_text": "Gemini Text",
}

STT_COLORS = {
    "gladia": "#DB2777",          # Rose
    "speechmatics": "#2563EB",    # Blue
    "smallest_pulse": "#EA580C",  # Orange
    "deepgram_stt": "#0D9488",    # Teal
}
STT_LABELS = {
    "gladia": "Gladia Solaria-3",
    "speechmatics": "Speechmatics Melia 1",
    "smallest_pulse": "Smallest AI Pulse",
    "deepgram_stt": "Deepgram Nova-3 / Flux",
}

TTS_COLORS = {
    "cartesia": "#7C3AED",           # Violet
    "smallest_lightning": "#EA580C", # Orange
    "google_chirp3": "#2563EB",      # Blue
    "deepgram_tts": "#0D9488",       # Teal
}
TTS_LABELS = {
    "cartesia": "Cartesia Sonic 3.6",
    "smallest_lightning": "Smallest Lightning v3.1",
    "google_chirp3": "Google Chirp 3 HD",
    "deepgram_tts": "Deepgram Aura-2",
}

STAGE_COLORS = {
    "STT": "#0D9488",
    "LLM": "#2563EB",
    "TTS": "#7C3AED",
}

FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"


def apply_white_theme(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        title=dict(
            text=title,
            x=0.01,
            xanchor="left",
            font=dict(size=15, color="#0F172A", family=FONT_FAMILY),
        ) if title else None,
        font=dict(family=FONT_FAMILY, color="#1E293B", size=12),
        margin=dict(l=48, r=24, t=54 if title else 28, b=46),
        legend=dict(
            bgcolor="#FFFFFF",
            bordercolor="#E2E8F0",
            borderwidth=1,
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=11, color="#334155"),
        ),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor="#CBD5E1",
            font=dict(color="#0F172A", size=12, family=FONT_FAMILY),
        ),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="#F1F5F9",
        linecolor="#CBD5E1",
        zerolinecolor="#CBD5E1",
        tickfont=dict(color="#334155"),
        title_font=dict(color="#475569"),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#F1F5F9",
        linecolor="#CBD5E1",
        zerolinecolor="#CBD5E1",
        tickfont=dict(color="#334155"),
        title_font=dict(color="#475569"),
    )
    return fig


def _score_series(df: pd.DataFrame) -> pd.Series:
    if "auto_score" in df.columns:
        return pd.to_numeric(df["auto_score"], errors="coerce")
    mapping = {"Pass": 100.0, "Partial": 60.0, "Fail": 15.0}
    if "manual_result" in df.columns:
        return df["manual_result"].map(mapping)
    return pd.Series([None] * len(df), index=df.index)


def llm_latency_score_chart(df: pd.DataFrame) -> go.Figure:
    work = df.copy()
    work["score_num"] = _score_series(work)
    if "manual_result" in work.columns:
        manual_map = {"Pass": 100.0, "Partial": 60.0, "Fail": 15.0}
        override = work["manual_result"].map(manual_map)
        work["score_num"] = override.combine_first(work["score_num"])

    grp = (
        work.groupby("provider", as_index=False)
        .agg(
            mean_latency=("latency_ms", "mean"),
            p95_latency=("latency_ms", lambda s: s.quantile(0.95)),
            mean_score=("score_num", "mean"),
        )
        .sort_values("mean_latency")
    )
    labels = [LLM_LABELS.get(p, p) for p in grp["provider"]]
    colors = [LLM_COLORS.get(p, "#64748B") for p in grp["provider"]]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Mean Latency (ms) — lower is faster", "Quality Score (0–100) — higher is better"),
        horizontal_spacing=0.14,
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=grp["mean_latency"].round(0),
            marker_color=colors,
            text=[f"{v:.0f} ms" for v in grp["mean_latency"]],
            textposition="outside",
            showlegend=False,
            hovertemplate="<b>%{x}</b><br>Mean: %{y:.0f} ms<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=grp["mean_score"].fillna(0).round(1),
            marker_color=colors,
            text=[f"{v:.1f}" for v in grp["mean_score"].fillna(0)],
            textposition="outside",
            showlegend=False,
            hovertemplate="<b>%{x}</b><br>Score: %{y:.1f}/100<extra></extra>",
        ),
        row=1,
        col=2,
    )
    apply_white_theme(fig, "LLM Performance Overview", height=360)
    fig.update_yaxes(title_text="ms", row=1, col=1, rangemode="tozero")
    fig.update_yaxes(title_text="Score", row=1, col=2, range=[0, 112])
    return fig


def llm_delta_chart(df: pd.DataFrame, baseline: str) -> go.Figure:
    """Diverging difference chart vs the chosen baseline LLM."""
    work = df.copy()
    work["score_num"] = _score_series(work)
    if "manual_result" in work.columns:
        override = work["manual_result"].map({"Pass": 100.0, "Partial": 60.0, "Fail": 15.0})
        work["score_num"] = override.combine_first(work["score_num"])

    grp = work.groupby("provider", as_index=False).agg(
        mean_latency=("latency_ms", "mean"),
        mean_score=("score_num", "mean"),
    )
    if baseline not in set(grp["provider"]):
        baseline = grp.iloc[0]["provider"]

    base_row = grp[grp["provider"] == baseline].iloc[0]
    grp["latency_delta_ms"] = grp["mean_latency"] - base_row["mean_latency"]
    grp["score_delta_pts"] = grp["mean_score"] - base_row["mean_score"]
    grp["label"] = grp["provider"].map(lambda p: LLM_LABELS.get(p, p))
    grp = grp.sort_values("latency_delta_ms")

    lat_colors = [
        "#64748B" if p == baseline else ("#059669" if d <= 0 else "#DC2626")
        for p, d in zip(grp["provider"], grp["latency_delta_ms"])
    ]
    scr_colors = [
        "#64748B" if p == baseline else ("#059669" if d >= 0 else "#DC2626")
        for p, d in zip(grp["provider"], grp["score_delta_pts"])
    ]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"Latency Diff vs {LLM_LABELS.get(baseline, baseline)} (ms)",
            f"Quality Diff vs {LLM_LABELS.get(baseline, baseline)} (pts)",
        ),
        horizontal_spacing=0.18,
    )
    fig.add_trace(
        go.Bar(
            y=grp["label"],
            x=grp["latency_delta_ms"].round(0),
            orientation="h",
            marker_color=lat_colors,
            text=[
                "Baseline" if p == baseline else f"{d:+.0f} ms"
                for p, d in zip(grp["provider"], grp["latency_delta_ms"])
            ],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            y=grp["label"],
            x=grp["score_delta_pts"].fillna(0).round(1),
            orientation="h",
            marker_color=scr_colors,
            text=[
                "Baseline" if p == baseline else f"{d:+.1f} pts"
                for p, d in zip(grp["provider"], grp["score_delta_pts"].fillna(0))
            ],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.add_vline(x=0, line_width=1.2, line_color="#475569", row=1, col=1)
    fig.add_vline(x=0, line_width=1.2, line_color="#475569", row=1, col=2)

    apply_white_theme(fig, f"Difference Analysis vs {LLM_LABELS.get(baseline, baseline)} (green = better)", height=340)
    fig.update_layout(margin=dict(l=120, r=48, t=58, b=42))
    return fig


def llm_scenario_heatmap(df: pd.DataFrame) -> go.Figure:
    work = df.copy()
    work["score_num"] = _score_series(work)
    if "manual_result" in work.columns:
        override = work["manual_result"].map({"Pass": 100.0, "Partial": 60.0, "Fail": 15.0})
        work["score_num"] = override.combine_first(work["score_num"])

    piv = work.pivot_table(index="scenario", columns="provider", values="score_num", aggfunc="mean")
    if piv.empty:
        return apply_white_theme(go.Figure(), "Scenario × LLM Quality Matrix", height=320)

    col_labels = [LLM_LABELS.get(c, c) for c in piv.columns]
    row_labels = [r.replace("_", " ").title() for r in piv.index]
    z = piv.values

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=col_labels,
            y=row_labels,
            zmin=0,
            zmax=100,
            colorscale=[
                [0.0, "#FEE2E2"],
                [0.5, "#FEF9C3"],
                [0.75, "#DBEAFE"],
                [1.0, "#2563EB"],
            ],
            text=[[f"{v:.0f}" if pd.notna(v) else "—" for v in row] for row in z],
            texttemplate="%{text}",
            textfont=dict(size=12, color="#0F172A"),
            hovertemplate="<b>%{y}</b><br>%{x}: %{z:.1f}/100<extra></extra>",
            colorbar=dict(title="Score", tickfont=dict(color="#334155")),
        )
    )
    apply_white_theme(fig, "Scenario × LLM Quality Matrix (0–100)", height=360)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return fig


def llm_radar_chart(df: pd.DataFrame) -> go.Figure:
    work = df.copy()
    work["score_num"] = _score_series(work)
    if "manual_result" in work.columns:
        override = work["manual_result"].map({"Pass": 100.0, "Partial": 60.0, "Fail": 15.0})
        work["score_num"] = override.combine_first(work["score_num"])

    scenarios = sorted(work["scenario"].dropna().unique().tolist())
    max_lat = float(work["latency_ms"].max()) if not work.empty and work["latency_ms"].max() > 0 else 1000.0
    categories = [s.replace("_", " ").title() for s in scenarios] + ["Speed Index"]

    fig = go.Figure()
    for provider in sorted(work["provider"].unique()):
        sub = work[work["provider"] == provider]
        vals = []
        for s in scenarios:
            s_vals = sub[sub["scenario"] == s]["score_num"].dropna()
            vals.append(float(s_vals.mean()) if not s_vals.empty else 0.0)
        mean_lat = float(sub["latency_ms"].mean())
        speed_idx = max(0.0, min(100.0, (1.0 - (mean_lat / (max_lat * 1.15))) * 100.0))
        vals.append(speed_idx)

        # Close polygon
        r_vals = vals + [vals[0]]
        t_vals = categories + [categories[0]]
        color = LLM_COLORS.get(provider, "#64748B")
        hex_c = color.lstrip("#")
        rgb = tuple(int(hex_c[i : i + 2], 16) for i in (0, 2, 4))
        fig.add_trace(
            go.Scatterpolar(
                r=r_vals,
                theta=t_vals,
                fill="toself",
                name=LLM_LABELS.get(provider, provider),
                line=dict(color=color, width=2),
                fillcolor=f"rgba({rgb[0]},{rgb[1]},{rgb[2]},0.10)",
            )
        )

    apply_white_theme(fig, "Multi-Dimension LLM Profile", height=390)
    fig.update_layout(
        polar=dict(
            bgcolor="#FFFFFF",
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="#E2E8F0", tickfont=dict(size=10, color="#64748B")),
            angularaxis=dict(gridcolor="#E2E8F0", tickfont=dict(size=11, color="#334155")),
        ),
        margin=dict(l=60, r=60, t=74, b=40),
    )
    return fig


def stt_scatter_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if df.empty or "wer_pct" not in df.columns:
        return apply_white_theme(fig, "STT Latency vs Accuracy (WER %)", height=360)

    plot_df = df.dropna(subset=["latency_ms", "wer_pct"])
    for provider in sorted(plot_df["provider"].unique()):
        sub = plot_df[plot_df["provider"] == provider]
        fig.add_trace(
            go.Scatter(
                x=sub["latency_ms"],
                y=sub["wer_pct"],
                mode="markers+text",
                name=STT_LABELS.get(provider, provider),
                text=sub.get("language", ""),
                textposition="top center",
                textfont=dict(size=10, color="#475569"),
                marker=dict(
                    size=13,
                    color=STT_COLORS.get(provider, "#64748B"),
                    line=dict(width=1.5, color="#FFFFFF"),
                ),
                hovertemplate=(
                    "<b>%{fullData.name}</b><br>"
                    "Language: %{text}<br>"
                    "Latency: %{x:.0f} ms<br>"
                    "WER: %{y:.1f}%<extra></extra>"
                ),
            )
        )

    if not plot_df.empty:
        med_x = float(plot_df["latency_ms"].median())
        med_y = float(plot_df["wer_pct"].median())
        fig.add_shape(
            type="rect",
            x0=0,
            x1=med_x,
            y0=0,
            y1=med_y,
            fillcolor="rgba(16, 185, 129, 0.06)",
            line=dict(width=1, dash="dot", color="rgba(16, 185, 129, 0.45)"),
            layer="below",
        )
        fig.add_annotation(
            x=med_x * 0.08,
            y=med_y * 0.14,
            text="Best zone: Fast & Accurate",
            showarrow=False,
            xanchor="left",
            font=dict(size=10, color="#047857"),
        )

    apply_white_theme(fig, "STT Latency vs WER % (bottom-left = best)", height=370)
    fig.update_xaxes(title_text="Transcription Latency (ms)", rangemode="tozero")
    fig.update_yaxes(title_text="Word Error Rate (%)", rangemode="tozero")
    return fig


def stt_wer_by_language_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if df.empty or "wer_pct" not in df.columns:
        return apply_white_theme(fig, "STT WER % by Language", height=370)

    grp = df.groupby(["language", "provider"], as_index=False)["wer_pct"].mean()
    for provider in sorted(grp["provider"].unique()):
        sub = grp[grp["provider"] == provider]
        fig.add_trace(
            go.Bar(
                x=sub["language"],
                y=sub["wer_pct"].round(1),
                name=STT_LABELS.get(provider, provider),
                marker_color=STT_COLORS.get(provider, "#64748B"),
                text=[f"{v:.1f}%" for v in sub["wer_pct"]],
                textposition="outside",
            )
        )
    apply_white_theme(fig, "STT Word Error Rate by Language (lower is better)", height=370)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="WER (%)", rangemode="tozero")
    return fig


def tts_latency_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if df.empty:
        return apply_white_theme(fig, "TTS TTFB vs Total Latency", height=360)

    grp = (
        df.groupby("provider", as_index=False)
        .agg(
            ttfb_ms=("ttfb_ms", "mean"),
            total_ms=("total_latency_ms", "mean"),
        )
        .sort_values("ttfb_ms")
    )
    labels = [TTS_LABELS.get(p, p) for p in grp["provider"]]
    fig.add_trace(
        go.Bar(
            x=labels,
            y=grp["ttfb_ms"].round(0),
            name="TTFB (First Audio Byte)",
            marker_color="#2563EB",
            text=[f"{v:.0f} ms" for v in grp["ttfb_ms"]],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=grp["total_ms"].round(0),
            name="Total Synthesis Latency",
            marker_color="#CBD5E1",
            text=[f"{v:.0f} ms" for v in grp["total_ms"]],
            textposition="outside",
        )
    )
    apply_white_theme(fig, "TTS Latency: TTFB vs Total Time (lower is better)", height=360)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Milliseconds (ms)", rangemode="tozero")
    return fig


def tts_quality_speed_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if df.empty:
        return apply_white_theme(fig, "TTS Naturalness vs Speed", height=360)

    grp = df.groupby("provider", as_index=False).agg(
        chars_per_sec=("chars_per_sec", "mean"),
        rating=("rating", "mean"),
        ttfb_ms=("ttfb_ms", "mean"),
    )
    for _, row in grp.iterrows():
        p = row["provider"]
        fig.add_trace(
            go.Scatter(
                x=[row["chars_per_sec"]],
                y=[row["rating"]],
                mode="markers+text",
                name=TTS_LABELS.get(p, p),
                text=[TTS_LABELS.get(p, p)],
                textposition="top center",
                marker=dict(
                    size=22,
                    color=TTS_COLORS.get(p, "#64748B"),
                    line=dict(width=2, color="#FFFFFF"),
                ),
                hovertemplate=(
                    "<b>%{fullData.name}</b><br>"
                    "Speed: %{x:.0f} chars/sec<br>"
                    "Rating: %{y:.2f}/5<br>"
                    f"TTFB: {row['ttfb_ms']:.0f} ms<extra></extra>"
                ),
            )
        )
    apply_white_theme(fig, "TTS Quality Rating vs Throughput (top-right = best)", height=360)
    fig.update_xaxes(title_text="Synthesis Speed (chars / sec)", rangemode="tozero")
    fig.update_yaxes(title_text="Naturalness Rating (1–5)", range=[1, 5.4])
    return fig


def pipeline_waterfall_chart(
    stt_df: pd.DataFrame,
    llm_df: pd.DataFrame,
    tts_df: pd.DataFrame,
    top_n: int = 10,
) -> go.Figure:
    """Stacked horizontal bar chart of end-to-end voice turn latency (STT + LLM + TTS TTFB)."""
    fig = go.Figure()
    if stt_df.empty or llm_df.empty or tts_df.empty:
        return apply_white_theme(fig, "End-to-End Voice Pipeline Latency", height=400)

    stt_m = stt_df.groupby("provider")["latency_ms"].mean().to_dict()
    llm_m = llm_df.groupby("provider")["latency_ms"].mean().to_dict()
    tts_m = tts_df.groupby("provider")["ttfb_ms"].mean().to_dict()

    combos = []
    for s_p, s_ms in stt_m.items():
        for l_p, l_ms in llm_m.items():
            for t_p, t_ms in tts_m.items():
                combos.append(
                    {
                        "stack": f"{STT_LABELS.get(s_p, s_p).split()[0]} → {LLM_LABELS.get(l_p, l_p).split()[0]} → {TTS_LABELS.get(t_p, t_p).split()[0]}",
                        "STT": round(s_ms, 0),
                        "LLM": round(l_ms, 0),
                        "TTS": round(t_ms, 0),
                        "total": round(s_ms + l_ms + t_ms, 0),
                    }
                )
    cdf = pd.DataFrame(combos).sort_values("total").head(top_n).iloc[::-1]

    for stage in ("STT", "LLM", "TTS"):
        fig.add_trace(
            go.Bar(
                y=cdf["stack"],
                x=cdf[stage],
                orientation="h",
                name=f"{stage} ({'TTFB' if stage == 'TTS' else 'Latency'})",
                marker_color=STAGE_COLORS[stage],
                hovertemplate=f"<b>%{{y}}</b><br>{stage}: %{{x:.0f}} ms<extra></extra>",
            )
        )
    # Total annotations on the right edge
    for _, row in cdf.iterrows():
        fig.add_annotation(
            x=row["total"],
            y=row["stack"],
            text=f"  {row['total']:.0f} ms",
            showarrow=False,
            xanchor="left",
            font=dict(size=11, color="#0F172A"),
        )

    apply_white_theme(fig, f"Top {len(cdf)} Fastest End-to-End Voice Stacks (STT + LLM + TTS TTFB)", height=max(360, len(cdf) * 34 + 90))
    fig.update_layout(barmode="stack", margin=dict(l=210, r=70, t=58, b=42))
    fig.update_xaxes(title_text="Total Turn Latency (ms)", rangemode="tozero")
    return fig


def single_run_breakdown_chart(entries: list[dict]) -> go.Figure:
    """Quick horizontal stacked bar chart shown after a live pipeline run."""
    fig = go.Figure()
    if not entries:
        return apply_white_theme(fig, "Live Run Latency Breakdown", height=240)
    edf = pd.DataFrame(entries)
    for stage in ("STT", "LLM", "TTS"):
        if stage in edf.columns:
            fig.add_trace(
                go.Bar(
                    y=edf["label"],
                    x=edf[stage],
                    orientation="h",
                    name=stage,
                    marker_color=STAGE_COLORS[stage],
                )
            )
    apply_white_theme(fig, "Live Run Latency Breakdown (ms)", height=max(220, len(edf) * 44 + 80))
    fig.update_layout(barmode="stack", margin=dict(l=170, r=36, t=54, b=36))
    fig.update_xaxes(title_text="Milliseconds (ms)", rangemode="tozero")
    return fig
