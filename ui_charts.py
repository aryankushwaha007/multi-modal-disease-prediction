"""Result charts for the HealthyScan UI: X-ray score vs EHR probability vs combined demo score.

Pure functions (no Streamlit) so they can be checked directly with real models.
Colours: the validated dataviz reference slots 1-3, fixed order (see docs/ui-direction.md).
Each series also has its own fill pattern, so the chart reads without colour.
"""
from __future__ import annotations

import textwrap
from typing import Any, Mapping, Sequence

import plotly.graph_objects as go

SERIES = (
    # key, legend name, colour, fill pattern (second, colour-independent cue)
    ("xray", "X-ray detector", "#257DE0", ""),
    ("ehr", "EHR model", "#F47230", "/"),
    ("combined", "Combined demo score", "#00B894", "."),
)
SINGLE_SERIES_COLOR = SERIES[0][2]
TEXT = "#14232C"
TEXT_MUTED = "#4A5E6A"
GRID = "#DCE4E9"
LABEL_WRAP = 18  # characters per y-axis label line; keeps the plot usable at 390 px wide


def finding_label(cls: Any, display_names: Mapping[str, str]) -> str:
    """Readable finding name, keeping the model's class name for traceability."""
    cls = str(cls)
    display = display_names.get(cls)
    return f"{display} ({cls})" if display and display.lower() != cls.lower() else cls


def wrap_label(label: str, width: int = LABEL_WRAP) -> str:
    """Break a long axis label into short lines for Plotly (<br>)."""
    return "<br>".join(textwrap.wrap(label, width=width)) or label


def build_comparison_rows(
    classes: Sequence[Any],
    detected_yolo: Mapping[str, float],
    ehr_probs: Sequence[float],
    fusion_results: Mapping[str, float],
    display_names: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """One row per finding with the three scores on a 0-100 scale, strongest combined first.

    classes: ehr_model.classes_ (same order as ehr_probs);
    detected_yolo: {class: max YOLO confidence} for detected classes only (others score 0);
    fusion_results: {class: combined score} from multimodal_predict.
    """
    display_names = display_names or {}
    rows = []
    for i, cls in enumerate(classes):
        cls = str(cls)
        rows.append({
            "finding": finding_label(cls, display_names),
            "class": cls,
            "xray": round(float(detected_yolo.get(cls, 0.0)) * 100, 1),
            "xray_detected": cls in detected_yolo,
            "ehr": round(float(ehr_probs[i]) * 100, 1),
            "combined": round(float(fusion_results.get(cls, 0.0)) * 100, 1),
        })
    rows.sort(key=lambda r: r["combined"], reverse=True)
    return rows


def _base_layout(fig: go.Figure, n_rows: int, legend: bool) -> go.Figure:
    fig.update_layout(
        height=max(220, 80 + n_rows * (84 if legend else 48)),
        margin=dict(l=4, r=40, t=40 if legend else 8, b=40),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color=TEXT, size=12),
        bargap=0.25,
        bargroupgap=0.12,
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(color=TEXT, size=12), traceorder="normal"),
        hoverlabel=dict(bgcolor="#FFFFFF", font=dict(color=TEXT)),
    )
    fig.update_xaxes(range=[0, 118], tickvals=[0, 25, 50, 75, 100], gridcolor=GRID,
                     zeroline=True, zerolinecolor=TEXT_MUTED, tickfont=dict(color=TEXT_MUTED),
                     title=dict(text="Score (0-100)", font=dict(color=TEXT_MUTED, size=12)),
                     fixedrange=True)
    fig.update_yaxes(autorange="reversed", automargin=True, tickfont=dict(color=TEXT, size=12),
                     fixedrange=True)
    return fig


def comparison_figure(rows: Sequence[Mapping[str, Any]]) -> go.Figure:
    """Grouped horizontal bars: X-ray, EHR and combined score per finding, values printed on each bar."""
    fig = go.Figure()
    labels = [wrap_label(r["finding"]) for r in rows]
    for key, name, color, pattern in SERIES:
        values = [r[key] for r in rows]
        fig.add_trace(go.Bar(
            name=name,
            y=labels,
            x=values,
            orientation="h",
            marker=dict(color=color, line=dict(width=0),
                        pattern=dict(shape=pattern, fgcolor="#FFFFFF", fillmode="overlay",
                                     size=6, solidity=0.35)),
            text=[f"{v:.1f}" for v in values],
            textposition="outside",
            textfont=dict(color=TEXT, size=12),
            cliponaxis=False,
            hovertemplate=f"<b>%{{y}}</b><br>{name}: %{{x:.1f}}<extra></extra>",
        ))
    return _base_layout(fig, len(rows), legend=True)


def xray_only_figure(detected_yolo: Mapping[str, float],
                     display_names: Mapping[str, str] | None = None) -> go.Figure:
    """Single-series chart for X-ray detections when no EHR data is in play (no legend needed)."""
    display_names = display_names or {}
    items = sorted(detected_yolo.items(), key=lambda kv: kv[1], reverse=True)
    labels = [wrap_label(finding_label(k, display_names)) for k, _ in items]
    values = [round(v * 100, 1) for _, v in items]
    fig = go.Figure(go.Bar(
        y=labels,
        x=values,
        orientation="h",
        marker=dict(color=SINGLE_SERIES_COLOR, line=dict(width=0)),
        text=[f"{v:.1f}" for v in values],
        textposition="outside",
        textfont=dict(color=TEXT, size=12),
        cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>X-ray detector confidence: %{x:.1f}<extra></extra>",
    ))
    return _base_layout(fig, len(items), legend=False)
