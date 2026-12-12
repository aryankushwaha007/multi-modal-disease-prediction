# HealthyScan UI direction (D-5, 12-Dec-2026)

Direction: "reading room, daylight". A calm radiology worklist: white canvas, one slate-teal ink, results in bordered cards, the case strip (patient, age, case ID) as the single distinctive header element. No gradients, no shadows, no decoration.

- Colour (`.streamlit/config.toml` [theme], light base): primary `#1F5F7A` slate teal (7.1:1 on white), background `#FFFFFF`, secondary background `#EEF3F6` (sidebar, inputs), text `#14232C` (15:1). Muted text `#4A5E6A` (6.8:1). Caution note: ink `#7A4A00` on `#FFF6E5` (7:1), 1px border `#B26A00`. Captions use the muted ink (Streamlit default grey is 4.3:1).
- Type: Streamlit's built-in sans (Source Sans); no web fonts, no external requests. Scale: page title (st.title) > section (st.subheader) > card label (bold markdown). Sentence case everywhere, no emoji-only or emoji-led headings.
- Spacing: Streamlit's 1rem rhythm; cards = `st.container(border=True)`; one card per result block (X-ray, EHR, notes, report). Max line length kept by columns.
- Chart (X-ray vs EHR vs combined): horizontal grouped bars, one row per finding, sorted by combined score. Series colours = validated dataviz reference slots 1-3 in fixed order: X-ray `#257DE0`, EHR `#F47230`, combined `#00B894` (adjacent CVD dE 12.6, normal-vision dE 28.1; contrast WARN -> every bar carries its value as text in the text colour, plus a table view). Each series also has its own fill pattern (solid, diagonal, dots) so it reads without colour. Scale 0-100 for all three, x range 0-118 for label room, y labels wrapped at 18 characters for 390 px, recessive grid, legend on top, hover per bar; the same values follow in an st.table.
- States: each empty/error state says what happened and what to do (no image, model missing, no detections at the 30% threshold, EHR CSV rejected with the column list, Gemini unavailable).
- Disclaimer: an always-visible caution note under the header (role="note"): educational demo, not a diagnosis, EHR model trained on synthetic data.
- Motion: none added; Streamlit defaults only, CSS honours `prefers-reduced-motion`.
