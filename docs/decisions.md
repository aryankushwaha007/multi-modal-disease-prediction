# Decision register: HealthyScan (Multi_Disease_Detection)

Search this file by module before designing, answering or asking. One row per owner question or decision.

## Open owner asks
| Ask | First asked | Times asked | State | PR |
|---|---|---|---|---|
| Fix the bugs from the 12-Dec bug report | 12-Dec-2026 | 1 | BUG-1, 2, 3, 6, 7, 8, 9, 11 fixed and reviewed; 4, 5, 10, 12 open | #1 (merged 12-Dec) |
| Update the UI | 12-Dec-2026 | 1 | in progress on feat/ui-refresh | - |

## Open questions (need the owner)
| ID | Date | Module | Question | Options |
|---|---|---|---|---|
| Q-1 | 12-Dec-2026 | fusion | Fused score mixes a YOLO detection score with a synthetic-data EHR probability; EHR alone can outrank a weak X-ray finding. Keep the weighted mix (now labelled "demo score"), or let EHR only re-rank classes YOLO detected? | keep mix / re-rank only / show separately |
| Q-2 | 12-Dec-2026 | EHR model | Heart and hilar findings can both be true, but the EHR model picks one label, so the two "normal" classes split ~50/50. Split into one EHR model per anatomy group? | keep / split per group |

## Decisions
| ID | Date | Module | Question | Answer | Status | Source |
|---|---|---|---|---|---|---|
| D-1 | 12-Dec-2026 | EHR model | How to fix BUG-1 (EHR and YOLO share no class names)? | Retrain the EHR model on synthetic data labelled with the 6 YOLO classes (generate_yolo_aligned_ehr.py, train_ehr_model.py) | done | owner, chat 12-Dec |
| D-2 | 12-Dec-2026 | scope | Which bugs in this pass? | BUG-1 plus the quick, safe fixes | done | owner, chat 12-Dec |
| D-3 | 12-Dec-2026 | EHR input | Missing EHR columns were zero-filled (scored as "normal") | Refuse the CSV with a clear error (technical, by standard) | done | merge-gate review |
| D-4 | 12-Dec-2026 | privacy | Uploaded X-ray was written to a shared temp file | Keep the image in memory only (technical, by standard) | done | merge-gate review |
| D-5 | 12-Dec-2026 | UI | Scope of "update the UI"? | Polish + show new results: keep Streamlit and page flow; theme, result cards, X-ray vs EHR vs combined chart, clear error/empty states, stronger demo disclaimer | in progress | owner, chat 12-Dec |
| D-6 | 12-Dec-2026 | git | Where does UI work go? | New branch feat/ui-refresh on top of fix/ehr-yolo-fusion; merge after PR #1 | in progress | owner, chat 12-Dec |
