# Result assets

The final report is submitted separately and is intentionally not part of the
repository. This folder holds the report-ready result assets that are produced
from the real experiments.

| File | Purpose |
| --- | --- |
| `comparison.csv` | Real comparison table used in the report |
| `figures/` | Actual generated figures, including the full 182-class confusion matrices |
| `build_report.py` | Reproducible report builder; re-run it after new experiments |
| `旧报告替换清单_中文.md` | Local checklist for correcting the group's old report draft |

The generated `final_report.docx` and the PDF copies are deliberately ignored by
Git and are kept locally. They were removed from the published repository at the
team's request because the group's final report is submitted separately.

All quantitative values in the report come from:

- `outputs/figures/comparison.csv`
- `outputs/<run>/evaluation/summary.json`
- `outputs/<run>/evaluation/metrics_<split>.json`
- `outputs/<run>/history.json`
- `outputs/benchmark/efficiency.json`

The report deliberately distinguishes accuracy from class-balanced metrics:
the OOD test split has a higher empty-class prevalence, so OOD accuracy can be
higher while macro-F1 and balanced accuracy are lower. The member contributions
and student IDs follow the project proposal.
