# Final report assets

The report is generated directly from the real outputs under `outputs/`.

| File | Purpose |
| --- | --- |
| `final_report.docx` | Editable English report (single-column academic layout) |
| `final_report.pdf` | Generated PDF of the report |
| `计算机视觉期末项目报告_夏雨桐_1230026724_张涵晞_1230026737_刘子馨_1230019925.pdf` | Submission copy with the required Chinese filename and all member names/IDs |
| `comparison.csv` | Copy of the real comparison table used in the report |
| `figures/` | Actual generated figures, including the full 182-class confusion matrices |
| `build_report.py` | Reproducible report builder; re-run it after new experiments |

Rebuild the report:

```bash
python report/build_report.py
```

Then export `final_report.docx` as PDF using Microsoft Word or the
`office_convert` tool used by the project workflow. Save the exported file as
`report/final_report.pdf` and refresh the Chinese-named submission copy.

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
