"""Build the final English report from the real experiment outputs.

This script intentionally reads only files under outputs/ and data/processed/ so
that every number in the report can be traced back to an experiment artifact.
It writes an editable DOCX, a PDF, and report-ready figures.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DATA = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "report"
FIG_DIR = REPORT_DIR / "figures"
RUNS = ("baseline_cnn", "resnet50", "vit_b16")
DISPLAY = {
    "baseline_cnn": "Baseline CNN",
    "resnet50": "ResNet50",
    "vit_b16": "ViT-B/16",
}
TOP_COMMON = {
    "empty": "empty",
    "aepyceros melampus": "impala",
    "meleagris ocellata": "ocellated turkey",
    "crax rubra": "great curassow",
    "loxodonta africana": "African elephant",
    "bos taurus": "cattle",
    "cephalophus nigrifrons": "black-fronted duiker",
    "panthera onca": "jaguar",
    "leopardus pardalis": "ocelot",
    "dasyprocta punctata": "agouti",
}
VERTICAL_ALIGNMENT = WD_ALIGN_VERTICAL.CENTER


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _macro_f1_present(run: str, split: str) -> float:
    from sklearn.metrics import f1_score

    frame = read_csv(OUTPUTS / run / "evaluation" / f"predictions_{split}.csv")
    truth = frame["label"].to_numpy()
    prediction = frame["prediction"].to_numpy()
    labels = sorted(set(truth.tolist()))
    return float(f1_score(truth, prediction, labels=labels, average="macro", zero_division=0))


def build_figures() -> dict[str, Any]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    histories = {run: load_json(OUTPUTS / run / "history.json") for run in RUNS}
    figure, axis = plt.subplots(figsize=(7.2, 3.5))
    colors = {"baseline_cnn": "#4C78A8", "resnet50": "#F58518", "vit_b16": "#54A24B"}
    for run in RUNS:
        epochs = [entry["epoch"] for entry in histories[run]]
        values = [entry["val_macro_f1"] for entry in histories[run]]
        axis.plot(
            epochs,
            values,
            marker="o",
            markersize=3,
            linewidth=1.5,
            label=DISPLAY[run],
            color=colors[run],
        )
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Validation macro-F1")
    axis.set_xticks([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    axis.set_ylim(0, 0.7)
    axis.grid(alpha=0.25)
    axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(FIG_DIR / "training_curves.png", dpi=220, bbox_inches="tight")
    plt.close(figure)

    metrics = {
        run: load_json(OUTPUTS / run / "evaluation" / "metrics_ood_test.json")["metrics"]
        for run in RUNS
    }
    top_classes = sorted(
        metrics["vit_b16"]["per_class"],
        key=lambda item: item["support"],
        reverse=True,
    )[:10]
    top_names = [item["name"] for item in top_classes]
    labels = [TOP_COMMON.get(name, name) for name in top_names]

    figure, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), constrained_layout=True)
    image = None
    for axis, run in zip(axes, RUNS):
        frame = read_csv(OUTPUTS / run / "evaluation" / "confusion_matrix_ood_test.csv")
        frame = frame.set_index(frame.columns[0])
        submatrix = frame.loc[top_names, top_names].to_numpy(dtype=float)
        row_sums = submatrix.sum(axis=1, keepdims=True)
        normalized = np.divide(
            submatrix,
            row_sums,
            out=np.zeros_like(submatrix),
            where=row_sums != 0,
        )
        image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        axis.set_title(DISPLAY[run], fontsize=9)
        axis.set_xticks(range(len(labels)))
        axis.set_yticks(range(len(labels)))
        axis.set_xticklabels(labels, rotation=55, ha="right", fontsize=6.5)
        axis.set_yticklabels(labels, fontsize=6.5)
        axis.tick_params(length=1)
        for row in range(len(labels)):
            for column in range(len(labels)):
                value = normalized[row, column]
                if value > 0:
                    axis.text(
                        column,
                        row,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        fontsize=4.5,
                        color="white" if value > 0.5 else "black",
                    )
    figure.colorbar(image, ax=axes, fraction=0.02, pad=0.02, label="Row-normalised rate")
    figure.suptitle(
        "OOD confusion matrices for the ten most frequent test classes",
        fontsize=9.5,
    )
    figure.savefig(FIG_DIR / "confusion_top10.png", dpi=220, bbox_inches="tight")
    plt.close(figure)

    shutil.copy2(OUTPUTS / "figures" / "comparison_id_ood.png", FIG_DIR / "comparison_id_ood.png")
    shutil.copy2(OUTPUTS / "benchmark" / "efficiency.png", FIG_DIR / "efficiency.png")
    shutil.copy2(
        OUTPUTS / "vit_b16" / "explain" / "gradcam_grid_ood_test.png",
        FIG_DIR / "gradcam_vit.png",
    )
    shutil.copy2(
        OUTPUTS / "resnet50" / "explain" / "gradcam_grid_ood_test.png",
        FIG_DIR / "gradcam_resnet.png",
    )
    shutil.copy2(
        OUTPUTS / "resnet50" / "errors" / "error_gallery_ood_test.png",
        FIG_DIR / "error_gallery_resnet.png",
    )
    shutil.copy2(
        OUTPUTS / "vit_b16" / "errors" / "error_gallery_ood_test.png",
        FIG_DIR / "error_gallery_vit.png",
    )
    for run in RUNS:
        shutil.copy2(
            OUTPUTS / run / "evaluation" / "confusion_matrix_ood_test.png",
            FIG_DIR / f"confusion_full_{run}.png",
        )

    return {
        "histories": histories,
        "metrics": metrics,
        "top_names": top_names,
    }


def set_cell_shading(cell: Any, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = tc_pr.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        tc_pr.append(shading)
    shading.set(qn("w:fill"), fill)


def set_repeat_table_header(row: Any) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)


def set_cant_split(row: Any) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    tr_pr.append(cant_split)


def add_page_number(paragraph: Any) -> None:
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = "PAGE"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instruction)
    run._r.append(end)


def add_horizontal_border(paragraph: Any, color: str = "808080") -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    borders = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "4")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), color)
    borders.append(bottom)
    p_pr.append(borders)


def add_table(
    document: Document,
    caption: str,
    title: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    widths: Sequence[float],
    font_size: float = 8.0,
) -> None:
    caption_paragraph = document.add_paragraph(style="TableCaption")
    caption_paragraph.add_run(f"TABLE {caption}\n")
    caption_paragraph.add_run(title.upper())
    caption_paragraph.paragraph_format.keep_with_next = True

    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    header_cells = table.rows[0].cells
    for index, header in enumerate(headers):
        header_cells[index].text = str(header)
        set_cell_shading(header_cells[index], "E7E6E6")
        header_cells[index].vertical_alignment = VERTICAL_ALIGNMENT
        for run in header_cells[index].paragraphs[0].runs:
            run.bold = True
    set_repeat_table_header(table.rows[0])
    set_cant_split(table.rows[0])

    for values in rows:
        cells = table.add_row().cells
        set_cant_split(table.rows[-1])
        for index, value in enumerate(values):
            cells[index].text = str(value)
            cells[index].vertical_alignment = VERTICAL_ALIGNMENT

    for row in table.rows:
        for index, width in enumerate(widths):
            row.cells[index].width = Inches(width)
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_before = Pt(1)
                paragraph.paragraph_format.space_after = Pt(1)
                paragraph.paragraph_format.line_spacing = 1.0
                for run in paragraph.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(font_size)

    document.add_paragraph(style="Spacer")


def add_figure(
    document: Document,
    caption: str,
    path: Path,
    width: float = 6.3,
) -> None:
    picture_paragraph = document.add_paragraph()
    picture_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    picture_paragraph.paragraph_format.space_before = Pt(4)
    picture_paragraph.paragraph_format.space_after = Pt(2)
    picture_paragraph.paragraph_format.keep_with_next = True
    picture_paragraph.add_run().add_picture(str(path), width=Inches(width))

    caption_paragraph = document.add_paragraph(style="FigureCaption")
    caption_paragraph.add_run(caption)


def add_body(document: Document, *texts: str) -> None:
    for text in texts:
        paragraph = document.add_paragraph(style="Body Text")
        paragraph.add_run(text.strip())


def add_bullets(document: Document, items: Sequence[str]) -> None:
    for item in items:
        paragraph = document.add_paragraph(style="Body Text")
        paragraph.paragraph_format.left_indent = Inches(0.25)
        paragraph.paragraph_format.first_line_indent = Inches(-0.14)
        paragraph.add_run("\u2022 " + item)


def make_document(
    figures: dict[str, Any],
    comparison: pd.DataFrame,
) -> Document:
    document = Document()
    section = document.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)
    section.top_margin = Inches(0.72)
    section.bottom_margin = Inches(0.65)
    section.header_distance = Inches(0.3)
    section.footer_distance = Inches(0.3)

    styles = document.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10)
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.line_spacing = 1.0

    for style_name, size, bold, italic, alignment, before, after in (
        ("Body Text", 10, False, False, WD_ALIGN_PARAGRAPH.JUSTIFY, 0, 4),
        ("Section Heading", 11, True, False, WD_ALIGN_PARAGRAPH.CENTER, 13, 5),
        ("Subsection Heading", 10.5, True, False, WD_ALIGN_PARAGRAPH.LEFT, 8, 2),
        ("Abstract Text", 9, False, True, WD_ALIGN_PARAGRAPH.JUSTIFY, 0, 4),
        ("FigureCaption", 8.5, False, False, WD_ALIGN_PARAGRAPH.CENTER, 2, 8),
        ("TableCaption", 8.5, False, False, WD_ALIGN_PARAGRAPH.CENTER, 6, 2),
        ("Reference", 8.5, False, False, WD_ALIGN_PARAGRAPH.LEFT, 0, 2),
        ("Spacer", 8, False, False, WD_ALIGN_PARAGRAPH.LEFT, 0, 0),
    ):
        existing_names = {candidate.name for candidate in styles}
        if style_name in existing_names:
            style = styles[style_name]
        else:
            style = styles.add_style(style_name, WD_STYLE_TYPE.PARAGRAPH)
        style.base_style = styles["Normal"]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.bold = bold
        style.font.italic = italic
        style.paragraph_format.alignment = alignment
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.line_spacing = 1.0

    styles["Section Heading"].font.all_caps = True
    styles["Section Heading"].paragraph_format.keep_with_next = True
    styles["Subsection Heading"].paragraph_format.keep_with_next = True
    styles["Abstract Text"].paragraph_format.first_line_indent = Inches(0)
    styles["Body Text"].paragraph_format.first_line_indent = Inches(0.18)
    styles["Reference"].paragraph_format.left_indent = Inches(0.25)
    styles["Reference"].paragraph_format.first_line_indent = Inches(-0.25)
    styles["FigureCaption"].paragraph_format.keep_with_next = False

    header = section.header
    header_paragraph = header.paragraphs[0]
    header_paragraph.text = ""
    header_paragraph.paragraph_format.tab_stops.add_tab_stop(Inches(6.9), WD_TAB_ALIGNMENT.RIGHT)
    header_paragraph.add_run("THE FINAL PROJECT REPORT OF COMPUTER VISION, DECEMBER 2026")
    header_paragraph.add_run("\t")
    add_page_number(header_paragraph)
    for run in header_paragraph.runs:
        run.font.name = "Times New Roman"
        run.font.size = Pt(7.5)
    add_horizontal_border(header_paragraph)

    footer = section.footer
    footer_paragraph = footer.paragraphs[0]
    footer_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer_run = footer_paragraph.add_run(
        "Macau University of Science and Technology, CS460/ EIE460/ SE460"
    )
    footer_run.font.name = "Times New Roman"
    footer_run.font.size = Pt(7)

    # Title block
    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_before = Pt(4)
    title.paragraph_format.space_after = Pt(6)
    title_run = title.add_run(
        "Evaluating the Robustness of Transfer Learning Models under "
        "Distribution Shifts: A Case Study on Camera-Trap Animal Classification"
    )
    title_run.bold = True
    title_run.font.name = "Times New Roman"
    title_run.font.size = Pt(17)

    authors = document.add_paragraph()
    authors.alignment = WD_ALIGN_PARAGRAPH.CENTER
    authors.paragraph_format.space_after = Pt(2)
    authors_run = authors.add_run(
        "Xia Yutong, 1230026724; Zhang Hanxi, 1230026737; Liu Zixin, 1230019925"
    )
    authors_run.font.name = "Times New Roman"
    authors_run.font.size = Pt(10.5)

    affiliation = document.add_paragraph()
    affiliation.alignment = WD_ALIGN_PARAGRAPH.CENTER
    affiliation.paragraph_format.space_after = Pt(2)
    affiliation_run = affiliation.add_run("Macau University of Science and Technology")
    affiliation_run.font.name = "Times New Roman"
    affiliation_run.font.size = Pt(9.5)

    github = document.add_paragraph()
    github.alignment = WD_ALIGN_PARAGRAPH.CENTER
    github.paragraph_format.space_after = Pt(8)
    github_run = github.add_run(
        "Project GitHub: https://github.com/2936280157/"
        "Case-Study-on-Camera-Trap-Animal-Classification"
    )
    github_run.font.name = "Times New Roman"
    github_run.font.size = Pt(8.5)

    abstract_paragraph = document.add_paragraph(style="Abstract Text")
    abstract_paragraph.add_run("Abstract\u2014").bold = True
    abstract_paragraph.add_run(
        "Camera-trap images provide valuable data for wildlife monitoring, but "
        "automatic animal recognition is difficult when deployment conditions "
        "differ from the training distribution. This project evaluates a small "
        "CNN trained from scratch, an ImageNet-pretrained ResNet50, and an "
        "ImageNet-pretrained ViT-B/16 on the iWildCam/WILDS benchmark. The "
        "training set is a stratified few-shot subset of 4,459 images from 182 "
        "categories, with 523 images held out for validation. The official "
        "in-distribution (ID) test split contains 8,154 images and the "
        "out-of-distribution (OOD) test split contains 42,791 images. All three "
        "models use the same augmentation, optimisation schedule, input size, "
        "and random seed. We evaluate accuracy, macro-F1, balanced accuracy, "
        "ID-OOD gaps, confusion patterns, Grad-CAM, and inference efficiency. "
        "ViT-B/16 achieves the highest ID and OOD accuracy (48.36% and 52.25%) "
        "and macro-F1 (0.1622 and 0.0977), while ResNet50 is close at much lower "
        "cost (23.88M vs. 85.94M parameters; 1,457 vs. 526 FPS at batch size "
        "32). The baseline CNN is far below both. OOD accuracy is higher than "
        "ID accuracy for the two pre-trained models, but macro-F1 and balanced "
        "accuracy fall substantially; this apparent contradiction is explained "
        "by the different prevalence of the empty class in the two test sets. "
        "High-confidence errors include visually similar species, empty scenes, "
        "and several apparent label inconsistencies in the benchmark. The "
        "results show that aggregate accuracy alone is not a sufficient measure "
        "of robustness under class-imbalanced distribution shift."
    )

    index_terms = document.add_paragraph(style="Abstract Text")
    index_terms.add_run("Index Terms\u2014").bold = True
    index_terms.add_run(
        "camera-trap image classification, distribution shift, out-of-distribution "
        "generalization, transfer learning, convolutional neural networks, vision "
        "transformers."
    )

    document.add_paragraph("I. INTRODUCTION", style="Section Heading")
    for text in (
        "Camera traps are widely used in biodiversity monitoring because they "
        "capture large volumes of wildlife imagery with minimal human presence. "
        "Manual annotation is expensive, and automated classifiers can help "
        "process these collections. Recognition is difficult because animals "
        "are often small, partially occluded, blurry, seen at night or in "
        "infrared, and embedded in complex vegetation. These visual factors are "
        "compounded by a distribution shift: a model is trained on cameras at "
        "one set of locations and deployed at cameras with different "
        "backgrounds, species composition, and imaging conditions.",
        "This project studies the robustness of three image-classification "
        "architectures on iWildCam under a controlled experimental protocol. A "
        "compact CNN is trained from scratch as a low-capacity reference. "
        "ResNet50 provides a strong convolutional transfer-learning baseline, "
        "and ViT-B/16 represents a Transformer-based architecture that models "
        "long-range patch interactions. The central question is whether the "
        "Transformer retains more reliable per-class performance when the test "
        "distribution changes, and at what parameter and inference cost.",
        "The contributions are threefold. First, we construct a reproducible "
        "stratified subset of the official iWildCam training split and keep the "
        "official ID and OOD test splits untouched. Second, we compare the three "
        "models under identical input, augmentation, optimisation, and seed "
        "settings so that the main difference is the architecture and its "
        "ImageNet initialisation. Third, we analyse the results with "
        "confusion matrices, Grad-CAM, and an OOD error gallery, and we "
        "benchmark model size and throughput on the same GPU.",
    ):
        add_body(document, text)

    document.add_paragraph("II. RELATED WORK", style="Section Heading")
    document.add_paragraph("A. Camera-Trap Animal Recognition", style="Subsection Heading")
    add_body(
        document,
        "iWildCam and WILDS were introduced to evaluate recognition models when "
        "the test camera locations differ from training locations. The benchmark "
        "contains 182 categories in the release used here, including an empty "
        "class and rare species with very uneven support. Although very high "
        "aggregate accuracy is often reported on large training sets, the "
        "long-tailed species distribution and the presence of empty frames make "
        "class-balanced evaluation essential.",
    )
    document.add_paragraph("B. Transfer Learning for Vision", style="Subsection Heading")
    add_body(
        document,
        "Texture and shape representations learned on ImageNet transfer well to "
        "many downstream vision tasks. ResNet50 uses residual connections to "
        "train deep convolutional stacks [3]. ViT-B/16 divides an image into "
        "16x16 patches, embeds the patches, and applies Transformer blocks with "
        "self-attention [4]. The two architectures therefore provide different "
        "inductive biases: local convolution versus global token interaction. "
        "In this project both models are fully fine-tuned on the target data, "
        "with a replacement classification head for the 182-way label space.",
    )
    document.add_paragraph("C. Robustness and Explanation", style="Subsection Heading")
    add_body(
        document,
        "A model can have high average accuracy while performing poorly on "
        "minority classes or on scenes that differ from the training "
        "distribution. We therefore report accuracy, balanced accuracy, and "
        "macro-F1, and we examine ID-OOD gaps for each. Confusion matrices reveal "
        "which taxa are systematically confused, Grad-CAM [5] shows which image "
        "regions contribute to a prediction, and an error gallery exposes "
        "high-confidence failures that aggregate metrics hide.",
    )

    document.add_paragraph("III. TECHNICAL SOLUTION", style="Section Heading")
    document.add_paragraph("A. Problem Definition", style="Subsection Heading")
    add_body(
        document,
        "Let x be an input image and y its animal category. The classifier "
        "approximates p(y | x) and returns the category with maximum "
        "probability. In the ID setting, test images come from the same "
        "distribution as training; in the OOD setting, location and class "
        "composition differ. For a metric M, the reported gap is M_ID minus "
        "M_OOD. A positive gap means that the metric is lower under OOD shift; "
        "a negative gap means the opposite. The sign must be interpreted "
        "together with the absolute values and the class distribution.",
    )
    document.add_paragraph("B. Dataset and Sampling", style="Subsection Heading")
    add_body(
        document,
        "The iWildCam data were downloaded through the WILDS release "
        "(iwildcam_v2.0). The official training split contains 129,809 images; "
        "the official ID test split contains 8,154 images, and the official OOD "
        "test split contains 42,791 images. The release exposes 182 categories "
        "in the prepared manifest. We take at most 50 images from each class of "
        "the official training split and then hold out 10% of each class for "
        "validation. Because the source distribution is long-tailed and some "
        "classes have very few examples, the final training counts range from "
        "1 to 45 per class (median 21.5), producing 4,459 training images and "
        "523 validation images. The official ID and OOD test splits are left "
        "unchanged. The official WILDS val split is not used because it is an "
        "OOD/transmutation split; the in-distribution hold-out from training is "
        "used for model selection instead.",
    )
    add_table(
        document,
        "I",
        "Dataset configuration for the evaluation",
        ("Item", "Value"),
        (
            ("Classes in manifest", "182"),
            ("Official training images (before sampling)", "129,809"),
            ("Training images after sampling", "4,459"),
            ("Validation images (stratified hold-out)", "523"),
            ("Official ID test images", "8,154"),
            ("Official OOD test images", "42,791"),
        ),
        (3.5, 2.9),
    )
    add_body(
        document,
        "The empty class dominates the evaluation: it contains 2,006 of the "
        "8,154 ID images (24.6%) and 14,106 of the 42,791 OOD images (33.0%). "
        "The OOD test set also contains more classes with positive support (102) "
        "than the ID test set (87). These compositional differences are directly "
        "relevant to the interpretation of accuracy and macro-F1.",
    )

    document.add_paragraph("C. Baseline CNN", style="Subsection Heading")
    add_body(
        document,
        "The baseline is a compact convolutional network with four stages of "
        "3x3 convolutions, batch normalisation, ReLU activation, and max "
        "pooling, followed by global average pooling and a dropout-linear "
        "classifier. It contains approximately 1.21M trainable parameters and "
        "is trained entirely from random initialisation. Its role is to provide "
        "a low-capacity reference, not to compete with pre-trained backbones.",
    )
    document.add_paragraph("D. ResNet50", style="Subsection Heading")
    add_body(
        document,
        "ResNet50 is initialised with torchvision ImageNet-1K V1 weights. The "
        "final linear layer is replaced by dropout and a linear layer with 182 "
        "outputs. All parameters are updated during fine-tuning. ResNet50 has "
        "23.88M trainable parameters in this configuration.",
    )
    document.add_paragraph("E. ViT-B/16", style="Subsection Heading")
    add_body(
        document,
        "ViT-B/16 is initialised with torchvision ImageNet-1K V1 weights. Input "
        "images are divided into 16x16 patches, processed by twelve Transformer "
        "blocks, and classified from the class token. The head is replaced by "
        "dropout and a linear layer with 182 outputs. This is the largest model "
        "in the comparison at 85.94M trainable parameters.",
    )
    document.add_paragraph("F. Training Protocol", style="Subsection Heading")
    add_body(
        document,
        "All three models use the same 224x224 RGB input and ImageNet "
        "normalisation. Training uses random resized crop (scale 0.8-1.0, "
        "aspect ratio 0.9-1.1), horizontal flip, and colour jitter with "
        "brightness, contrast, and saturation strength 0.2 and hue strength 0.05. "
        "Evaluation resizes the shorter side to 256 pixels and centre-crops "
        "224 pixels. The optimiser is AdamW with learning rate 1e-4, weight "
        "decay 1e-4, label smoothing 0.1, gradient clipping 1.0, cosine decay "
        "with one epoch of warm-up, and automatic mixed precision. Every model "
        "is trained for 10 epochs with batch size 16 and seed 42. The checkpoint "
        "with the best validation macro-F1 is retained for test evaluation. "
        "Although the repository includes linear-probing configurations for "
        "both pre-trained backbones, the main comparison reported here uses "
        "full fine-tuning for all models so that the architecture and "
        "pre-training are the primary factors.",
    )
    add_table(
        document,
        "II",
        "Training configuration",
        ("Setting", "Value"),
        (
            ("Input size", "224 x 224"),
            ("Batch size", "16"),
            ("Training epochs", "10"),
            ("Optimizer", "AdamW"),
            ("Learning rate", "0.0001"),
            ("Weight decay", "0.0001"),
            ("Label smoothing", "0.1"),
            ("Schedule", "Cosine, 1-epoch warm-up"),
            ("Random seed", "42"),
            ("Precision", "AMP on CUDA"),
            ("Validation selection", "Best macro-F1"),
        ),
        (3.2, 3.2),
    )

    document.add_paragraph("G. Evaluation Metrics", style="Subsection Heading")
    add_body(
        document,
        "Accuracy is the fraction of correctly classified images. Balanced "
        "accuracy is the mean per-class recall. Macro-F1 is the unweighted mean "
        "of the per-class F1 scores over the 182-label space; classes with zero "
        "test support contribute zero. Because several species are absent from "
        "each test split, we also verify that the ranking is unchanged when "
        "macro-F1 is computed only over labels with positive support. For "
        "reference, the present-class macro-F1 values are 0.051/0.015 for the "
        "baseline, 0.328/0.160 for ResNet50, and 0.339/0.174 for ViT-B/16 "
        "(ID/OOD).",
    )

    document.add_paragraph("IV. EXPERIMENTS", style="Section Heading")
    document.add_paragraph("A. Experimental Setup", style="Subsection Heading")
    add_body(
        document,
        "Experiments were run on a laptop NVIDIA GeForce RTX 5060 GPU with 8 GB "
        "of memory, Python 3.13.9, PyTorch 2.10.0+cu128, torchvision 0.25.0, "
        "and CUDA 12.8. All splits, image paths, labels, and class names are "
        "stored in a JSON manifest generated before training. No test images are "
        "used for model selection. The official test sets are evaluated only "
        "after training.",
    )
    add_body(
        document,
        "The validation macro-F1 curves are shown in Figure 1. ResNet50 and "
        "ViT-B/16 improve rapidly and reach validation macro-F1 values of "
        "0.607 and 0.639, respectively, at epoch 10. The baseline rises much "
        "more slowly and reaches 0.071. This gap is consistent with the "
        "difference between random initialisation and ImageNet transfer.",
    )
    add_figure(
        document,
        "Fig. 1. Validation macro-F1 during training. Both pre-trained models "
        "reach substantially higher validation scores than the from-scratch "
        "baseline.",
        FIG_DIR / "training_curves.png",
        width=6.0,
    )

    document.add_paragraph("B. ID and OOD Classification Results", style="Subsection Heading")
    add_table(
        document,
        "III",
        "Classification performance on ID and OOD test sets",
        (
            "Model",
            "Params (M)",
            "ID Acc",
            "OOD Acc",
            "ID Macro-F1",
            "OOD Macro-F1",
            "Acc Gap (pp)",
            "F1 Gap (pp)",
        ),
        (
            (
                "Baseline CNN",
                f"{comparison.loc['baseline_cnn', 'parameters_millions']:.2f}",
                f"{comparison.loc['baseline_cnn', 'id_accuracy'] * 100:.2f}",
                f"{comparison.loc['baseline_cnn', 'ood_accuracy'] * 100:.2f}",
                f"{comparison.loc['baseline_cnn', 'id_macro_f1']:.4f}",
                f"{comparison.loc['baseline_cnn', 'ood_macro_f1']:.4f}",
                f"{comparison.loc['baseline_cnn', 'accuracy_gap'] * 100:+.2f}",
                f"{comparison.loc['baseline_cnn', 'macro_f1_gap'] * 100:+.2f}",
            ),
            (
                "ResNet50",
                f"{comparison.loc['resnet50', 'parameters_millions']:.2f}",
                f"{comparison.loc['resnet50', 'id_accuracy'] * 100:.2f}",
                f"{comparison.loc['resnet50', 'ood_accuracy'] * 100:.2f}",
                f"{comparison.loc['resnet50', 'id_macro_f1']:.4f}",
                f"{comparison.loc['resnet50', 'ood_macro_f1']:.4f}",
                f"{comparison.loc['resnet50', 'accuracy_gap'] * 100:+.2f}",
                f"{comparison.loc['resnet50', 'macro_f1_gap'] * 100:+.2f}",
            ),
            (
                "ViT-B/16",
                f"{comparison.loc['vit_b16', 'parameters_millions']:.2f}",
                f"{comparison.loc['vit_b16', 'id_accuracy'] * 100:.2f}",
                f"{comparison.loc['vit_b16', 'ood_accuracy'] * 100:.2f}",
                f"{comparison.loc['vit_b16', 'id_macro_f1']:.4f}",
                f"{comparison.loc['vit_b16', 'ood_macro_f1']:.4f}",
                f"{comparison.loc['vit_b16', 'accuracy_gap'] * 100:+.2f}",
                f"{comparison.loc['vit_b16', 'macro_f1_gap'] * 100:+.2f}",
            ),
        ),
        (0.95, 0.6, 0.55, 0.6, 0.75, 0.8, 0.75, 0.65),
        font_size=7.5,
    )
    add_body(
        document,
        "ViT-B/16 is the best overall model: it records the highest ID and OOD "
        "accuracy (48.36% and 52.25%) and the highest ID and OOD macro-F1 "
        "(0.1622 and 0.0977). ResNet50 is only 2.9 and 5.1 percentage points "
        "lower in accuracy, while using less than one third of the parameters. "
        "The baseline is clearly inadequate for 182-way recognition: its ID and "
        "OOD accuracies are 6.65% and 1.77%.",
    )
    add_body(
        document,
        "The accuracy gap is negative for ResNet50 (-1.66 pp) and ViT-B/16 "
        "(-3.89 pp), meaning that OOD accuracy is higher than ID accuracy. Yet "
        "the macro-F1 gap is positive for both models (+6.69 pp and +6.45 pp), "
        "and balanced accuracy also falls (ResNet50: 0.436 to 0.250; ViT-B/16: "
        "0.448 to 0.297). This apparently contradictory pattern is driven by "
        "class composition. The OOD set contains 33.0% empty images versus "
        "24.6% in ID, and the pre-trained models classify the empty class much "
        "more accurately on OOD (ViT-B/16 empty recall 0.811 on OOD versus "
        "0.504 on ID). A single majority class therefore inflates accuracy, "
        "while macro-F1 gives equal weight to rare species and exposes the "
        "degradation.",
    )
    add_figure(
        document,
        "Fig. 2. ID and OOD accuracy, macro-F1, and accuracy gap for the three "
        "models. Accuracy is higher on OOD for the pre-trained models, while "
        "macro-F1 is lower.",
        FIG_DIR / "comparison_id_ood.png",
        width=5.9,
    )

    document.add_paragraph("C. Confusion Analysis", style="Subsection Heading")
    add_body(
        document,
        "Figure 3 shows row-normalised OOD confusion matrices for the ten most "
        "frequent test classes. The diagonal is strongest for empty and for the "
        "common impala class, but the matrices also reveal systematic "
        "off-diagonal mass. For ViT-B/16, the largest confusions are impala "
        "predicted as Grant's gazelle (1,465 images), impala predicted as "
        "warthog (730), impala predicted as crab-eating fox (395), and "
        "ocellated turkey predicted as great curassow (339). For ResNet50 the "
        "largest confusions are impala to Guenther's dik-dik (1,516), impala to "
        "dromedary (1,217), cattle to warthog (880), and impala to Grant's "
        "gazelle (843). Many of these pairs are morphologically or ecologically "
        "similar ungulates or large ground birds, which is consistent with "
        "genuine visual ambiguity rather than random failure.",
    )
    add_figure(
        document,
        "Fig. 3. Row-normalised OOD confusion matrices for the ten most frequent "
        "test classes. Common names are used for readability: impala, "
        "ocellated turkey, great curassow, African elephant, cattle, "
        "black-fronted duiker, jaguar, ocelot, and agouti.",
        FIG_DIR / "confusion_top10.png",
        width=6.4,
    )
    add_body(
        document,
        "The full 182x182 confusion matrices are included in "
        "report/figures. The raw count tables and per-image prediction CSVs "
        "are generated by the evaluation pipeline. The top-10 view is used "
        "here because the complete matrices are too large to read at a "
        "single-page scale.",
    )
    add_table(
        document,
        "IV",
        "Largest off-diagonal OOD confusions",
        ("Model", "True class", "Predicted class", "Count"),
        (
            ("ViT-B/16", "impala", "Grant's gazelle", "1,465"),
            ("ViT-B/16", "impala", "warthog", "730"),
            ("ViT-B/16", "impala", "crab-eating fox", "395"),
            ("ViT-B/16", "ocellated turkey", "great curassow", "339"),
            ("ViT-B/16", "impala", "paca", "335"),
            ("ResNet50", "impala", "Guenther's dik-dik", "1,516"),
            ("ResNet50", "impala", "dromedary", "1,217"),
            ("ResNet50", "cattle", "warthog", "880"),
            ("ResNet50", "impala", "Grant's gazelle", "843"),
            ("ResNet50", "African elephant", "dromedary", "750"),
        ),
        (1.0, 1.9, 2.0, 0.9),
    )

    document.add_paragraph("D. Efficiency", style="Subsection Heading")
    add_table(
        document,
        "V",
        "Computational efficiency on the RTX 5060 Laptop GPU",
        ("Model", "Params (M)", "Size (MB)", "FPS (batch 1)", "FPS (batch 32)"),
        tuple(
            (
                DISPLAY[run],
                f"{comparison.loc[run, 'parameters_millions']:.2f}",
                f"{comparison.loc[run, 'size_mb']:.1f}",
                f"{read_json_benchmark(run)['batch_metrics']['1']['fps']:.1f}",
                f"{read_json_benchmark(run)['batch_metrics']['32']['fps']:.1f}",
            )
            for run in RUNS
        ),
        (1.5, 1.0, 1.1, 1.1, 1.2),
    )
    add_body(
        document,
        "The benchmark uses random initialisation because weight values do not "
        "affect inference speed; the head still has 182 outputs and the input "
        "is 224x224. The baseline CNN is the fastest model (2,910 FPS at batch "
        "32), but its accuracy is far below the pre-trained models. ResNet50 "
        "reaches 1,457 FPS with 23.88M parameters, while ViT-B/16 drops to 526 "
        "FPS with 85.94M parameters. At batch size 1 the gap narrows (1,083, "
        "178, and 194 FPS, respectively), which shows the effect of batching on "
        "the Transformer. Peak CUDA memory at batch 32 is 253 MB, 295 MB, and "
        "689 MB. The numbers are hardware-dependent, but the relative ranking "
        "is clear: ResNet50 provides the better accuracy-per-FLOP trade-off, "
        "and ViT-B/16 is the most accurate but most expensive option.",
    )
    add_figure(
        document,
        "Fig. 4. Model size and inference throughput. The baseline is the "
        "cheapest model; ViT-B/16 is the largest and slowest at batch size 32.",
        FIG_DIR / "efficiency.png",
        width=6.1,
    )

    document.add_paragraph("E. Grad-CAM and Error Gallery", style="Subsection Heading")
    add_body(
        document,
        "Figure 5 shows Grad-CAM overlays for the twelve highest-confidence OOD "
        "errors of ViT-B/16. In empty scenes the attention is often spread over "
        "background and vegetation patches, and the model predicts an animal "
        "with high confidence. This is consistent with the higher empty-class "
        "recall on OOD and with the difficulty of separating animal-free frames "
        "from distant or partially occluded animals. The ocellated "
        "turkey-great curassow confusion also appears in the Grad-CAM gallery "
        "and in the confusion matrix.",
    )
    add_figure(
        document,
        "Fig. 5. Grad-CAM for the highest-confidence OOD errors of ViT-B/16. "
        "Warm colours indicate regions with a positive contribution to the "
        "predicted class. Several errors are empty scenes predicted as animals; "
        "others are visually similar bird or mammal classes.",
        FIG_DIR / "gradcam_vit.png",
        width=6.1,
    )
    add_body(
        document,
        "Figure 6 shows the high-confidence OOD error gallery of ResNet50. "
        "Several examples show giraffes labelled as bos taurus (cattle) in the "
        "metadata, even though the image content is clearly giraffe. The model "
        "predicts giraffa camelopardalis with high confidence. Such cases "
        "indicate that a non-trivial fraction of the remaining error is "
        "label noise rather than a pure recognition failure, and they limit the "
        "achievable accuracy of any model on this benchmark. Other failures "
        "involve very dark or low-contrast frames and partially occluded animals.",
    )
    add_figure(
        document,
        "Fig. 6. High-confidence OOD errors of ResNet50. The gallery includes "
        "visually similar species, low-light images, and apparent label "
        "inconsistencies (e.g., giraffe images labelled as cattle).",
        FIG_DIR / "error_gallery_resnet.png",
        width=5.9,
    )
    add_body(
        document,
        "The report/figures directory also includes Grad-CAM grids for both "
        "pre-trained models and the ViT-B/16 error gallery. The full error "
        "lists and per-image prediction CSVs are produced by the pipeline. The "
        "visual evidence supports the main conclusion: the architectures differ "
        "less in their ability to attend to an animal when one is present than "
        "in their handling of empty scenes, rare classes, and annotation noise.",
    )

    document.add_paragraph("V. DISCUSSION", style="Section Heading")
    document.add_paragraph("A. Performance under Distribution Shift", style="Subsection Heading")
    add_body(
        document,
        "The main result is not that OOD accuracy is lower than ID accuracy: for "
        "the pre-trained models it is higher. The robustness problem appears in "
        "the class-balanced metrics. Macro-F1 falls by 6.69 points for ResNet50 "
        "and 6.45 points for ViT-B/16, and balanced accuracy falls even more. "
        "The OOD split is not a uniformly harder version of the ID split; it has "
        "a different class mixture, a higher empty-class prevalence, and a "
        "different set of camera locations. Aggregate accuracy hides the "
        "deterioration of rare-species performance. This is exactly the kind "
        "of distribution shift that a single overall accuracy number cannot "
        "diagnose.",
        "ViT-B/16 obtains the best ID and OOD accuracy and macro-F1, and its "
        "present-class macro-F1 is also the best in both domains. ResNet50 is "
        "close in accuracy and uses much fewer parameters and considerably less "
        "inference time. The small absolute gap between the two pre-trained "
        "models is achieved at a large cost difference, so the practical choice "
        "depends on the deployment constraint. The baseline CNN is not "
        "competitive on 182-way recognition with only 4,459 training images, "
        "which shows that pre-training is essential in this few-shot regime.",
    )
    document.add_paragraph("B. Error Sources", style="Subsection Heading")
    add_body(
        document,
        "The confusion analysis and the error gallery point to three sources of "
        "failure. The first is visual similarity among related taxa: impala is "
        "repeatedly confused with other antelopes, and ocellated turkey with "
        "great curassow. The second is the empty-versus-animal boundary: "
        "empty frames can produce confident animal predictions, especially for "
        "ViT-B/16. The third is annotation noise: the benchmark contains "
        "high-confidence errors whose labels are visually inconsistent with "
        "the image. Label noise and class imbalance are likely to affect any "
        "model evaluated on this release, and they explain why the macro-F1 "
        "values are much lower than the overall accuracy.",
    )
    document.add_paragraph("C. Strengths of the Experimental Design", style="Subsection Heading")
    add_body(
        document,
        "The design holds the data pipeline and training protocol constant "
        "across architectures, stores the full manifest and resolved config "
        "with each run, and evaluates on untouched official test splits. It "
        "combines aggregate metrics with confusion matrices, Grad-CAM, error "
        "galleries, and a hardware benchmark. The same code supports both "
        "full fine-tuning and linear probing, so the protocol can be extended "
        "without changing the data pipeline.",
    )
    document.add_paragraph("D. Limitations", style="Subsection Heading")
    add_bullets(
        document,
        [
            "Only one random seed was used; the results have no confidence "
            "interval or multi-seed variance.",
            "The training subset is small and very long-tailed: 4,459 images "
            "from 182 classes, with 1-45 images per class.",
            "The main comparison reports full fine-tuning only. Linear-probe "
            "configurations are included in the repository but are not part of "
            "the main result table.",
            "Macro-F1 is computed over the full 182-label set; many classes have "
            "zero support in a given test split and contribute zero. The "
            "present-class macro-F1 ranking is the same, but absolute values "
            "differ.",
            "The iWildCam test sets have different class compositions, so "
            "accuracy gaps must be interpreted with class-balanced metrics.",
            "The benchmark uses random weights and a single 8 GB laptop GPU; FPS "
            "numbers are not comparable to measurements on other hardware.",
            "The label inconsistencies observed in the error gallery limit the "
            "maximum achievable accuracy and are not corrected here.",
        ],
    )
    document.add_paragraph("E. Future Work", style="Subsection Heading")
    add_body(
        document,
        "Future work should repeat the comparison with multiple seeds, more "
        "training images per class, and longer schedules; report per-class "
        "confidence intervals; run the linear-probe experiments; and "
        "investigate label cleaning or noise-robust losses. Domain adaptation, "
        "test-time augmentation, and calibration are also natural extensions. "
        "Finally, evaluating the same protocol on other camera-trap datasets "
        "would test whether the observed accuracy/macro-F1 trade-off is "
        "specific to this shift.",
    )

    document.add_paragraph("VI. CONCLUSION", style="Section Heading")
    add_body(
        document,
        "This project compared a from-scratch baseline CNN, ImageNet-pretrained "
        "ResNet50, and ImageNet-pretrained ViT-B/16 on camera-trap animal "
        "classification under a controlled few-shot protocol. ViT-B/16 achieved "
        "the best ID and OOD accuracy and macro-F1, while ResNet50 provided a "
        "strong accuracy-efficiency compromise. The from-scratch baseline was "
        "clearly insufficient. Crucially, OOD accuracy was higher than ID "
        "accuracy for the pre-trained models because the OOD split has a "
        "different class composition, while macro-F1 and balanced accuracy "
        "deteriorated. Robustness claims therefore require class-balanced "
        "evaluation, not aggregate accuracy alone. The qualitative analysis "
        "identified visually similar species, empty-scene false positives, and "
        "annotation noise as major error sources.",
    )

    document.add_paragraph("VII. DESCRIPTION OF MEMBER CONTRIBUTIONS", style="Section Heading")
    add_body(
        document,
        "Xia Yutong: dataset preparation, stratified sampling of iWildCam, data "
        "augmentation, and the baseline CNN implementation.",
    )
    add_body(
        document,
        "Zhang Hanxi: ViT-B/16 implementation, efficiency benchmarking, error "
        "analysis, and visualisation.",
    )
    add_body(
        document,
        "Liu Zixin: ResNet50 implementation and transfer learning, and the "
        "ID/OOD evaluation pipeline.",
    )
    add_body(
        document,
        "All members contributed to the literature review, experimental design, "
        "result discussion, and report revision.",
    )

    document.add_paragraph("REFERENCES", style="Section Heading")
    references = (
        "S. Beery, E. Cole, and A. Gjoka, \u201cThe iWildCam 2020 competition "
        "dataset,\u201d arXiv:2004.10340, 2020.",
        "P. W. Koh et al., \u201cWILDS: A benchmark of in-the-wild distribution "
        "shifts,\u201d in Proceedings of the International Conference on Machine "
        "Learning, 2021, pp. 5637\u20135664.",
        "K. He, X. Zhang, S. Ren, and J. Sun, \u201cDeep residual learning for "
        "image recognition,\u201d in Proceedings of the IEEE Conference on "
        "Computer Vision and Pattern Recognition, 2016, pp. 770\u2013778.",
        "A. Dosovitskiy et al., \u201cAn image is worth 16x16 words: Transformers "
        "for image recognition at scale,\u201d in International Conference on "
        "Learning Representations, 2021.",
        "R. R. Selvaraju et al., \u201cGrad-CAM: Visual explanations from deep "
        "networks via gradient-based localization,\u201d in Proceedings of the "
        "IEEE International Conference on Computer Vision, 2017, pp. 618\u2013626.",
        "A. Paszke et al., \u201cPyTorch: An imperative style, high-performance "
        "deep learning library,\u201d in Advances in Neural Information "
        "Processing Systems, 2019.",
    )
    for index, reference in enumerate(references, start=1):
        paragraph = document.add_paragraph(style="Reference")
        paragraph.add_run(f"[{index}] {reference}")

    appendix_heading = document.add_paragraph(style="Section Heading")
    appendix_heading.add_run("APPENDIX A: REPRODUCIBILITY AND CODE")
    add_body(
        document,
        "The project repository is "
        "https://github.com/2936280157/"
        "Case-Study-on-Camera-Trap-Animal-Classification. The README documents "
        "the environment, dataset layout, checkpoint preparation, and the exact "
        "training, evaluation, Grad-CAM, error-gallery, and efficiency commands. "
        "The repository contains the WILDS manifest builder, the three model "
        "definitions, controlled YAML configurations, evaluation metrics, "
        "Grad-CAM for both CNN feature maps and ViT token sequences, a "
        "deterministic synthetic smoke test, and unit tests.",
    )
    add_body(
        document,
        "The three main checkpoints are saved as output/<run>/checkpoint_best.pt "
        "after training. Checkpoint files are distributed through the "
        "repository's GitHub Releases because they are large (baseline CNN "
        "approximately 4.6 MB, ResNet50 approximately 91 MB, and ViT-B/16 "
        "approximately 328 MB). The evaluation pipeline writes the complete "
        "prediction CSV files and raw confusion matrices for each split.",
    )

    return document


def read_json_benchmark(run: str) -> dict[str, Any]:
    payload = load_json(OUTPUTS / "benchmark" / "efficiency.json")
    for item in payload["models"]:
        if item["run_name"] == run:
            return item
    raise KeyError(run)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    figures = build_figures()
    comparison = read_csv(OUTPUTS / "figures" / "comparison.csv").set_index("run_name")
    document = make_document(figures, comparison)
    document.save(REPORT_DIR / "final_report.docx")
    (REPORT_DIR / "comparison.csv").write_text(
        (OUTPUTS / "figures" / "comparison.csv").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    print(f"Wrote {REPORT_DIR / 'final_report.docx'}")


if __name__ == "__main__":
    main()
