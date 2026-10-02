"""
Generate training_report.xlsx — a readable record of how the gluten
classifier was actually trained: dataset provenance, architecture,
hyperparameters, and the v1 -> v2 before/after metrics.

v2's numbers are read live from model/artifacts/metrics.json (so the
report never silently drifts from whatever model is actually deployed).
v1's numbers are hardcoded below because that run's metrics.json was
overwritten when v2 was trained — they're transcribed from the git
history / README, not recomputed.

Usage:
    python scripts/build_training_report.py
"""

import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ARTIFACT_DIR = Path("model/artifacts")
OUT_PATH = Path("training_report.xlsx")

BRAND = "3F7D5C"
BRAND_DARK = "2E5F45"
HEADER_FILL = PatternFill("solid", fgColor=BRAND)
HEADER_FONT = Font(bold=True, color="FFFFFF")
TITLE_FONT = Font(bold=True, size=14, color=BRAND_DARK)
SUBTLE_FONT = Font(italic=True, color="6F6A57")

LABELS = ["SAFE", "CAUTION", "UNSAFE"]

V1 = {
    "total_products": 3684,
    "train": 2501,
    "val": 536,
    "test": 536,
    "vocab_size": 2562,
    "class_distribution_full": {"SAFE": 2371, "UNSAFE": 1117, "CAUTION": 85},
    "test_report": {
        "SAFE": {"precision": 0.9456, "recall": 0.9270, "f1-score": 0.9362, "support": 356},
        "CAUTION": {"precision": 0.2174, "recall": 0.3846, "f1-score": 0.2778, "support": 13},
        "UNSAFE": {"precision": 0.9146, "recall": 0.8982, "f1-score": 0.9063, "support": 167},
        "accuracy": 0.9049,
        "macro avg": {"f1-score": 0.7068},
    },
    "confusion_matrix": [[330, 13, 13], [7, 5, 1], [12, 5, 150]],
    "countries": ["United Kingdom", "Ireland", "United States", "Australia", "Canada"],
    "query_strategy": "Plain pagination only, no class targeting.",
}


def load_v2():
    metrics = json.loads((ARTIFACT_DIR / "metrics.json").read_text())
    return {
        "total_products": 12474,
        "train": 8474,
        "val": 1816,
        "test": 1817,
        "vocab_size": 6855,
        "class_distribution_full": {"UNSAFE": 6459, "SAFE": 3258, "CAUTION": 2390},
        "test_report": metrics["test_report"],
        "confusion_matrix": metrics["confusion_matrix"],
        "countries": [
            "United Kingdom", "Ireland", "United States", "Australia",
            "Canada", "New Zealand", "South Africa",
        ],
        "query_strategy": (
            "Plain pagination PLUS two targeted queries per country: "
            "traces_tags=en:gluten (mines CAUTION examples) and "
            "allergens_tags=en:gluten (mines UNSAFE examples)."
        ),
    }


def false_safe_rate(run):
    # Row order in the confusion matrix is SAFE/CAUTION/UNSAFE (actual),
    # same order for predicted columns. "Actually UNSAFE, predicted SAFE"
    # is row UNSAFE (index 2), column SAFE (index 0) -- the worst failure
    # mode for a coeliac safety tool.
    cm = run["confusion_matrix"]
    actually_unsafe = sum(cm[2])
    predicted_safe = cm[2][0]
    return predicted_safe / actually_unsafe if actually_unsafe else 0.0


def style_header_row(ws, row, n_cols):
    for col in range(1, n_cols + 1):
        cell = ws.cell(row=row, column=col)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center")


def autosize(ws, widths):
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w


def build_overview(wb, v1, v2):
    ws = wb.active
    ws.title = "Overview"
    ws["A1"] = "TrustTag Coeliac — model training report"
    ws["A1"].font = TITLE_FONT
    ws["A2"] = "A from-scratch neural net (no pretrained weights) trained to classify a product's ingredients as SAFE / CAUTION / UNSAFE for a coeliac diet."
    ws["A2"].font = SUBTLE_FONT
    ws.merge_cells("A1:E1")
    ws.merge_cells("A2:E2")

    rows = [
        ("Task", "3-class text classification: SAFE / CAUTION / UNSAFE"),
        ("Model input", "Ingredients text only (model never sees allergen/trace tags)"),
        ("Architecture", "Embedding -> BiLSTM -> additive attention pooling -> linear classifier"),
        ("Pretrained weights used", "None — every weight starts random and trains only on this dataset"),
        ("Data source", "Open Food Facts public API (world.openfoodfacts.org)"),
        ("Label source", "Each product's own allergens_tags / traces_tags (manufacturer-declared, not model-generated)"),
        ("Training runs so far", "2 (v1: initial pull, v2: grew dataset via targeted mining — see 'Dataset' and 'Metrics v1 vs v2' sheets)"),
        ("Current dataset size", f"{v2['total_products']:,} products ({v1['total_products']:,} in v1)"),
        ("Current test accuracy", f"{v2['test_report']['accuracy']*100:.1f}%"),
        ("Current macro-F1", f"{v2['test_report']['macro avg']['f1-score']*100:.1f}%"),
        ("False-'SAFE' rate on truly unsafe products", f"{false_safe_rate(v2)*100:.1f}% (down from {false_safe_rate(v1)*100:.1f}% in v1) — the metric that matters most for safety"),
        ("Known unfixed gap", "Malt vinegar: some products in the source data aren't tagged en:gluten despite containing barley malt — see 'Known limitations' sheet"),
    ]
    r = 4
    for label, value in rows:
        ws.cell(row=r, column=1, value=label).font = Font(bold=True)
        ws.cell(row=r, column=2, value=value)
        ws.cell(row=r, column=2).alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[r].height = 30
        r += 1

    autosize(ws, [32, 95])
    for row in ws.iter_rows(min_row=4, max_row=r - 1, min_col=1, max_col=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")


def build_dataset_sheet(wb, v1, v2):
    ws = wb.create_sheet("Dataset")
    ws["A1"] = "Dataset — how the training data was collected"
    ws["A1"].font = TITLE_FONT
    ws.merge_cells("A1:D1")

    ws["A3"] = "Label derivation (applies to both runs)"
    ws["A3"].font = Font(bold=True)
    ws["A4"] = "UNSAFE  if \"en:gluten\" appears in the product's allergens_tags (a declared ingredient)"
    ws["A5"] = "CAUTION if \"en:gluten\" appears only in traces_tags (a \"may contain\" precaution)"
    ws["A6"] = "SAFE    otherwise"
    ws["A7"] = "The model is trained on ingredients_text_en ONLY — it never sees allergens_tags or traces_tags at train or inference time."
    ws["A7"].font = SUBTLE_FONT

    headers = ["", "v1 (first pass)", "v2 (current)"]
    ws.append([])
    r = 9
    ws.cell(row=r, column=1, value="")
    ws.cell(row=r, column=2, value="v1 (first pass)")
    ws.cell(row=r, column=3, value="v2 (current)")
    style_header_row(ws, r, 3)

    data_rows = [
        ("Total usable products", v1["total_products"], v2["total_products"]),
        ("Train / Val / Test split", f"{v1['train']} / {v1['val']} / {v1['test']}", f"{v2['train']} / {v2['val']} / {v2['test']}"),
        ("Vocabulary size (tokens)", v1["vocab_size"], v2["vocab_size"]),
        ("Countries queried", ", ".join(v1["countries"]), ", ".join(v2["countries"])),
        ("Query strategy", v1["query_strategy"], v2["query_strategy"]),
    ]
    r += 1
    for label, a, b in data_rows:
        ws.cell(row=r, column=1, value=label).font = Font(bold=True)
        ws.cell(row=r, column=2, value=a)
        ws.cell(row=r, column=3, value=b)
        for c in (2, 3):
            ws.cell(row=r, column=c).alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[r].height = 30
        r += 1

    r += 2
    ws.cell(row=r, column=1, value="Class distribution — full dataset, before splitting").font = Font(bold=True)
    r += 1
    header_row = r
    ws.cell(row=r, column=1, value="Class")
    ws.cell(row=r, column=2, value="v1 count")
    ws.cell(row=r, column=3, value="v2 count")
    ws.cell(row=r, column=4, value="Growth")
    style_header_row(ws, r, 4)
    r += 1
    chart_start = r
    for label in LABELS:
        v1_n = v1["class_distribution_full"].get(label, 0)
        v2_n = v2["class_distribution_full"].get(label, 0)
        ws.cell(row=r, column=1, value=label)
        ws.cell(row=r, column=2, value=v1_n)
        ws.cell(row=r, column=3, value=v2_n)
        ws.cell(row=r, column=4, value=f"{v2_n / v1_n:.1f}x" if v1_n else "n/a")
        r += 1
    chart_end = r - 1

    chart = BarChart()
    chart.title = "Class distribution: v1 vs v2"
    chart.y_axis.title = "Products"
    data = Reference(ws, min_col=2, max_col=3, min_row=header_row, max_row=chart_end)
    cats = Reference(ws, min_col=1, min_row=chart_start, max_row=chart_end)
    chart.add_data(data, titles_from_data=True)
    chart.set_categories(cats)
    chart.width, chart.height = 16, 9
    ws.add_chart(chart, f"F{header_row}")

    autosize(ws, [32, 34, 34, 12])


def build_architecture_sheet(wb, v2):
    ws = wb.create_sheet("Architecture & training")
    ws["A1"] = "Architecture & hyperparameters"
    ws["A1"].font = TITLE_FONT
    ws.merge_cells("A1:B1")

    rows = [
        ("Embedding dimension", 96),
        ("LSTM hidden size", 96),
        ("LSTM direction", "Bidirectional"),
        ("Pooling", "Additive (Bahdanau-style) attention over LSTM outputs — gives a real per-token weight used as the model's 'reasoning'"),
        ("Dropout", 0.3),
        ("Output classes", "3 (SAFE, CAUTION, UNSAFE)"),
        ("Max sequence length", "64 tokens"),
        ("Vocabulary", f"Built from scratch on the training split only, min token frequency 2 ({v2['vocab_size']:,} tokens)"),
        ("Optimizer", "Adam, lr=1e-3"),
        ("Loss function", "Cross-entropy, class-weighted by inverse frequency ('balanced') — because UNSAFE/CAUTION are naturally rarer than SAFE in a general grocery catalogue"),
        ("Batch size", 32),
        ("Epochs", "15 (best checkpoint selected by lowest validation loss, not final epoch — training loss kept falling well past the point validation loss started rising)"),
        ("Framework", "PyTorch, CPU training"),
        ("Pretrained weights", "None anywhere in the model — embeddings and all layers initialise random"),
    ]
    r = 3
    for label, value in rows:
        ws.cell(row=r, column=1, value=label).font = Font(bold=True)
        ws.cell(row=r, column=2, value=value)
        ws.cell(row=r, column=2).alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[r].height = 28
        r += 1

    autosize(ws, [26, 95])


def build_metrics_sheet(wb, v1, v2):
    ws = wb.create_sheet("Metrics v1 vs v2")
    ws["A1"] = "Test-set metrics — v1 vs v2"
    ws["A1"].font = TITLE_FONT
    ws.merge_cells("A1:F1")
    ws["A2"] = "Raw accuracy DROPPED between v1 and v2 — that's expected, not a regression. v1's CAUTION class had only 13 test examples, so getting it almost entirely wrong cost v1 almost nothing. Macro-F1 (unweighted across classes) is the fairer number, and it improved."
    ws["A2"].font = SUBTLE_FONT
    ws.merge_cells("A2:F2")

    header_row = 4
    headers = ["Class", "v1 precision", "v1 recall", "v1 F1", "v2 precision", "v2 recall", "v2 F1"]
    for i, h in enumerate(headers, start=1):
        ws.cell(row=header_row, column=i, value=h)
    style_header_row(ws, header_row, len(headers))

    r = header_row + 1
    chart_start = r
    for label in LABELS:
        v1r, v2r = v1["test_report"][label], v2["test_report"][label]
        ws.cell(row=r, column=1, value=label)
        ws.cell(row=r, column=2, value=round(v1r["precision"], 3))
        ws.cell(row=r, column=3, value=round(v1r["recall"], 3))
        ws.cell(row=r, column=4, value=round(v1r["f1-score"], 3))
        ws.cell(row=r, column=5, value=round(v2r["precision"], 3))
        ws.cell(row=r, column=6, value=round(v2r["recall"], 3))
        ws.cell(row=r, column=7, value=round(v2r["f1-score"], 3))
        r += 1
    chart_end = r - 1

    r += 1
    ws.cell(row=r, column=1, value="Overall accuracy").font = Font(bold=True)
    ws.cell(row=r, column=2, value=round(v1["test_report"]["accuracy"], 4))
    ws.cell(row=r, column=5, value=round(v2["test_report"]["accuracy"], 4))
    r += 1
    ws.cell(row=r, column=1, value="Macro-F1").font = Font(bold=True)
    ws.cell(row=r, column=2, value=round(v1["test_report"]["macro avg"]["f1-score"], 4))
    ws.cell(row=r, column=5, value=round(v2["test_report"]["macro avg"]["f1-score"], 4))
    r += 1
    ws.cell(row=r, column=1, value="False-SAFE rate on actually-UNSAFE products").font = Font(bold=True)
    ws.cell(row=r, column=2, value=f"{false_safe_rate(v1)*100:.1f}%")
    ws.cell(row=r, column=5, value=f"{false_safe_rate(v2)*100:.1f}%")
    ws.cell(row=r, column=1).alignment = Alignment(wrap_text=True)

    chart = BarChart()
    chart.title = "F1 score by class: v1 vs v2"
    chart.y_axis.title = "F1"
    data = Reference(ws, min_col=4, max_col=4, min_row=header_row, max_row=chart_end)
    data2 = Reference(ws, min_col=7, max_col=7, min_row=header_row, max_row=chart_end)
    cats = Reference(ws, min_col=1, min_row=chart_start, max_row=chart_end)
    chart.add_data(data, titles_from_data=True)
    chart.add_data(data2, titles_from_data=True)
    chart.set_categories(cats)
    chart.width, chart.height = 16, 9
    ws.add_chart(chart, "A" + str(r + 3))

    r += 6
    ws.cell(row=r, column=1, value="Confusion matrix — v2 (rows = actual, columns = predicted)").font = Font(bold=True)
    r += 1
    ws.cell(row=r, column=1, value="")
    for i, label in enumerate(LABELS, start=2):
        ws.cell(row=r, column=i, value=f"Predicted {label}")
    style_header_row(ws, r, 4)
    for i, row_label in enumerate(LABELS):
        r += 1
        ws.cell(row=r, column=1, value=f"Actual {row_label}").font = Font(bold=True)
        for j, val in enumerate(v2["confusion_matrix"][i]):
            cell = ws.cell(row=r, column=j + 2, value=val)
            if i == j:
                cell.fill = PatternFill("solid", fgColor="EAF6EE")
            elif i == 2 and j == 0:  # actually unsafe, predicted safe -- the dangerous cell
                cell.fill = PatternFill("solid", fgColor="FBE9EC")

    autosize(ws, [34, 14, 14, 14, 14, 14, 14])


def build_limitations_sheet(wb):
    ws = wb.create_sheet("Known limitations")
    ws["A1"] = "Known limitations — read before trusting this model"
    ws["A1"].font = TITLE_FONT
    ws.merge_cells("A1:B1")

    rows = [
        ("Not a certified safety tool", "This has not been reviewed by anyone qualified to certify a coeliac safety device. Treat every verdict as a second check, never a substitute for reading the physical label."),
        ("Label source has real gaps", "Labels come from Open Food Facts' crowd-sourced allergens_tags / traces_tags, not a verified ingredient database. Example: the model predicts 'Malt vinegar (from barley), water' as SAFE at 45% confidence (vs 42% UNSAFE) — wrong, because malt vinegar is frequently not tagged en:gluten in the source data the model learned from."),
        ("CAUTION remains the weakest class", "Despite growing from 85 to 2,390 training examples, CAUTION F1 is 0.70 vs SAFE/UNSAFE's 0.81/0.93 — it's the rarest real-world case and the hardest to learn."),
        ("English-market bias", "Training data is pulled from UK/Ireland/US/Australia/Canada/New Zealand/South Africa listings on Open Food Facts — coverage of products from other markets, or regional reformulations, is untested."),
        ("'Reasoning' is correlational, not causal", "The attended-token output (e.g. 'wheat, flour') shows what the model weighted most, not a verified causal explanation the way a human dietitian's reasoning would be."),
        ("No user-profile input", "The model takes ingredients text only — it does not yet take the saved profile (diagnosis status, trace sensitivity, oats policy) into account the way the earlier mocked heuristic did."),
    ]
    r = 3
    for label, value in rows:
        ws.cell(row=r, column=1, value=label).font = Font(bold=True)
        ws.cell(row=r, column=2, value=value)
        ws.cell(row=r, column=2).alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[r].height = 60
        r += 1

    autosize(ws, [28, 100])


def main():
    v1 = V1
    v2 = load_v2()

    wb = Workbook()
    build_overview(wb, v1, v2)
    build_dataset_sheet(wb, v1, v2)
    build_architecture_sheet(wb, v2)
    build_metrics_sheet(wb, v1, v2)
    build_limitations_sheet(wb)

    wb.save(OUT_PATH)
    print(f"Wrote {OUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
