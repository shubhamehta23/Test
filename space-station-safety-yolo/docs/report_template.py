#!/usr/bin/env python3
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from pathlib import Path


def generate_docx(out_path: str = "docs/Space_Station_Safety_Detection_Report_Template.docx"):
    doc = Document()

    # Title
    title = doc.add_paragraph()
    run = title.add_run("Space Station Safety Equipment Detection - Hackathon Report")
    run.bold = True
    run.font.size = Pt(20)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_paragraph("Team: _______________________")
    doc.add_paragraph("Date: _______________________")

    doc.add_heading("Methodology", level=1)
    doc.add_paragraph(
        "Describe the YOLO-based approach, synthetic dataset generation, data splits, augmentation, model selection, and training configuration."
    )

    doc.add_heading("Results & Metrics", level=1)
    doc.add_paragraph("Report mAP@0.5, precision, recall. Include the confusion matrix and sample predictions.")
    doc.add_paragraph("Insert figures from the runs directory:")
    doc.add_paragraph("- runs/.../confusion_matrix.png")
    doc.add_paragraph("- runs/.../PR_curve.png")
    doc.add_paragraph("- runs/.../results.png")

    doc.add_heading("Challenges & Solutions", level=1)
    doc.add_paragraph("Summarize issues faced and how you addressed them (e.g., class imbalance, overfitting).")

    doc.add_heading("Conclusion & Future Work", level=1)
    doc.add_paragraph("Key takeaways and next steps (e.g., larger dataset, better augmentations, improved model).")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    print(f"Saved template to {out_path}")


if __name__ == "__main__":
    generate_docx()
