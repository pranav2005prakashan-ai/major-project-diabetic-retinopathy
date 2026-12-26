"""
generate_preprocessing_pdf.py
Generates a formal, professional PDF document detailing the Data Preprocessing Pipeline
for the Diabetic Retinopathy Detection Major Project.
Uses 100% standard ASCII for strict FPDF2 compatibility.
"""

import os, sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from fpdf import FPDF
from fpdf.enums import XPos, YPos

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PDF  = os.path.join(BASE_DIR, "data", "Data_Preprocessing_Pipeline_Report.pdf")

# Palette (RGB tuples)
DARK_BG   = (10,  14,  26)
CARD_BG   = (13,  31,  58)
ACCENT    = (56, 189, 248)       # Cyan
GREEN     = (0,  200, 140)
YELLOW    = (240, 192,  64)
WHITE     = (255, 255, 255)
MUTED     = (90, 110, 140)
TEXT      = (200, 215, 230)
BORDER_C  = (30, 60, 100)

class PreprocessingDoc(FPDF):

    def footer(self):
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(*MUTED)
        self.cell(0, 8, f"RetinaScan AI  |  Data Preprocessing Technical Outline  |  Page {self.page_no()}", align="C")

    def bg(self):
        self.set_fill_color(*DARK_BG)
        self.set_draw_color(*DARK_BG)
        self.rect(0, 0, self.w, self.h, "F")

    def fill(self, x, y, w, h, rgb):
        self.set_fill_color(*rgb)
        self.set_draw_color(*rgb)
        self.rect(x, y, w, h, "F")

    def page_hdr(self, title):
        self.fill(0, 0, self.w, 16, CARD_BG)
        self.set_xy(15, 4)
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(*ACCENT)
        self.cell(0, 8, title)
        self.ln(13)

    def section(self, num, label):
        self.ln(3)
        y = self.get_y()
        self.fill(15, y, 3, 7, ACCENT)
        self.set_xy(20, y)
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(*ACCENT)
        self.cell(0, 7, f"{num}  {label}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_draw_color(*ACCENT)
        self.set_line_width(0.25)
        self.line(15, self.get_y(), 195, self.get_y())
        self.set_line_width(0.2)
        self.ln(2.5)

    def body_p(self, text, w=180):
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(*TEXT)
        self.set_x(15)
        self.multi_cell(w, 5, text)
        self.ln(1.5)

    def step_card(self, step_num, title, tool_text, purpose, mechanics):
        y = self.get_y()
        self.fill(15, y, 180, 26, CARD_BG)
        self.set_draw_color(*BORDER_C)
        self.rect(15, y, 180, 26, "D")
        
        # Step tag
        self.fill(18, y + 3, 16, 5, ACCENT)
        self.set_xy(18, y + 3)
        self.set_font("Helvetica", "B", 8)
        self.set_text_color(*DARK_BG)
        self.cell(16, 5, f"STEP {step_num}", align="C")

        # Title
        self.set_xy(37, y + 3)
        self.set_font("Helvetica", "B", 9.5)
        self.set_text_color(*WHITE)
        self.cell(100, 5, title)

        # Tool
        self.set_xy(140, y + 3)
        self.set_font("Courier", "B", 8)
        self.set_text_color(*ACCENT)
        self.cell(50, 5, tool_text, align="R")

        # Purpose
        self.set_xy(18, y + 9)
        self.set_font("Helvetica", "B", 8)
        self.set_text_color(*YELLOW)
        self.cell(18, 4.5, "Problem/Goal:")
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*TEXT)
        self.cell(150, 4.5, purpose)

        # Mechanics
        self.set_xy(18, y + 14)
        self.set_font("Helvetica", "B", 8)
        self.set_text_color(*GREEN)
        self.cell(18, 4.5, "Methodology:")
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*TEXT)
        self.cell(150, 4.5, mechanics)

        self.ln(28)


def build_pdf():
    pdf = PreprocessingDoc()
    pdf.set_auto_page_break(auto=True, margin=15)
    pw = pdf.w

    # ==============================================================
    # PAGE 1: TITLE & EXECUTIVE SUMMARY & ARCHITECTURE OVERVIEW
    # ==============================================================
    pdf.add_page()
    pdf.bg()

    # Top strip
    for i in range(40):
        t = i / 40.0
        r = int(ACCENT[0]*(1-t) + DARK_BG[0]*t)
        g = int(ACCENT[1]*(1-t) + DARK_BG[1]*t)
        b = int(ACCENT[2]*(1-t) + DARK_BG[2]*t)
        pdf.fill(0, i * 0.4, pw, 0.42, (r, g, b))

    pdf.set_xy(0, 20)
    pdf.set_font("Helvetica", "B", 22)
    pdf.set_text_color(*WHITE)
    pdf.cell(pw, 10, "Data Preprocessing Technical Outline", align="C")

    pdf.set_xy(0, 31)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(*ACCENT)
    pdf.cell(pw, 6, "RetinaScan AI  |  Deep Learning-Based Diabetic Retinopathy Detection", align="C")

    # Divider
    pdf.set_draw_color(*ACCENT)
    pdf.set_line_width(0.5)
    pdf.line(35, 41, pw - 35, 41)
    pdf.set_line_width(0.2)

    # Metadata Card
    pdf.fill(20, 45, pw - 40, 26, CARD_BG)
    pdf.set_draw_color(*BORDER_C)
    pdf.rect(20, 45, pw - 40, 26, "D")

    details = [
        ("Project Title:", "Detection and Classification of Diabetic Retinopathy using Transfer Learning"),
        ("Student Name:", "Pranav Prakashan (pranavprakashan2005)"),
        ("Dataset Source:", "APTOS 2019 Blindness Detection (Fundus Photography)"),
        ("Model Backbone:", "EfficientNetB3 / EfficientNetB4 Transfer Learning Architecture")
    ]
    my = 47
    for lbl, val in details:
        pdf.set_xy(25, my)
        pdf.set_font("Helvetica", "B", 8)
        pdf.set_text_color(*MUTED)
        pdf.cell(32, 5, lbl)
        pdf.set_font("Helvetica", "", 8)
        pdf.set_text_color(*TEXT)
        pdf.cell(0, 5, val)
        my += 5.5

    pdf.set_y(76)

    # Section 1: Executive Summary
    pdf.section("1.", "Executive Summary & Clinical Rationale")
    pdf.body_p(
        "Diabetic Retinopathy (DR) is the primary cause of preventable blindness among working-age individuals worldwide. "
        "Early vascular changes, such as microaneurysms, hemorrhages, and cotton wool spots, are subtle and often concealed "
        "by severe illumination gradients and varied camera calibration across clinical environments."
    )
    pdf.body_p(
        "Raw retinal images present significant challenges: extreme resolution disparities (ranging from 1050x1050 to "
        "3216x2136 pixels), irregular black borders, severe illumination falloff (vignetting), and acute class imbalance "
        "(ratio exceeding 9:1). The preprocessing pipeline systematically cleans, standardizes, contrast-enhances, and "
        "balances the dataset to enable robust gradient convergence in transfer learning architectures."
    )

    # Section 2: Pipeline Diagram
    pdf.section("2.", "End-to-End Pipeline Workflow")
    
    stages = [
        ("Raw Fundus Capture", "Uncurated RGB Images (Variable size, black borders, lighting falloff)"),
        ("1. Circle Cropping", "crop_image_from_gray(): Removes non-retinal black background border"),
        ("2. Spatial Resizing", "cv2.resize() to 224x224 (EfficientNetB3 standard input tensor size)"),
        ("3. Contrast Enhancement", "Ben Graham Method: Gaussian subtractive filtering to accentuate lesions"),
        ("4. Normalization", "Channel scaling from [0, 255] into floating-point range [0.0, 1.0]"),
        ("5. Stratified Splitting", "70% Train, 15% Validation, 15% Test maintaining exact grade ratios"),
        ("6. Imbalance Balancing", "Targeted Multi-Transform Augmentation (Rotations, Flips, Jitter, Zoom)")
    ]

    for idx, (stg_name, stg_desc) in enumerate(stages):
        y = pdf.get_y()
        pdf.fill(20, y, 6, 7, ACCENT if idx > 0 else (200, 70, 70))
        pdf.set_xy(20, y)
        pdf.set_font("Courier", "B", 7)
        pdf.set_text_color(*DARK_BG)
        pdf.cell(6, 7, str(idx) if idx > 0 else "*", align="C")

        pdf.set_xy(28, y)
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_text_color(*WHITE)
        pdf.cell(48, 7, stg_name)

        pdf.set_xy(78, y)
        pdf.set_font("Helvetica", "", 8)
        pdf.set_text_color(*MUTED)
        pdf.cell(0, 7, stg_desc)
        pdf.ln(7.5)

    # ==============================================================
    # PAGE 2: IN-DEPTH STEPS 1 TO 4
    # ==============================================================
    pdf.add_page()
    pdf.bg()
    pdf.page_hdr("Preprocessing Pipeline  |  Detailed Technical Mechanics")

    pdf.section("3.", "Detailed Technical Stages (Phase I: Standardization)")

    pdf.step_card(
        step_num="1",
        title="Circle Crop & Background Border Elimination",
        tool_text="OpenCV / Gray Thresholding",
        purpose="Strip useless black framing and camera vignetting artifacts.",
        mechanics="Converts image to grayscale, applies mask (val > 7), computes tight active bounding box, crops fundus disc."
    )

    pdf.step_card(
        step_num="2",
        title="Spatial Resizing & Dimension Standardization",
        tool_text="Bilinear Interpolation (224x224)",
        purpose="Harmonize inputs for CNN tensor ingestion while preserving aspect fidelity.",
        mechanics="Downsamples cropped fundus circular fields to uniform 224x224x3 input tensors using cv2.INTER_LINEAR."
    )

    pdf.step_card(
        step_num="3",
        title="Ben Graham Contrast Enhancement (Subtractive Filter)",
        tool_text="cv2.addWeighted + GaussianBlur",
        purpose="Correct severe illumination falloff and enhance microvascular visibility.",
        mechanics="Computes Enhanced = 4 * Image - 4 * GaussianBlur(Image, sigma=10) + 128 (Neutral baseline blending)."
    )

    pdf.step_card(
        step_num="4",
        title="Tensor Normalization & Scaling",
        tool_text="Float32 Conversion / 255.0",
        purpose="Eliminate exploding/vanishing gradient risks and stabilize convergence.",
        mechanics="Divides all 8-bit integer pixel values [0, 255] by 255.0 to produce normalized tensors in range [0.0, 1.0]."
    )

    # Formula Box for Ben Graham
    pdf.ln(2)
    pdf.section("4.", "Mathematical Formulation: Ben Graham Enhancement")
    fy = pdf.get_y()
    pdf.fill(20, fy, 170, 24, CARD_BG)
    pdf.set_draw_color(*BORDER_C)
    pdf.rect(20, fy, 170, 24, "D")

    pdf.set_xy(25, fy + 4)
    pdf.set_font("Courier", "B", 10)
    pdf.set_text_color(*ACCENT)
    pdf.cell(0, 5, "I_enhanced = alpha * I_original + beta * GaussianBlur(I_original, sigmaX) + gamma")

    pdf.set_xy(25, fy + 12)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(*TEXT)
    pdf.cell(0, 5, "Where alpha = 4.0,  beta = -4.0 (illumination subtraction),  sigmaX = 10,  gamma = 128 (gray baseline).")
    pdf.ln(28)

    pdf.body_p(
        "Clinical Impact: Clinical fundus photos typically suffer from significant lighting inconsistencies. "
        "The subtraction of low-frequency Gaussian-blurred illumination isolates micro-lesions, exudates, and "
        "hemorrhages from the background retina, enabling the feature extractors of EfficientNet to focus immediately "
        "on pathogenic structural patterns rather than illumination artifacts."
    )

    # ==============================================================
    # PAGE 3: SPLITTING, AUGMENTATION & CLASS IMBALANCE METRICS
    # ==============================================================
    pdf.add_page()
    pdf.bg()
    pdf.page_hdr("Preprocessing Pipeline  |  Splitting & Imbalance Balancing")

    pdf.section("5.", "Stratified Splitting & Imbalance Correction")
    pdf.body_p(
        "Medical diagnosis datasets routinely exhibit severe imbalance. In the APTOS 2019 dataset, Grade 0 (No DR) "
        "represented nearly 49% of all samples, while Grade 3 (Severe NPDR) comprised only 5.3% (a 9:1 imbalance ratio). "
        "To evaluate the skew quantitatively, we utilized Normalized Shannon Entropy (H_norm):"
    )

    # Entropy formula box
    ey = pdf.get_y()
    pdf.fill(25, ey, 160, 19, CARD_BG)
    pdf.set_draw_color(*BORDER_C)
    pdf.rect(25, ey, 160, 19, "D")

    pdf.set_xy(30, ey + 3)
    pdf.set_font("Courier", "B", 9.5)
    pdf.set_text_color(*ACCENT)
    pdf.cell(0, 5, "H_norm = -SUM[ p_i * log2(p_i) ] / log2(N_classes)")

    pdf.set_xy(30, ey + 9.5)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(*TEXT)
    pdf.cell(0, 5, "Baseline Entropy: H_norm = 0.8046 (Severe Skew)  -->  Post-Augmentation: H_norm = 1.0000 (Parity)")
    pdf.ln(24)

    # Augmentation Table
    pdf.section("6.", "Class Distribution & Augmentation Balancing Results")

    col_w = [55, 25, 25, 25, 25, 25]
    headers = ["Class Grade", "Raw", "Augmented", "Net Gain", "Ratio Raw", "Ratio Balanced"]

    x0 = 15
    pdf.fill(x0, pdf.get_y(), 180, 7, CARD_BG)
    pdf.set_xy(x0, pdf.get_y())
    for hdr, w in zip(headers, col_w):
        pdf.set_font("Helvetica", "B", 7.5)
        pdf.set_text_color(*ACCENT)
        pdf.cell(w, 7, hdr, align="C")
    pdf.ln(7)

    table_data = [
        ("Grade 0: No DR", "1,434", "1,434", "0", "48.9%", "20.0%"),
        ("Grade 1: Mild NPDR", "300", "1,434", "+1,134", "10.2%", "20.0%"),
        ("Grade 2: Moderate NPDR", "808", "1,434", "+626", "27.6%", "20.0%"),
        ("Grade 3: Severe NPDR", "154", "1,434", "+1,280", "5.3%", "20.0%"),
        ("Grade 4: Proliferative DR", "234", "1,434", "+1,200", "8.0%", "20.0%"),
    ]

    for i, row in enumerate(table_data):
        yr = pdf.get_y()
        pdf.fill(x0, yr, 180, 7, (12, 28, 55) if i % 2 == 0 else (15, 34, 65))
        pdf.set_xy(x0 + 4, yr)
        pdf.set_font("Helvetica", "B" if i == 0 else "", 7.5)
        pdf.set_text_color(*WHITE)
        pdf.cell(col_w[0] - 4, 7, row[0])

        for c_idx, val in enumerate(row[1:]):
            pdf.set_xy(x0 + col_w[0] + c_idx * col_w[1], yr)
            pdf.set_font("Helvetica", "", 7.5)
            if c_idx == 2 and val != "0":
                pdf.set_text_color(*GREEN)
            else:
                pdf.set_text_color(*TEXT)
            pdf.cell(col_w[c_idx + 1], 7, val, align="C")
        pdf.ln(7)

    # Totals Row
    yt = pdf.get_y()
    pdf.fill(x0, yt, 180, 8, (20, 50, 90))
    pdf.set_xy(x0 + 4, yt + 1)
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_text_color(*WHITE)
    pdf.cell(col_w[0] - 4, 6, "TOTAL SAMPLES")
    pdf.set_xy(x0 + col_w[0], yt + 1); pdf.cell(col_w[1], 6, "2,930", align="C")
    pdf.set_xy(x0 + col_w[0] + col_w[1], yt + 1); pdf.set_text_color(*GREEN); pdf.cell(col_w[2], 6, "7,170", align="C")
    pdf.set_xy(x0 + col_w[0] + 2*col_w[1], yt + 1); pdf.set_text_color(*ACCENT); pdf.cell(col_w[3], 6, "+4,240", align="C")
    pdf.set_xy(x0 + col_w[0] + 3*col_w[1], yt + 1); pdf.set_text_color(*WHITE); pdf.cell(col_w[4], 6, "100%", align="C")
    pdf.set_xy(x0 + col_w[0] + 4*col_w[1], yt + 1); pdf.cell(col_w[5], 6, "100%", align="C")
    pdf.ln(11)

    # Section 7: Augmentation Techniques
    pdf.section("7.", "Domain-Specific Data Augmentation Strategies")
    
    augs = [
        ("Random Rotation (0 - 360 deg):", "Retinal fundus anatomy is rotationally invariant; pathology is unconstrained by orientation."),
        ("Horizontal & Vertical Flips:", "Simulates mirror bilateral gaze variance without introducing clinical anomalies."),
        ("Brightness Jitter (+/-25%):", "Replicates clinical variance across flash exposure settings and pupil dilation quality."),
        ("Random Zoom (+/-10%):", "Accounts for varying patient corneal distance and variable focal lengths across fundus cameras."),
        ("Translation Shift (+/-5% X/Y):", "Simulates slight off-center fixation from uncooperative or impaired patients.")
    ]

    for title, desc in augs:
        pdf.set_x(18)
        pdf.set_font("Helvetica", "B", 8)
        pdf.set_text_color(*ACCENT)
        pdf.cell(55, 4.5, title)
        pdf.set_font("Helvetica", "", 8)
        pdf.set_text_color(*TEXT)
        pdf.cell(125, 4.5, desc)
        pdf.ln(4.5)

    # Final Verification Box
    pdf.ln(3)
    vy = pdf.get_y()
    pdf.fill(15, vy, 180, 11, (10, 30, 60))
    pdf.set_draw_color(*ACCENT)
    pdf.rect(15, vy, 180, 11, "D")
    pdf.set_xy(20, vy + 2.5)
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_text_color(*GREEN)
    pdf.cell(0, 6, "Verification: Data Preprocessing Pipeline fully compiled and verified under src/preprocess.py")

    pdf.output(OUT_PDF)
    print(f"[OK] Report generated: {OUT_PDF}")

if __name__ == "__main__":
    build_pdf()
