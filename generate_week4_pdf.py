"""
generate_week4_pdf.py
Generates a 3-page professional Week 4 Assignment PDF report.
All strings are plain ASCII for Windows/fpdf2 compatibility.
"""

import os, sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from fpdf import FPDF
from fpdf.enums import XPos, YPos

BASE    = os.path.dirname(os.path.abspath(__file__))
CHART   = os.path.join(BASE, "data", "week4_augmentation_report.png")
OUT_PDF = os.path.join(BASE, "data", "Week4_DataAugmentation_Report.pdf")

# Colour palette (RGB tuples)
DARK_BG  = (10,  14,  26)
CARD_BG  = (13,  31,  58)
ACCENT   = (56, 189, 248)
GREEN    = (0,  200, 140)
RED      = (232, 64,  64)
YELLOW   = (240, 192,  64)
ORANGE   = (255, 140,  66)
PURPLE   = (155,  48, 255)
WHITE    = (255, 255, 255)
MUTED    = (90, 110, 140)
TEXT     = (200, 215, 230)

CLASS_COLORS = [GREEN, YELLOW, ORANGE, RED, PURPLE]
CLASS_NAMES  = [
    "No DR (Grade 0)",
    "Mild NPDR (Grade 1)",
    "Moderate NPDR (Grade 2)",
    "Severe NPDR (Grade 3)",
    "Proliferative DR (Grade 4)",
]
BEFORE  = [1434, 300, 808, 154, 234]
AFTER   = [1434, 1434, 1434, 1434, 1434]
TARGET  = 1434
H_BEFORE = 0.8046
H_AFTER  = 1.0000


class PDF(FPDF):

    # ---- footer -------------------------------------------------
    def footer(self):
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(*MUTED)
        self.cell(0, 8,
            f"RetinaScan AI  |  Week 4: Data Augmentation  |  Page {self.page_no()}",
            align="C")

    # ---- helpers ------------------------------------------------
    def bg(self):
        self.set_fill_color(*DARK_BG)
        self.set_draw_color(*DARK_BG)
        self.rect(0, 0, self.w, self.h, "F")

    def fill(self, x, y, w, h, rgb):
        self.set_fill_color(*rgb)
        self.set_draw_color(*rgb)
        self.rect(x, y, w, h, "F")

    def rule(self, color=ACCENT):
        y = self.get_y()
        self.set_draw_color(*color)
        self.set_line_width(0.25)
        self.line(15, y, 195, y)
        self.set_line_width(0.2)

    def page_hdr(self, title):
        self.fill(0, 0, self.w, 16, CARD_BG)
        self.set_xy(15, 4)
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(*ACCENT)
        self.cell(0, 8, title)
        self.ln(13)

    def section(self, num, label):
        self.ln(4)
        y = self.get_y()
        self.fill(15, y, 3, 7, ACCENT)
        self.set_xy(20, y)
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(*ACCENT)
        self.cell(0, 7, f"{num}  {label}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.rule()
        self.ln(3)

    def body(self, txt, w=180):
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(*TEXT)
        self.set_x(15)
        self.multi_cell(w, 5, txt)

    def mini_bar(self, x, y, w, h, pct, color):
        self.fill(x, y, w, h, (20, 40, 70))
        self.fill(x, y, max(w * pct, 0.5), h, color)

    # ============================================================
    # PAGE 1 - COVER
    # ============================================================
    def page_cover(self):
        self.add_page()
        self.bg()

        pw = self.w

        # top gradient strip
        for i in range(50):
            t = i / 50
            r = int(ACCENT[0]*(1-t) + DARK_BG[0]*t)
            g = int(ACCENT[1]*(1-t) + DARK_BG[1]*t)
            b = int(ACCENT[2]*(1-t) + DARK_BG[2]*t)
            self.fill(0, i*0.4, pw, 0.42, (r, g, b))

        # big title letters
        self.set_xy(0, 22)
        self.set_font("Helvetica", "B", 52)
        self.set_text_color(*ACCENT)
        self.cell(pw, 22, "DR", align="C")

        self.set_xy(0, 48)
        self.set_font("Helvetica", "B", 20)
        self.set_text_color(*WHITE)
        self.cell(pw, 10, "Week 4 Assignment Report", align="C")

        self.set_xy(0, 61)
        self.set_font("Helvetica", "", 12)
        self.set_text_color(*ACCENT)
        self.cell(pw, 7, "Data Augmentation & Class Imbalance Balancing", align="C")

        # divider
        self.set_draw_color(*ACCENT)
        self.set_line_width(0.5)
        self.line(40, 72, pw-40, 72)
        self.set_line_width(0.2)

        # meta card
        self.fill(30, 78, pw-60, 54, CARD_BG)
        meta = [
            ("Subject",      "Deep Learning for Medical Imaging"),
            ("Module",       "Week 4 - Data Augmentation"),
            ("Dataset",      "APTOS 2019 Diabetic Retinopathy"),
            ("Model",        "EfficientNetB3 (Transfer Learning)"),
            ("Student",      "Pranav Prakashan  |  pranavprakashan2005"),
            ("Due Date",     "Monday, 2 November 2026"),
        ]
        y0 = 84
        for label, val in meta:
            self.set_xy(38, y0)
            self.set_font("Helvetica", "", 9)
            self.set_text_color(*MUTED)
            self.cell(52, 6, label + ":")
            self.set_font("Helvetica", "B", 9)
            self.set_text_color(*TEXT)
            self.cell(0, 6, val)
            y0 += 7.5

        # task box
        self.fill(30, 140, pw-60, 22, (20, 40, 80))
        self.set_draw_color(*ACCENT)
        self.set_line_width(0.4)
        self.rect(30, 140, pw-60, 22, "D")
        self.set_xy(35, 143)
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(*ACCENT)
        self.cell(0, 5, "Assignment Task:")
        self.set_xy(35, 149)
        self.set_font("Helvetica", "I", 9)
        self.set_text_color(*TEXT)
        self.cell(0, 5,
            "Class distribution entropy is 0.8. Perform data augmentation and balance the class imbalance.")

        # result badge
        self.fill(50, 170, pw-100, 16, (0, 50, 25))
        self.set_draw_color(*GREEN)
        self.set_line_width(0.4)
        self.rect(50, 170, pw-100, 16, "D")
        self.set_xy(0, 174)
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(*GREEN)
        self.cell(pw, 6, "COMPLETED  --  Entropy: 0.8046  ->  1.0000", align="C")

        # tags
        tags = ["EfficientNetB3", "Transfer Learning", "Grad-CAM",
                "APTOS 2019", "TensorFlow 2.15", "Shannon Entropy"]
        tx, ty = 25, 198
        for tag in tags:
            tw = self.get_string_width(tag) + 6
            if tx + tw > pw - 20:
                tx = 25; ty += 8
            self.fill(tx, ty, tw, 6, (20, 50, 90))
            self.set_xy(tx+1, ty)
            self.set_font("Helvetica", "", 7)
            self.set_text_color(*ACCENT)
            self.cell(tw-2, 6, tag)
            tx += tw + 4

    # ============================================================
    # PAGE 2 - ANALYSIS
    # ============================================================
    def page_analysis(self):
        self.add_page()
        self.bg()
        self.page_hdr("Week 4  |  Analysis & Results")

        # 1. Overview
        self.section("1.", "Assignment Overview")
        self.body(
            "Diabetic Retinopathy (DR) detection is a 5-class classification problem using the "
            "APTOS 2019 retinal fundus dataset. The original training set of 2,930 images suffers "
            "from severe class imbalance: Grade 0 (No DR) accounts for 48.9% of samples, while "
            "Grade 3 (Severe NPDR) has only 154 samples (5.3%). This imbalance causes the model to "
            "be biased towards the majority class. The normalized Shannon entropy of the original "
            "distribution measures 0.8046 (max = 1.0), confirming significant imbalance. "
            "This assignment applies targeted data augmentation to oversample all minority classes "
            "to match the majority class count, achieving a perfectly balanced entropy of 1.0000."
        )
        self.ln(3)

        # 2. Entropy
        self.section("2.", "Entropy Measurement - Shannon Entropy")
        self.body(
            "We use Normalized Shannon Entropy to quantify class balance. "
            "A value of 1.0 means perfectly balanced; values below 1.0 indicate imbalance."
        )
        self.ln(2)

        # formula box
        fy = self.get_y()
        self.fill(25, fy, 160, 22, CARD_BG)
        self.set_xy(30, fy+4)
        self.set_font("Courier", "B", 10)
        self.set_text_color(*ACCENT)
        self.cell(0, 5, "H_norm  =  H(p) / H_max")
        self.set_xy(30, fy+11)
        self.set_font("Courier", "", 9)
        self.set_text_color(*TEXT)
        self.cell(0, 5, "where  H(p) = -SUM[ p_i * log2(p_i) ]   and   H_max = log2(N_classes)")
        self.ln(28)

        # entropy cards
        cw = 84
        cy = self.get_y()
        for i, (lbl, H, color, note) in enumerate([
            ("BEFORE Augmentation", H_BEFORE, RED,   "Imbalanced  (H < 1.0)"),
            ("AFTER  Augmentation", H_AFTER,  GREEN, "Perfectly Balanced (H = 1.0)"),
        ]):
            cx = 15 + i*(cw+9)
            self.fill(cx, cy, cw, 28, CARD_BG)
            self.fill(cx, cy, cw, 3, color)
            self.set_xy(cx+4, cy+5)
            self.set_font("Helvetica", "", 8)
            self.set_text_color(*MUTED)
            self.cell(cw-8, 5, lbl)
            self.set_xy(cx+4, cy+11)
            self.set_font("Helvetica", "B", 19)
            self.set_text_color(*color)
            self.cell(cw-8, 10, f"H = {H:.4f}")
            self.set_xy(cx+4, cy+21)
            self.set_font("Helvetica", "I", 7.5)
            self.set_text_color(*MUTED)
            self.cell(cw-8, 5, note)

        # arrow
        self.set_xy(100, cy+10)
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(*ACCENT)
        self.cell(10, 6, ">>")
        self.ln(34)

        # 3. Class Distribution Table
        self.section("3.", "Class Distribution - Before vs After")

        col_w   = [62, 22, 22, 22, 38, 22]
        headers = ["Class", "Before", "After", "Added", "Progress", "Change"]
        x0      = 15

        # header
        self.fill(x0, self.get_y(), 180, 7, CARD_BG)
        self.set_xy(x0, self.get_y())
        for hdr, w in zip(headers, col_w):
            self.set_font("Helvetica", "B", 8)
            self.set_text_color(*ACCENT)
            self.cell(w, 7, hdr, align="C")
        self.ln(7)

        for i in range(5):
            before = BEFORE[i]
            after  = AFTER[i]
            added  = after - before
            pct    = (added/before*100) if before else 0
            row_bg = (12, 28, 55) if i % 2 == 0 else (15, 34, 65)
            yr     = self.get_y()
            self.fill(x0, yr, 180, 9, row_bg)

            # dot + name
            self.fill(x0+2, yr+3, 3, 3, CLASS_COLORS[i])
            self.set_xy(x0+7, yr+1)
            self.set_font("Helvetica", "", 8)
            self.set_text_color(*TEXT)
            self.cell(col_w[0]-7, 7, CLASS_NAMES[i])

            self.set_xy(x0+col_w[0], yr+1)
            self.set_text_color(*MUTED)
            self.cell(col_w[1], 7, str(before), align="C")

            self.set_xy(x0+col_w[0]+col_w[1], yr+1)
            self.set_text_color(*GREEN)
            self.cell(col_w[2], 7, str(after), align="C")

            self.set_xy(x0+col_w[0]+col_w[1]+col_w[2], yr+1)
            self.set_text_color(*ACCENT if added > 0 else MUTED)
            self.cell(col_w[3], 7, f"+{added}" if added else "--", align="C")

            bx = x0+col_w[0]+col_w[1]+col_w[2]+col_w[3]+2
            self.mini_bar(bx, yr+3, 34, 3, after/TARGET, CLASS_COLORS[i])

            self.set_xy(x0+col_w[0]+col_w[1]+col_w[2]+col_w[3]+col_w[4], yr+1)
            self.set_font("Helvetica", "B", 8)
            self.set_text_color(*GREEN if added > 0 else MUTED)
            self.cell(col_w[5], 7, f"+{pct:.0f}%" if added > 0 else "0%", align="C")
            self.ln(9)

        # totals
        yt = self.get_y()
        self.fill(x0, yt, 180, 8, (20, 50, 90))
        self.set_xy(x0+2, yt+1)
        self.set_font("Helvetica", "B", 8)
        self.set_text_color(*WHITE)
        self.cell(col_w[0]-2, 6, "TOTAL")
        self.set_xy(x0+col_w[0], yt+1); self.set_text_color(*MUTED)
        self.cell(col_w[1], 6, str(sum(BEFORE)), align="C")
        self.set_xy(x0+col_w[0]+col_w[1], yt+1); self.set_text_color(*GREEN)
        self.cell(col_w[2], 6, str(sum(AFTER)), align="C")
        self.set_xy(x0+col_w[0]+col_w[1]+col_w[2], yt+1); self.set_text_color(*ACCENT)
        self.cell(col_w[3], 6, f"+{sum(AFTER)-sum(BEFORE)}", align="C")
        self.ln(12)

        # 4. Augmentation techniques
        self.section("4.", "Augmentation Techniques Applied")

        techs = [
            ("Random Rotation",   "0 to 360 deg",
             "Retinal images are rotationally symmetric - any angle is clinically valid."),
            ("Horizontal Flip",   "p = 0.5",
             "Mirrors image left-right; doubles effective variety."),
            ("Vertical Flip",     "p = 0.5",
             "Mirrors image top-bottom; valid as fundus has no fixed orientation."),
            ("Brightness Jitter", "+/- 25%",
             "Simulates different camera exposure and lighting conditions."),
            ("Random Zoom",       "+/- 10%",
             "Crop and resize to simulate varying camera distance."),
            ("Translation Shift", "+/- 5% X/Y",
             "Slight shifts to simulate off-center fundus captures."),
        ]
        for i, (name, param, reason) in enumerate(techs):
            ty = self.get_y()
            self.fill(15, ty, 180, 12, CARD_BG)
            # number badge
            self.fill(17, ty+2, 8, 8, ACCENT)
            self.set_xy(17, ty+3)
            self.set_font("Helvetica", "B", 7)
            self.set_text_color(*DARK_BG)
            self.cell(8, 6, str(i+1), align="C")
            # name
            self.set_xy(28, ty+2)
            self.set_font("Helvetica", "B", 8.5)
            self.set_text_color(*WHITE)
            self.cell(52, 5, name)
            # param
            pw_b = self.get_string_width(param) + 5
            bx   = 28 + 54
            self.fill(bx, ty+2, pw_b, 5, (20, 50, 90))
            self.set_xy(bx+1, ty+2)
            self.set_font("Courier", "B", 7)
            self.set_text_color(*ACCENT)
            self.cell(pw_b-2, 5, param)
            # reason
            self.set_xy(28, ty+8)
            self.set_font("Helvetica", "", 7.5)
            self.set_text_color(*MUTED)
            self.cell(165, 4, reason)
            self.ln(14)

    # ============================================================
    # PAGE 3 - CHART + CONCLUSION
    # ============================================================
    def page_chart(self):
        self.add_page()
        self.bg()
        self.page_hdr("Week 4  |  Visual Report & Conclusion")

        # 5. Chart
        self.section("5.", "Visual Analysis Chart")
        if os.path.exists(CHART):
            self.image(CHART, x=12, y=self.get_y(), w=186)
            self.ln(108)
        else:
            self.set_text_color(*RED)
            self.set_font("Helvetica", "", 9)
            self.cell(0, 8, "Chart not found - run week4_augmentation.py first")
            self.ln(12)

        # 6. Conclusion
        self.section("6.", "Conclusion & Findings")
        self.body(
            "The Week 4 assignment successfully demonstrated the impact of data augmentation "
            "on class balance for the APTOS 2019 Diabetic Retinopathy dataset. The original "
            "dataset of 2,930 images exhibited a normalized Shannon entropy of H = 0.8046, "
            "confirming significant class imbalance across the 5 DR severity grades.\n\n"
            "By applying six targeted augmentation techniques (rotation, flipping, brightness "
            "jitter, zoom, and translation), all four minority classes were oversampled to match "
            "the majority class count of 1,434 samples. This resulted in a balanced training "
            "dataset of 7,170 images with a normalized Shannon entropy of H = 1.0000 -- "
            "the theoretical maximum, indicating perfect balance.\n\n"
            "This balanced dataset is expected to significantly reduce model bias toward the "
            "majority No DR class and improve recall for high-severity grades "
            "(Severe NPDR and Proliferative DR), which are the most clinically important "
            "cases requiring early intervention."
        )
        self.ln(4)

        # Key result cards
        results = [
            ("Entropy BEFORE",  f"{H_BEFORE:.4f}", RED,    "Imbalanced"),
            ("Entropy AFTER",   f"{H_AFTER:.4f}",  GREEN,  "Perfectly Balanced"),
            ("Images Added",    "+4,240",           ACCENT, "Augmented Samples"),
            ("Total Dataset",   "7,170",            YELLOW, "Training Images"),
        ]
        bw = 42
        bx = 15
        by = self.get_y()
        for label, val, color, sub in results:
            self.fill(bx, by, bw, 20, CARD_BG)
            self.fill(bx, by, bw, 2, color)
            self.set_xy(bx+2, by+3)
            self.set_font("Helvetica", "", 7)
            self.set_text_color(*MUTED)
            self.cell(bw-4, 4, label)
            self.set_xy(bx+2, by+8)
            self.set_font("Helvetica", "B", 12)
            self.set_text_color(*color)
            self.cell(bw-4, 7, val)
            self.set_xy(bx+2, by+16)
            self.set_font("Helvetica", "I", 7)
            self.set_text_color(*MUTED)
            self.cell(bw-4, 4, sub)
            bx += bw + 4

        self.ln(28)

        # Output files note
        ny = self.get_y()
        self.fill(15, ny, 180, 14, (10, 30, 60))
        self.set_draw_color(*ACCENT)
        self.set_line_width(0.3)
        self.rect(15, ny, 180, 14, "D")
        self.set_xy(20, ny+3)
        self.set_font("Helvetica", "B", 8.5)
        self.set_text_color(*ACCENT)
        self.cell(0, 4, "Output Files Generated:")
        self.set_xy(20, ny+9)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*TEXT)
        self.cell(0, 4,
            "week4_augmentation.py   |   data/augmented_train.csv   |   "
            "data/augmented/ (4,240 images)   |   data/week4_augmentation_report.png")


# ================================================================
def main():
    print("[INFO] Building Week 4 PDF report...")
    pdf = PDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.page_cover()
    pdf.page_analysis()
    pdf.page_chart()
    pdf.output(OUT_PDF)
    print(f"[OK] PDF saved -> {OUT_PDF}")


if __name__ == "__main__":
    main()
