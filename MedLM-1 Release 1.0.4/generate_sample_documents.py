#!/usr/bin/env python3
"""
generate_sample_documents.py - Generates realistic sample lab reports and prescription images
for testing multimodal OCR and upload in MedLM-1 Release 1.0.4.
"""

import os
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_files")
os.makedirs(OUT_DIR, exist_ok=True)

def create_lab_report_cmp():
    img = Image.new("RGB", (1000, 1300), color="#ffffff")
    draw = ImageDraw.Draw(img)

    # Header Box
    draw.rectangle([(30, 30), (970, 140)], fill="#f8fafc", outline="#2563eb", width=2)
    draw.text((50, 45), "METROPOLITAN CLINICAL LABORATORY & PATHOLOGY", fill="#1e3a8a")
    draw.text((50, 70), "Accredited Clinical Reference Laboratory · ISO 15189 Certified", fill="#64748b")
    draw.text((50, 95), "Patient: John Doe | Age/Sex: 58M | ID: P-849201 | Sample: Serum/Plasma", fill="#0f172a")

    # Panel Title
    draw.rectangle([(30, 160), (970, 200)], fill="#1e3a8a")
    draw.text((50, 172), "COMPREHENSIVE METABOLIC PANEL (CMP) & RENAL PROFILE", fill="#ffffff")

    # Table Header
    draw.rectangle([(30, 210), (970, 245)], fill="#e2e8f0")
    draw.text((50, 222), "ANALYTE NAME", fill="#0f172a")
    draw.text((380, 222), "VALUE", fill="#0f172a")
    draw.text((490, 222), "UNITS", fill="#0f172a")
    draw.text((610, 222), "REF RANGE", fill="#0f172a")
    draw.text((790, 222), "STATUS", fill="#0f172a")

    rows = [
        ("Fasting Blood Glucose", "184", "mg/dL", "70 - 99", "HIGH [ALERT]", "#dc2626"),
        ("Hemoglobin A1c (HbA1c)", "9.2", "%", "4.0 - 5.6", "CRITICAL HIGH", "#dc2626"),
        ("Serum Creatinine", "1.65", "mg/dL", "0.7 - 1.3", "HIGH", "#dc2626"),
        ("Blood Urea Nitrogen (BUN)", "34", "mg/dL", "7 - 20", "HIGH", "#dc2626"),
        ("Estimated GFR (CKD-EPI)", "46", "mL/min", "> 90", "LOW (Stage G3a)", "#d97706"),
        ("Serum Potassium (K+)", "5.2", "mEq/L", "3.5 - 5.0", "ELEVATED", "#d97706"),
        ("Serum Sodium (Na+)", "138", "mEq/L", "135 - 145", "NORMAL", "#059669"),
        ("Serum Chloride (Cl-)", "102", "mEq/L", "96 - 106", "NORMAL", "#059669"),
        ("Total Calcium", "9.4", "mg/dL", "8.5 - 10.5", "NORMAL", "#059669"),
        ("Total Protein", "7.1", "g/dL", "6.0 - 8.3", "NORMAL", "#059669"),
        ("Serum Albumin", "3.8", "g/dL", "3.5 - 5.2", "NORMAL", "#059669"),
        ("Total Bilirubin", "0.8", "mg/dL", "0.2 - 1.2", "NORMAL", "#059669"),
        ("ALT (SGPT)", "38", "U/L", "7 - 56", "NORMAL", "#059669"),
        ("AST (SGOT)", "32", "U/L", "10 - 40", "NORMAL", "#059669"),
        ("Urine Albumin/Creatinine", "240", "mg/g", "< 30", "MICROALBUMINURIA", "#dc2626")
    ]

    y = 260
    for test, val, unit, ref, status, status_col in rows:
        draw.line([(30, y + 25), (970, y + 25)], fill="#f1f5f9", width=1)
        draw.text((50, y + 5), test, fill="#0f172a")
        draw.text((380, y + 5), val, fill="#0f172a")
        draw.text((490, y + 5), unit, fill="#64748b")
        draw.text((610, y + 5), ref, fill="#64748b")
        draw.text((790, y + 5), status, fill=status_col)
        y += 35

    # Footer Notes
    draw.rectangle([(30, 850), (970, 960)], fill="#f8fafc", outline="#cbd5e1", width=1)
    draw.text((50, 865), "PATHOLOGIST CLINICAL INTERPRETATION & NOTES:", fill="#1e3a8a")
    draw.text((50, 890), "1. Fasting hyperglycemia with HbA1c 9.2% indicates severely uncontrolled diabetic metabolism.", fill="#0f172a")
    draw.text((50, 912), "2. Reduced eGFR (46 mL/min/1.73m2) with microalbuminuria confirms Chronic Kidney Disease Stage G3a.", fill="#0f172a")
    draw.text((50, 934), "3. Attending physician review recommended for renal dosing adjustments.", fill="#0f172a")

    out_file = os.path.join(OUT_DIR, "sample_lab_report_cmp.png")
    img.save(out_file, dpi=(300, 300))
    print("Created:", out_file)

def create_prescription_rx():
    img = Image.new("RGB", (1000, 1200), color="#ffffff")
    draw = ImageDraw.Draw(img)

    # Doctor Header
    draw.rectangle([(30, 30), (970, 160)], fill="#f0fdf4", outline="#16a34a", width=2)
    draw.text((50, 45), "DR. ELIZABETH VANCE, MD, FACP", fill="#15803d")
    draw.text((50, 70), "Internal Medicine & Clinical Pharmacology · Metro Medical Centre", fill="#475569")
    draw.text((50, 95), "Medical License: MED-NY-84920 · DEA: BV-9482012", fill="#475569")
    draw.text((50, 120), "Date: 2026-11-16 | Patient: Robert Jenkins (Age: 62M) | Rx#: RX-994102", fill="#0f172a")

    # Big Rx Symbol
    draw.text((50, 180), "℞", fill="#1e3a8a")

    # Prescriptions Box
    draw.rectangle([(30, 240), (970, 780)], fill="#ffffff", outline="#cbd5e1", width=2)

    rx_items = [
        ("1. Metformin Hydrochloride", "1000 mg", "Take 1 tablet by mouth TWICE daily (BID) with meals", "Quantity: 60 Tabs · Refills: 2"),
        ("2. Lisinopril", "20 mg", "Take 1 tablet by mouth ONCE daily (QD) in the morning", "Quantity: 30 Tabs · Refills: 3"),
        ("3. Atorvastatin Calcium", "40 mg", "Take 1 tablet by mouth ONCE daily (QD) at bedtime", "Quantity: 30 Tabs · Refills: 3"),
        ("4. Spironolactone", "25 mg", "Take 1 tablet by mouth ONCE daily (QD) for blood pressure control", "Quantity: 30 Tabs · Refills: 1"),
        ("5. Empagliflozin (Jardiance)", "10 mg", "Take 1 tablet by mouth ONCE daily (QD) in the morning", "Quantity: 30 Tabs · Refills: 2")
    ]

    y = 260
    for drug, dose, sig, details in rx_items:
        draw.text((60, y), drug + " " + dose, fill="#0f172a")
        draw.text((80, y + 25), "Sig: " + sig, fill="#1e40af")
        draw.text((80, y + 50), "Dispense: " + details, fill="#64748b")
        draw.line([(60, y + 80), (940, y + 80)], fill="#f1f5f9", width=1)
        y += 100

    # Physician Signature Block
    draw.rectangle([(30, 810), (970, 960)], fill="#f8fafc", outline="#cbd5e1", width=1)
    draw.text((50, 830), "Clinical Indications: Type 2 Diabetes Mellitus, Stage 2 Hypertension, Dyslipidemia", fill="#0f172a")
    draw.text((50, 860), "Physician Instructions: Check basic metabolic panel (BMP) and potassium in 2 weeks.", fill="#b91c1c")
    draw.text((50, 910), "Physician Signature: [Electronically Signed: Dr. Elizabeth Vance, MD]", fill="#1e3a8a")

    out_file = os.path.join(OUT_DIR, "sample_prescription_rx.png")
    img.save(out_file, dpi=(300, 300))
    print("Created:", out_file)

if __name__ == '__main__':
    create_lab_report_cmp()
    create_prescription_rx()
