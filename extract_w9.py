# import dependencies:
"""
W9 extraction pipeline for one-time/backfill processing.

High-level flow:
1. Attempt structured extraction from PDF text layer (`pdftotext`).
2. When needed, render page image and run OCR on key regions.
3. Choose best rotation (0/90/180/270) using OCR confidence on header/name areas.
4. Extract and clean normalized fields used for downstream matching.
5. Emit extraction confidence metadata (`name_conf`, `tin_conf`) and source usage.
"""

import re
import subprocess
from pathlib import Path
import pandas as pd
import pytesseract
from pdf2image import convert_from_path
from PIL import ImageEnhance, ImageFilter, ImageOps

# Config Constants:
BASE_DIR = Path(__file__).resolve().parent
W9_DIR = BASE_DIR / "w9"
OUT_CSV = BASE_DIR / "extracted_w9_data.csv"

# define the output columns for the extracted csv
OUTPUT_COLUMNS = [
    "filename",
    "Name",
    "name_conf",
    "DBA",
    "w9_type",
    "address_line1",
    "address_line2",
    "city",
    "state",
    "zip",
    "TIN_type",
    "TIN",
    "tin_conf",
    "source_used",
    "rotation_deg",
]

# (left, top, right, bottom) in image-ratio coordinates for OCR fallback.
REGIONS = {
    "header": (0.03, 0.02, 0.98, 0.13),
    "name": (0.04, 0.09, 0.96, 0.24),
    "dba": (0.04, 0.12, 0.96, 0.30),
    "w9_type": (0.04, 0.19, 0.96, 0.36),
    "address_line1": (0.04, 0.30, 0.78, 0.45),
    "address_line2": (0.04, 0.32, 0.78, 0.49),
    "city_state_zip": (0.04, 0.32, 0.78, 0.50),
    "tin": (0.56, 0.38, 0.99, 0.66),
}

# Set OCR PSM (Page Segmentation Mode) for each region based on expected content structure.
REGION_PSM = {key: 4 for key in REGIONS}
REGION_PSM["header"] = 6

#regex patterns and char sets for EIN and SSN extraction
TIN_CHAR = r"[0-9OIlSB]"
EIN_REGEX = re.compile(rf"\b({TIN_CHAR}{{2}})\D*({TIN_CHAR}{{7}})\b")
SSN_REGEX = re.compile(rf"\b({TIN_CHAR}{{3}})\D*({TIN_CHAR}{{2}})\D*({TIN_CHAR}{{4}})\b")
OCR_DIGIT_FIX = str.maketrans({"O": "0", "I": "1", "l": "1", "S": "5", "B": "8"})
LLC_CODE_REGEX = re.compile(
    r"\b([CSP])\s+LLC,\s+unless\s+it\s+is\s+a\s+disregarded\s+entity", flags=re.IGNORECASE
)

# Common terms and patterns that often appear in W9 forms but do not contain the desired data.
NOISE_TERMS = (
    "go to www",
    "before you begin",
    "entry is required",
    "check the appropriate",
    "only one of the following",
    "see instructions",
    "see specific instructions",
    "requester",
    "taxpayer identification number",
    "part i",
    "part ii",
    "internal revenue",
    "department of the treasury",
    "name on line 2",
    "if on line 3a",
    "this box if you have any",
    "list account number",
    "print or type",
)

NAME_NOISE_TERMS = (
    "name of entity",
    "business name",
    "requester",
    "print or type",
    "taxpayer identification",
    "part i",
    "part ii",
    "signature",
)

VALID_US_STATES = {
    "AL",
    "AK",
    "AZ",
    "AR",
    "CA",
    "CO",
    "CT",
    "DE",
    "FL",
    "GA",
    "HI",
    "ID",
    "IL",
    "IN",
    "IA",
    "KS",
    "KY",
    "LA",
    "ME",
    "MD",
    "MA",
    "MI",
    "MN",
    "MS",
    "MO",
    "MT",
    "NE",
    "NV",
    "NH",
    "NJ",
    "NM",
    "NY",
    "NC",
    "ND",
    "OH",
    "OK",
    "OR",
    "PA",
    "RI",
    "SC",
    "SD",
    "TN",
    "TX",
    "UT",
    "VT",
    "VA",
    "WA",
    "WV",
    "WI",
    "WY",
    "DC",
}

ORIENTATION_DEGREES = (0, 90, 180, 270)


#
def empty_row(filename=""):
    row = {column: "" for column in OUTPUT_COLUMNS}
    row["filename"] = filename
    return row

# Convert the first page of the PDF to an image for OCR processing.
def convert_pdf_to_image(pdf_path: Path):
    """Render first PDF page as image for OCR-based extraction."""
    images = convert_from_path(str(pdf_path), dpi=300, first_page=1, last_page=1)
    return images[0] if images else None

# Extract text from the PDF using pdftotext.
def extract_pdf_text(pdf_path: Path):
    """Extract first-page text using pdftotext; return empty string on failure."""
    try:
        completed = subprocess.run(
            ["pdftotext", "-f", "1", "-l", "1", "-layout", str(pdf_path), "-"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
        )
        return completed.stdout or ""
    except (FileNotFoundError, subprocess.CalledProcessError):
        return ""

# Preprocess the image to enhance OCR accuracy by converting to grayscale, increasing contrast, and applying a median filter.
def preprocess_image(image):
    img = ImageOps.grayscale(image)
    img = ImageOps.autocontrast(img)
    img = ImageEnhance.Contrast(img).enhance(1.7)
    img = img.filter(ImageFilter.MedianFilter(size=3))
    return img

# Crop a specific region from the image based on the provided box coordinates.
def crop_region(image, box):
    left, top, right, bottom = box
    width, height = image.size
    return image.crop(
        (int(width * left), int(height * top), int(width * right), int(height * bottom))
    )

# Perform OCR on a specific region of the image using Tesseract with the given PSM and any extra configuration.
def ocr_region(image, box, psm, extra_config=""):
    region = crop_region(image, box)
    preprocessed = preprocess_image(region)
    config = f"--oem 3 --psm {psm} {extra_config}".strip()
    return pytesseract.image_to_string(preprocessed, config=config)


def calculate_ocr_confidence(image, psm, extra_config=""):
    """Return average OCR confidence for recognized tokens in a region."""
    config = f"--oem 3 --psm {psm} {extra_config}".strip()
    data = pytesseract.image_to_data(
        image,
        config=config,
        output_type=pytesseract.Output.DICT,
    )
    confidences = []
    for raw_conf in data.get("conf", []):
        try:
            conf = float(raw_conf)
        except (TypeError, ValueError):
            continue
        if conf >= 0:
            confidences.append(conf)
    if not confidences:
        return 0.0
    return sum(confidences) / len(confidences)


def ocr_region_with_confidence(image, box, psm, extra_config=""):
    region = crop_region(image, box)
    preprocessed = preprocess_image(region)
    config = f"--oem 3 --psm {psm} {extra_config}".strip()
    text = pytesseract.image_to_string(preprocessed, config=config)
    confidence = calculate_ocr_confidence(preprocessed, psm=psm, extra_config=extra_config)
    return text, confidence


def format_confidence(value):
    if value is None:
        return ""
    rounded = round(float(value), 2)
    text = f"{rounded:.2f}"
    return text.rstrip("0").rstrip(".")


def rotate_image(image, degrees):
    if degrees % 360 == 0:
        return image
    return image.rotate(degrees, expand=True)


def pick_best_orientation(image):
    """Try common right-angle rotations and keep the orientation with best OCR confidence."""
    best_image = image
    best_degrees = 0
    best_conf = -1.0

    for degrees in ORIENTATION_DEGREES:
        candidate = rotate_image(image, degrees)
        _, header_conf = ocr_region_with_confidence(
            candidate, REGIONS["header"], REGION_PSM["header"]
        )
        _, name_conf = ocr_region_with_confidence(candidate, REGIONS["name"], REGION_PSM["name"])
        confidence = max(header_conf, name_conf)
        if confidence > best_conf:
            best_conf = confidence
            best_degrees = degrees
            best_image = candidate

    return best_image, best_degrees, best_conf

# Normalize whitespace in the text by replacing multiple spaces with a single space and trimming leading/trailing whitespace.
def normalize_whitespace(text):
    return re.sub(r"\s+", " ", text or "").strip()

# Clean a line of text by normalizing whitespace, removing leading non-alphanumeric characters, and stripping common punctuation.
def clean_value_line(line):
    line = normalize_whitespace(line)
    line = re.sub(r"^[^A-Za-z0-9]+", "", line)
    line = normalize_whitespace(line)
    return line.strip(" .,:;|-_")

# Split the input text into lines, clean each line, and return a list of non-empty cleaned lines.
def split_clean_lines(text):
    lines = []
    for raw in (text or "").splitlines():
        cleaned = clean_value_line(raw)
        if cleaned:
            lines.append(cleaned)
    return lines

# Split the input text into lines and normalize whitespace for each line, returning a list of cleaned lines.
def split_pdf_lines(text):
    return [normalize_whitespace(line) for line in (text or "").splitlines()]

# Check if any of the provided regex patterns match the given text, ignoring case.
def matches_any(patterns, text):
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)

# Determine if a line of text is likely to be noise (non-data) based on its content and length.
def is_noise_line(line):
    lowered = line.lower()
    if len(line) < 2:
        return True
    if any(term in lowered for term in NOISE_TERMS):
        return True
    if re.match(r"^\d+[ab]?\b$", lowered):
        return True
    return False

# Extract the first non-noise line of text that appears after a line matching any of the start patterns and before any line matching the stop patterns.
def extract_line_after_label(text, start_patterns, stop_patterns):
    lines = split_clean_lines(text)
    start_idx = -1
    for idx, line in enumerate(lines):
        if matches_any(start_patterns, line):
            start_idx = idx
            break
    if start_idx < 0:
        return ""

    for line in lines[start_idx + 1 :]:
        if matches_any(stop_patterns, line):
            break
        if not is_noise_line(line):
            return line
    return ""

# Extract up to max_lines of non-noise text that appear after a line matching any of the start patterns and before any line matching the stop patterns.
def extract_lines_between_labels(text, start_patterns, stop_patterns, max_lines=2):
    lines = split_clean_lines(text)
    start_idx = -1
    for idx, line in enumerate(lines):
        if matches_any(start_patterns, line):
            start_idx = idx
            break
    if start_idx < 0:
        return []

    values = []
    for line in lines[start_idx + 1 :]:
        if matches_any(stop_patterns, line):
            break
        if is_noise_line(line):
            continue
        values.append(line)
        if len(values) >= max_lines:
            break
    return values

# Extract the first non-noise line of text that appears after a line matching any of the start patterns and before any line matching the stop patterns, specifically for PDF lines where formatting may be inconsistent.
def extract_pdf_line_after_label(lines, start_patterns, stop_patterns):
    start_idx = -1
    for idx, line in enumerate(lines):
        if matches_any(start_patterns, line):
            start_idx = idx
            break
    if start_idx < 0:
        return ""

    for line in lines[start_idx + 1 :]:
        if matches_any(stop_patterns, line):
            break
        cleaned = clean_value_line(line)
        if not cleaned:
            continue
        if is_noise_line(cleaned):
            continue
        if re.match(r"^\d+[ab]?\b", cleaned.lower()):
            continue
        return cleaned
    return ""

# Normalize OCR-extracted text by replacing commonly misrecognized characters with their intended digits and ensuring the result is a valid digit string.
def normalize_ocr_digits(value):
    digits = (value or "").translate(OCR_DIGIT_FIX)
    return digits if digits.isdigit() else ""

# Extract city, state, and ZIP code from a line of text that is expected to contain this information, using regex to identify the components and normalizing OCR errors in the ZIP code.
def extract_city_state_zip(city_line):
    cleaned = re.sub(r"[^A-Za-z0-9, .'-]", "", city_line or "")
    cleaned = normalize_whitespace(cleaned)
    match = re.search(
        r"(.+?)[,\s]+([A-Za-z]{2})\s+([0-9OIlSB\-]{5,10})\b",
        cleaned,
        flags=re.IGNORECASE,
    )
    if not match:
        return "", "", ""

    city = clean_value_line(match.group(1))
    state = clean_value_line(match.group(2)).upper()
    zip_raw = clean_value_line(match.group(3))
    zip_digits = normalize_ocr_digits(zip_raw.replace("-", ""))

    if len(zip_digits) == 9:
        zip_code = f"{zip_digits[:5]}-{zip_digits[5:]}"
    elif len(zip_digits) >= 5:
        zip_code = zip_digits[:5]
    else:
        zip_code = ""
    return city, state, zip_code


def normalize_state(value):
    state = re.sub(r"[^A-Za-z]", "", str(value or "")).upper()
    return state if state in VALID_US_STATES else ""


def normalize_zip(value):
    zip_text = str(value or "").strip()
    digits = normalize_ocr_digits(re.sub(r"[^0-9OIlSB]", "", zip_text))
    if len(digits) == 9:
        return f"{digits[:5]}-{digits[5:]}"
    if len(digits) >= 5:
        return digits[:5]
    return ""


def is_bad_name(value):
    name = normalize_whitespace(value)
    if not name:
        return True

    normalized = re.sub(r"[^a-z0-9 ]+", " ", name.lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if len(normalized) < 3:
        return True

    alpha_only = re.sub(r"[^A-Za-z]", "", name)
    if len(alpha_only) < 3:
        return True

    if any(term in normalized for term in NAME_NOISE_TERMS):
        return True

    if re.fullmatch(r"[0-9 ]+", normalized):
        return True

    if len(normalized.split()) == 1 and len(normalized) <= 2:
        return True

    return False


def clean_name(value):
    cleaned = clean_value_line(value)
    if is_bad_name(cleaned):
        return ""
    return cleaned


def finalize_row_values(row):
    """Apply cleaning/validation before writing extraction results."""
    row["Name"] = clean_name(row.get("Name", ""))
    row["DBA"] = clean_value_line(row.get("DBA", ""))
    row["address_line1"] = clean_value_line(row.get("address_line1", ""))
    row["address_line2"] = clean_value_line(row.get("address_line2", ""))
    row["city"] = clean_value_line(row.get("city", ""))
    row["state"] = normalize_state(row.get("state", ""))
    row["zip"] = normalize_zip(row.get("zip", ""))

    if row["address_line2"] and row["address_line1"] == row["address_line2"]:
        row["address_line2"] = ""

    if not row["Name"]:
        row["name_conf"] = row.get("name_conf", "") or "0"
    if not row["TIN"]:
        row["tin_conf"] = row.get("tin_conf", "") or "0"

    return row

# Extract address lines, city, state, and ZIP code from the PDF lines by identifying the relevant section and parsing the content while handling various formatting inconsistencies.
def extract_address_city_from_pdf_lines(lines):
    start_idx = -1
    for idx, line in enumerate(lines):
        if re.search(
            r"^5\s+Address \(number, street, and apt\. or suite no\.", line, flags=re.IGNORECASE
        ):
            start_idx = idx
            break
    if start_idx < 0:
        return "", "", "", "", ""

    end_idx = min(len(lines), start_idx + 25)
    for idx in range(start_idx + 1, min(len(lines), start_idx + 25)):
        if re.search(r"^7\s+List account number", lines[idx], flags=re.IGNORECASE):
            end_idx = idx
            break
        if re.search(r"^Part I\b", lines[idx], flags=re.IGNORECASE):
            end_idx = idx
            break

    block = lines[start_idx + 1 : end_idx]
    address_line1 = ""
    address_line2 = ""
    city_line = ""
    pending_city_value = False

    for raw in block:
        line = normalize_whitespace(raw)
        lowered = line.lower()
        if not line:
            continue
        if "requester" in lowered:
            continue

        # Some forms render line 6 as: "6 Suite 123 and ZIP code".
        line6_with_addr2 = re.match(
            r"^6\s+(.+?)\s*and\s+zip\s+code\b", line, flags=re.IGNORECASE
        )
        if line6_with_addr2:
            candidate = clean_value_line(line6_with_addr2.group(1))
            if candidate and "city" not in candidate.lower():
                address_line2 = candidate
            pending_city_value = True
            continue

        if re.match(r"^6\s+city,\s*state", line, flags=re.IGNORECASE):
            pending_city_value = True
            tail = re.sub(
                r"^6\s+city,\s*state,?\s*(?:and\s*zip\s*code)?\s*",
                "",
                line,
                flags=re.IGNORECASE,
            )
            if tail and not re.match(r"^[A-Za-z]+,\s*state,?$", tail, flags=re.IGNORECASE):
                city_line = clean_value_line(tail)
                pending_city_value = False
            continue

        if pending_city_value and re.match(r"^city,\s*state,?$", line, flags=re.IGNORECASE):
            continue

        if pending_city_value and not city_line:
            city_line = clean_value_line(line)
            pending_city_value = False
            continue

        if not address_line1 and not re.match(r"^6\b", lowered):
            address_line1 = clean_value_line(line)
            continue

        if address_line1 and not address_line2 and not re.match(r"^6\b", lowered):
            if not re.search(r"city,\s*state", lowered):
                address_line2 = clean_value_line(line)
                continue

        if not city_line and re.search(r"[A-Za-z].+,\s*[A-Z]{2}\s+[0-9]{5}", line):
            city_line = clean_value_line(line)

    city, state, zip_code = extract_city_state_zip(city_line)
    if address_line2 and address_line1 == address_line2:
        address_line2 = ""
    return address_line1, address_line2, city, state, zip_code

# Extract the Taxpayer Identification Number (TIN) from the PDF text by locating the relevant section and applying regex patterns to identify and format the TIN
def extract_tin_from_pdf_text(pdf_text):
    match = re.search(
        r"Part I\s+Taxpayer Identification Number \(TIN\)(.*?)(?:Part II\s+Certification|$)",
        pdf_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return "", ""

    tin_block = match.group(1)
    if "applied for" in tin_block.lower():
        return "", "Applied For"

    lines = [normalize_whitespace(line) for line in tin_block.splitlines() if line.strip()]
    social_idx = next(
        (idx for idx, line in enumerate(lines) if "social security number" in line.lower()), -1
    )
    employer_idx = next(
        (idx for idx, line in enumerate(lines) if "employer identification number" in line.lower()),
        10**6,
    )

    candidate_idx = -1
    candidate_digits = ""
    for idx, line in enumerate(lines):
        digits = re.sub(r"\D", "", line)
        if len(digits) == 9:
            candidate_idx = idx
            candidate_digits = digits
            break

    if not candidate_digits:
        return "", ""

    tin_type = "EIN" if candidate_idx > employer_idx else "SSN"
    if social_idx >= 0 and candidate_idx < social_idx:
        tin_type = "EIN"

    if tin_type == "EIN":
        return "EIN", f"{candidate_digits[:2]}-{candidate_digits[2:]}"
    return "SSN", f"{candidate_digits[:3]}-{candidate_digits[3:5]}-{candidate_digits[5:]}"

# Determine the W9 type based on the provided type text, PDF content, TIN type, and name, using regex patterns and heuristics to classify the entity type.
def extract_w9_type(type_text, pdf_text="", tin_type="", name=""):
    lowered = normalize_whitespace(type_text).lower()

    if re.search(r"\by[a-z0-9]{0,2}\s+individual/sole", lowered):
        return "Individual/sole proprietor"
    if re.search(r"\bcc\s+\w*(?:poration|porati\w*)", lowered):
        return "C corporation"
    if re.search(r"\bss\s+\w*(?:poration|porati\w*)", lowered):
        return "S corporation"
    if re.search(r"partnership\s+v\w*/es", lowered):
        return "Partnership"
    if LLC_CODE_REGEX.search(pdf_text or ""):
        return "LLC"
    if tin_type == "SSN":
        return "Individual/sole proprietor"

    if re.search(r"[xv✓✔y]\s*other\s*\(see instructions\)", lowered):
        return "Other"

    if tin_type == "EIN":
        name_lower = (name or "").lower()
        if re.search(r"\btrust\b|\bestate\b", name_lower):
            return "Trust/estate"
        if re.search(r"\b(inc|corp|corporation|ltd|plc|group|company|co)\b", name_lower):
            return "Other"
        # Keep EIN rows classified instead of blank for downstream matching.
        return "Other"

    return ""

# Extract the TIN type and value from the provided text by applying regex patterns for SSN and EIN, normalizing OCR errors, and using heuristics to determine the most likely TIN type based on context.
def extract_tin(tin_text):
    text = (tin_text or "").replace("−", "-").replace("–", "-").replace("—", "-")
    lowered = text.lower()
    if "applied for" in lowered:
        return "", "Applied For"

    match = SSN_REGEX.search(text)
    if match:
        a = normalize_ocr_digits(match.group(1))
        b = normalize_ocr_digits(match.group(2))
        c = normalize_ocr_digits(match.group(3))
        if a and b and c:
            return "SSN", f"{a}-{b}-{c}"

    match = EIN_REGEX.search(text)
    if match:
        a = normalize_ocr_digits(match.group(1))
        b = normalize_ocr_digits(match.group(2))
        if a and b:
            return "EIN", f"{a}-{b}"

    candidates = []
    for line in text.splitlines():
        raw = re.sub(r"[^0-9OIlSB]", "", line)
        digits = normalize_ocr_digits(raw)
        if len(digits) == 9:
            candidates.append((line.lower(), digits))

    if candidates:
        first_line, digits = candidates[0]
        if "social" in first_line:
            return "SSN", f"{digits[:3]}-{digits[3:5]}-{digits[5:]}"
        if "employer" in first_line:
            return "EIN", f"{digits[:2]}-{digits[2:]}"
        if "social security" in lowered:
            return "SSN", f"{digits[:3]}-{digits[3:5]}-{digits[5:]}"
        return "EIN", f"{digits[:2]}-{digits[2:]}"

    return "", ""

# Extract all relevant fields from the PDF text by applying the defined extraction functions for each field, handling various formatting inconsistencies and using OCR as a fallback when necessary.
def extract_fields_from_pdf_text(pdf_text):
    lines = split_pdf_lines(pdf_text)

    name = extract_pdf_line_after_label(
        lines,
        start_patterns=[r"^1\s+name of entity/individual", r"name of entity/individual"],
        stop_patterns=[r"^2\s+business name/disregarded entity name", r"^3a\b"],
    )
    dba = extract_pdf_line_after_label(
        lines,
        start_patterns=[r"^2\s+business name/disregarded entity name"],
        stop_patterns=[r"^3a\b"],
    )
    address_line1, address_line2, city, state, zip_code = extract_address_city_from_pdf_lines(lines)
    tin_type, tin = extract_tin_from_pdf_text(pdf_text)

    w9_type = ""
    if LLC_CODE_REGEX.search(pdf_text):
        w9_type = "LLC"
    elif tin_type == "SSN":
        w9_type = "Individual/sole proprietor"

    if address_line2 and address_line2 == address_line1:
        address_line2 = ""

    return {
        "Name": name,
        "DBA": dba,
        "w9_type": w9_type,
        "address_line1": address_line1,
        "address_line2": address_line2,
        "city": city,
        "state": state,
        "zip": zip_code,
        "TIN_type": tin_type,
        "TIN": tin,
    }

# Extract the relevant fields from the PDF by first attempting to extract text using pdftotext and applying regex-based extraction, then using OCR on specific regions of the PDF as a fallback for any missing fields.
def extract_row_from_pdf(pdf_path: Path):
    """
    Extract one W9 row.

    Notes:
    - `name_conf` and `tin_conf` are recorded for downstream match gating.
    - `source_used` indicates whether OCR was required for this document.
    """
    row = empty_row(pdf_path.name)
    row["rotation_deg"] = "0"
    row["source_used"] = "none"

    used_pdf_text = False
    used_ocr = False
    pdf_text = extract_pdf_text(pdf_path)

    if pdf_text:
        used_pdf_text = True
        row.update(extract_fields_from_pdf_text(pdf_text))
        if row["Name"]:
            row["name_conf"] = "100"
        if row["TIN"]:
            row["tin_conf"] = "100"

    needs_name = not row["Name"]
    needs_dba = not row["DBA"]
    needs_address = not row["address_line1"] or not row["city"] or not row["state"] or not row["zip"]
    needs_tin = not row["TIN"] or not row["TIN_type"]
    needs_w9_type = not row["w9_type"] or row["TIN_type"] == "EIN"

    region_text = {}
    tin_digits_text = ""
    required_regions = set()
    if needs_name:
        required_regions.add("name")
    if needs_dba:
        required_regions.add("dba")
    if needs_address:
        required_regions.update({"address_line1", "address_line2", "city_state_zip"})
    if needs_tin:
        required_regions.add("tin")
    if needs_w9_type:
        required_regions.add("w9_type")

    if required_regions:
        image = convert_pdf_to_image(pdf_path)
        if image is not None:
            used_ocr = True
            oriented_image, orientation_degrees, _ = pick_best_orientation(image)
            row["rotation_deg"] = str(orientation_degrees)
            for key in required_regions:
                if key == "name":
                    text, conf = ocr_region_with_confidence(
                        oriented_image, REGIONS[key], REGION_PSM[key]
                    )
                    region_text[key] = text
                    row["name_conf"] = format_confidence(conf)
                elif key == "tin":
                    text, conf = ocr_region_with_confidence(
                        oriented_image, REGIONS[key], REGION_PSM[key]
                    )
                    region_text[key] = text
                    row["tin_conf"] = format_confidence(conf)
                else:
                    region_text[key] = ocr_region(oriented_image, REGIONS[key], REGION_PSM[key])
            if "tin" in required_regions:
                tin_digits_text, tin_digits_conf = ocr_region_with_confidence(
                    oriented_image,
                    REGIONS["tin"],
                    REGION_PSM["tin"],
                    extra_config="-c tessedit_char_whitelist=0123456789-",
                )
                try:
                    existing_conf = float(row.get("tin_conf", "") or 0)
                except ValueError:
                    existing_conf = 0.0
                row["tin_conf"] = format_confidence(max(existing_conf, tin_digits_conf))

    if needs_name and "name" in region_text:
        row["Name"] = extract_line_after_label(
            region_text["name"],
            start_patterns=[r"\b1\b.*name of entity/individual", r"name of entity/individual"],
            stop_patterns=[r"\b2\b.*business name", r"\b3a\b", r"\bcheck the appropriate\b"],
        )

    if needs_dba and "dba" in region_text:
        row["DBA"] = extract_line_after_label(
            region_text["dba"],
            start_patterns=[r"\b2\b.*business name", r"business name/disregarded entity name"],
            stop_patterns=[r"\b3a\b", r"\bcheck the appropriate\b"],
        )

    if needs_address and {"address_line1", "address_line2", "city_state_zip"} <= set(region_text):
        address_lines = extract_lines_between_labels(
            region_text["address_line2"],
            start_patterns=[r"\b5\b.*address", r"address\s*\(number"],
            stop_patterns=[r"\b6\b.*city", r"\bpart i\b", r"\blist account\b"],
            max_lines=2,
        )
        if not row["address_line1"] and address_lines:
            row["address_line1"] = address_lines[0]
        if not row["address_line2"] and len(address_lines) >= 2:
            row["address_line2"] = address_lines[1]
        if not row["address_line1"]:
            row["address_line1"] = extract_line_after_label(
                region_text["address_line1"],
                start_patterns=[r"\b5\b.*address", r"address\s*\(number"],
                stop_patterns=[r"\b6\b.*city", r"\bpart i\b", r"\blist account\b"],
            )

        if not row["city"] or not row["state"] or not row["zip"]:
            city_line = extract_line_after_label(
                region_text["city_state_zip"],
                start_patterns=[r"\b6\b.*city,\s*state,\s*and\s*zip", r"\b6\b.*city"],
                stop_patterns=[r"\b7\b.*list account", r"\bpart i\b", r"\btaxpayer identification\b"],
            )
            city, state, zip_code = extract_city_state_zip(city_line)
            row["city"] = row["city"] or city
            row["state"] = row["state"] or state
            row["zip"] = row["zip"] or zip_code

    if needs_tin and "tin" in region_text:
        tin_type, tin = extract_tin(region_text["tin"] + "\n" + tin_digits_text)
        row["TIN_type"] = row["TIN_type"] or tin_type
        row["TIN"] = row["TIN"] or tin

    if not row["w9_type"] or row["TIN_type"] == "EIN":
        row["w9_type"] = extract_w9_type(
            region_text.get("w9_type", ""),
            pdf_text=pdf_text,
            tin_type=row["TIN_type"],
            name=row["Name"],
        )

    if row["Name"] and not row.get("name_conf"):
        row["name_conf"] = "100" if used_pdf_text else "0"
    if row["TIN"] and not row.get("tin_conf"):
        row["tin_conf"] = "100" if used_pdf_text else "0"

    if used_ocr:
        row["source_used"] = "ocr"
    elif used_pdf_text:
        row["source_used"] = "pdftotext"
    else:
        row["source_used"] = "none"

    return finalize_row_values(row)

# Process all PDF files in the specified directory, extract the relevant fields using the defined extraction functions, and compile the results into a DataFrame for output.
def w9_batch_process(w9_dir: Path):
    """Process all PDFs in directory and print extraction-level source metrics."""
    rows = []
    extraction_counts = {"pdftotext": 0, "ocr": 0, "none": 0}
    pdf_files = sorted(
        path for path in w9_dir.iterdir() if path.is_file() and path.suffix.lower() == ".pdf"
    )

    for idx, pdf_file in enumerate(pdf_files, start=1):
        print(f"[{idx}/{len(pdf_files)}] Processing {pdf_file.name}...")
        try:
            row = extract_row_from_pdf(pdf_file)
        except Exception as exc:
            row = empty_row(pdf_file.name)
            row["source_used"] = "none"
            row["name_conf"] = row.get("name_conf", "") or "0"
            row["tin_conf"] = row.get("tin_conf", "") or "0"
            row["rotation_deg"] = row.get("rotation_deg", "") or "0"
            print(f"  !! failed: {exc}")
        rows.append(row)
        method = row.get("source_used", "none")
        extraction_counts[method] = extraction_counts.get(method, 0) + 1
        print(
            "  -> "
            f"Name='{row['Name']}', "
            f"NameConf='{row['name_conf']}', "
            f"City='{row['city']}', "
            f"TIN_type='{row['TIN_type']}', "
            f"TIN='{row['TIN']}', "
            f"TINConf='{row['tin_conf']}', "
            f"Source='{row['source_used']}', "
            f"Rotation='{row['rotation_deg']}'"
        )

    total = len(rows)
    if total:
        pdftotext_count = extraction_counts.get("pdftotext", 0)
        ocr_count = extraction_counts.get("ocr", 0)
        none_count = extraction_counts.get("none", 0)
        print(
            "Extraction source summary:",
            f"pdftotext={pdftotext_count} ({(pdftotext_count / total) * 100:.1f}%)",
            f"ocr={ocr_count} ({(ocr_count / total) * 100:.1f}%)",
            f"none={none_count} ({(none_count / total) * 100:.1f}%)",
        )

    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)

# Main execution block to run the batch processing of W9 PDFs and output the results to a CSV file.
if __name__ == "__main__":
    df = w9_batch_process(W9_DIR)
    df.to_csv(OUT_CSV, index=False)
    print(f"Wrote {len(df)} rows to {OUT_CSV}")
