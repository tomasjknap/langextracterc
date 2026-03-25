
import langextract as lx
import os
import csv
import argparse


# Gemini:  MODEL_ID = "gemini-2.5-flash"  (default, needs LANGEXTRACT_API_KEY)
# OpenAI:  MODEL_ID = "gpt-4o"            (needs OPENAI_API_KEY env var)
# Ollama:  MODEL_ID = "gemma2:2b"         (needs local Ollama server running)

MODEL_ID = "gemini-2.5-flash"

# Extra kwargs passed to lx.extract() depending on the provider.
# Uncomment the block matching your MODEL_ID.

# Gemini (default) – no extra kwargs needed, in other kwargs are needed due to formatting
EXTRA_KWARGS = {}

# OpenAI – uncomment these two lines:
# EXTRA_KWARGS = {"fence_output": True, "use_schema_constraints": False,
#                 "api_key": os.environ.get("OPENAI_API_KEY")}

# Ollama – uncomment these two lines:
# EXTRA_KWARGS = {"fence_output": False, "use_schema_constraints": False,
#                 "model_url": "http://localhost:11434"}

# attribute classes = CSV column order
CLASSES = [
    "DateOfOffense", "TimeOfOffense", "PlaceOfOffense", "TypeOfRoad", 
    "PlaceDetails", "GeographicalDetails", "SubstanceUsed", "AmountUsed", "Measuringmethods",
    "MeasuringDevice", "MeasuringTime", "RefusedTesting", "VehicleType",
    "VehicleModel", "LicenseStatus", "CheckedBy", "ReasonForCheck",
]

PROMPT = ...


EXAMPLE_TEXT = (
    "dňa 07.11.2022 v čase o 06:55 hod. v meste V. na ulici S.. V.. Š. "
    "po ceste II. triedy č. 532 viedol ako vodič osobné motorové vozidlo "
    "značky Škoda Octavia Combi, evidenčného čísla RA595AZ, po tom, čo "
    "požil alkoholické nápoje, pričom pred areálom spoločnosti MOSS.SK, "
    "s. r. o. Revúca bol zastavený a kontrolovaný hliadkou Okresného "
    "riaditeľstva Policajného zboru SR, Okresného dopravného inšpektorátu "
    "Revúca, kde vykonanou dychovou skúškou na zistenie prítomnosti "
    "alkoholu analyzátorom dychu typu \u201eDräger Alcotest 7510 classic\u201c "
    "výrobného čísla ARMF-0489 mu dňa 07.11.2022 o 06:56 hod. bolo "
    "nameraných 0,74 mg etanolu na liter vydychovaného vzduchu, čo je "
    "1,54 promile,"
)
# can be also without examples - by using lx.extract() can be activated loose extraction,
# will create its own classes/classes names

EXAMPLES = [
    lx.data.ExampleData(
        text=EXAMPLE_TEXT,
        extractions=[
            lx.data.Extraction(extraction_class="DateOfOffense",
                               extraction_text="07.11.2022"),
            lx.data.Extraction(extraction_class="TimeOfOffense",
                               extraction_text="06:55"),
            lx.data.Extraction(extraction_class="GeographicalDetails",
                               extraction_text="v meste V. na ulici S.. V.. Š. po ceste II. triedy č. 532"),
            lx.data.Extraction(extraction_class="PlaceOfOffense",
                               extraction_text="V."),
            lx.data.Extraction(extraction_class="TypeOfRoad",
                               extraction_text="ceste II. triedy č. 532",
                               attributes={"value": "class_II"}),
            lx.data.Extraction(extraction_class="VehicleType",
                               extraction_text="osobné motorové vozidlo",
                               attributes={"value": "car"}),
            lx.data.Extraction(extraction_class="VehicleModel",
                               extraction_text="Škoda Octavia Combi"),
            lx.data.Extraction(extraction_class="PlaceDetails",
                               extraction_text="pred areálom spoločnosti MOSS.SK, s. r. o."),
            lx.data.Extraction(extraction_class="ReasonForCheck",
                               extraction_text="zastavený a kontrolovaný"),
            lx.data.Extraction(extraction_class="CheckedBy",
                               extraction_text="hliadkou Okresného riaditeľstva Policajného zboru SR, Okresného dopravného inšpektorátu Revúca"),
            lx.data.Extraction(extraction_class="RefusedTesting",
                               extraction_text="vykonanou",
                               attributes={"value": "FALSE"}),
            lx.data.Extraction(extraction_class="Measuringmethods",
                               extraction_text="dychovou skúškou",
                               attributes={"value": "breath"}),
            lx.data.Extraction(extraction_class="SubstanceUsed",
                               extraction_text="alkoholu",
                               attributes={"value": "alcohol"}),
            lx.data.Extraction(extraction_class="MeasuringDevice",
                               extraction_text="Dräger Alcotest 7510 classic"),
            lx.data.Extraction(extraction_class="MeasuringTime",
                               extraction_text="06:56"),
            lx.data.Extraction(extraction_class="AmountUsed",
                               extraction_text="0,74 mg etanolu na liter"),
        ]
    )
]

# spans
def format_position(extraction):
    
    ci = extraction.char_interval
    if ci and ci.start_pos is not None and ci.end_pos is not None:
        return f"({ci.start_pos}, {ci.end_pos})"
    return ""


def extract_file(filepath):
    """Run extraction on a single .txt file and return a flat dict for CSV."""
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read().strip()

    result = lx.extract(
        text_or_documents=text,
        prompt_description=PROMPT,
        examples=EXAMPLES,
        model_id=MODEL_ID,
        **EXTRA_KWARGS,
    )

    # Group extractions by class, keep order by position
    by_class = {}
    for ext in result.extractions:
        by_class.setdefault(ext.extraction_class, []).append(ext)

    # Build row: for each class take the first extraction (by appearance)
    row = {}
    for cls in CLASSES:
        exts = by_class.get(cls, [])
        if exts:
            e = exts[0]
            row[f"{cls}.text"] = e.extraction_text or ""
            row[f"{cls}.value"] = (e.attributes or {}).get("value", "")
            row[f"{cls}.position"] = format_position(e)
        else:
            row[f"{cls}.text"] = ""
            row[f"{cls}.value"] = ""
            row[f"{cls}.position"] = ""

    row["text"] = text
    return row


def main():
    parser = argparse.ArgumentParser(description="Extract DUI attributes from facts sentences.")
    parser.add_argument("--input", default="texts", help="Directory with .txt files (default: texts)")
    parser.add_argument("--output", default="langextract.csv", help="Output CSV path (default: langextract.csv)")
    parser.add_argument("--model", default=None, help="Override MODEL_ID (e.g. gpt-4o, gemma2:2b)")
    args = parser.parse_args()

    global MODEL_ID
    if args.model:
        MODEL_ID = args.model

    # Collect .txt files, sorted by filename (= id)
    txt_files = sorted(
        [f for f in os.listdir(args.input) if f.endswith(".txt")],
        key=lambda f: f.removesuffix(".txt"),
    )
    if not txt_files:
        print(f"No .txt files found in {args.input}/")
        return

    # Build CSV header
    fieldnames = ["id"]
    for cls in CLASSES:
        fieldnames += [f"{cls}.text", f"{cls}.value", f"{cls}.position"]
    fieldnames.append("text")

    rows = []
    for filename in txt_files:
        doc_id = filename.removesuffix(".txt")
        filepath = os.path.join(args.input, filename)
        print(f"Extracting {filename} ...")
        try:
            row = extract_file(filepath)
            row["id"] = doc_id
            rows.append(row)
        except Exception as exc:
            print(f"  ERROR: {exc}")


    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)

    print(f"Done. {len(rows)} rows written to {args.output}")


if __name__ == "__main__":
    main()
