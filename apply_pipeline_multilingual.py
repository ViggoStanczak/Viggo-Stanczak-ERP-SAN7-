from pathlib import Path
from multilingual_pipeline import multilingual_pipeline

input_file = "polish_text_hansard.txt"
output_file = "annotated_hansard_multilingual.csv"
document_title = "Polish_Hansard_Debate"

if not Path(input_file).exists():
    raise FileNotFoundError(f"Input file not found: {input_file}")

print(f"Processing file: {input_file}")

df_annotated = multilingual_pipeline(input_file, output_file, document_title)

print(f"Pipeline complete. Annotated file saved to: {output_file}")
print(f"Total statements processed: {len(df_annotated)}")