from hansard_pipeline import annotate_hansard_with_relevance

input_file = "polish_text_hansard.txt"
output_file = None
document_title = "Hansard Debate 2025-08-21"

try:
    result_df = annotate_hansard_with_relevance(input_file, output_file, document_title)
    print("Pipeline completed successfully!")
except Exception as e:
    print(f"Pipeline failed: {str(e)}")