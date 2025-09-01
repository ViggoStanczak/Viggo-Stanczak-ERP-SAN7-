# HANSARD-STYLE PARSER FOR POLISH PARLIAMENTARY DEBATES (TRANSLATED TO ENGLISH)
"""
This module provides functionality for parsing raw Polish parliamentary debate
transcripts (translated to English) and converting them into standardized 
Hansard-style format with proper speaker identification and speech segmentation.

"""

import re
from typing import List, Dict, Optional


# Utility Functions

def clean_and_reorder_speaker(raw_speaker: str) -> str:
    """
    Cleans and reorders speaker strings into standardized 'Name (Organization/Role)' format.

    """
    speaker = raw_speaker.strip()
    
    # Case 1: Organization First, Then Name in Parentheses
    pattern_org_first = re.match(
        r"^(.*?)\s*\(\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+),?\s*(.*?)?\)$", 
        speaker
    )
    
    if pattern_org_first:
        org, name, role = pattern_org_first.groups()
        role = role.strip() if role else ""
        
        if role:
            return f"{name} ({role} {org.strip()})"
        else:
            return f"{name} ({org.strip()})"
    
    # Case 2: Role/Organization Then Name at the End
    pattern_role_first = re.match(
        r"^(.*?)([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)$", 
        speaker
    )
    
    if pattern_role_first:
        role_org, name = pattern_role_first.groups()
        role_org = role_org.strip(", ")
        return f"{name} ({role_org})"
    
    # Default Case: Leave Unchanged
    return speaker


# Main Parsing Functions

def parse_polish_debate(file_path: str, max_speaker_words: int = 25) -> List[Dict[str, str]]:
    """
    Parses a raw Polish parliamentary debate transcript (translated to English)
    into structured Hansard-style speaker and speech blocks.
    
    The function identifies speaker lines by detecting lines that end with a colon
    and contain fewer than the specified maximum number of words. All subsequent
    lines until the next speaker are treated as that speaker's speech content.

    """
    parsed_blocks = []
    current_speaker: Optional[str] = None
    current_speech: List[str] = []
    
    # Read Input File
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            lines = file.readlines()
    except FileNotFoundError:
        raise FileNotFoundError(f"Input file not found: {file_path}")
    except UnicodeDecodeError:
        raise UnicodeDecodeError(f"Unable to decode file as UTF-8: {file_path}")
    
    # Process Each Line
    for line in lines:
        line = line.strip()
        
        # Skip Empty Lines
        if not line:
            continue
        
        # Identify Candidate Speaker Lines
        # Speaker lines end with ':' and have <= max_speaker_words
        is_speaker_line = (
            line.endswith(':') and 
            len(line.split()) <= max_speaker_words
        )
        
        if is_speaker_line:
            # Save Previous Speaker's Content
            if current_speaker and current_speech:
                parsed_blocks.append({
                    'speaker': clean_and_reorder_speaker(current_speaker),
                    'speech': ' '.join(current_speech).strip()
                })
            
            # Start New Speaker Block
            current_speaker = line[:-1].strip()  # Remove trailing ':'
            current_speech = []
            
        else:
            # Process Speech Content
            if current_speaker:
                # Add to current speaker's speech
                current_speech.append(line)
            else:
                # Handle orphaned content (no speaker identified yet)
                if parsed_blocks:
                    parsed_blocks[-1]['speech'] += ' ' + line
                else:
                    parsed_blocks.append({
                        'speaker': 'UNKNOWN',
                        'speech': line
                    })
    
    # Save Final Speaker's Content
    if current_speaker and current_speech:
        parsed_blocks.append({
            'speaker': clean_and_reorder_speaker(current_speaker),
            'speech': ' '.join(current_speech).strip()
        })
    
    return parsed_blocks


def save_hansard_format(parsed_blocks: List[Dict[str, str]], output_path: str) -> None:
    """
    Saves parsed debate blocks to a file in Hansard format.
    
    The output format consists of speaker names followed by their complete
    speech content, with each speaker-speech pair separated by blank lines.

    """
    try:
        with open(output_path, 'w', encoding='utf-8') as file:
            for block in parsed_blocks:
                file.write(f"{block['speaker']}\n")
                file.write(f"{block['speech']}\n\n")
    except IOError:
        raise IOError(f"Unable to write to output file: {output_path}")


# Main Execution

if __name__ == "__main__":
    """
    Main execution block for processing Polish parliamentary debate transcripts.
    
    This section demonstrates the typical workflow:
    1. Define input and output file paths
    2. Parse the raw debate transcript
    3. Save the results in Hansard format
    """
    
    # Configuration Parameters
    INPUT_FILE_PATH = 'polish_text_en.txt'
    OUTPUT_FILE_PATH = 'polish_text_hansard.txt'
    MAX_SPEAKER_WORDS = 25
    
    try:
        # Parse Debate Transcript
        print("Processing Polish parliamentary debate transcript...")
        debate_blocks = parse_polish_debate(
            file_path=INPUT_FILE_PATH, 
            max_speaker_words=MAX_SPEAKER_WORDS
        )
        
        # Save Results in Hansard Format
        save_hansard_format(
            parsed_blocks=debate_blocks, 
            output_path=OUTPUT_FILE_PATH
        )
        
        # Provide User Feedback
        print("SUCCESS: Parsing complete.")
        print(f"Total speaker blocks processed: {len(debate_blocks)}")
        print(f"Hansard-style output saved to: {OUTPUT_FILE_PATH}")
        
    except Exception as error:
        print(f"ERROR: {str(error)}")
        print("Please check your input file path and try again.")

