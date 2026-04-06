import os
import shutil
from pathlib import Path

def copy_image(metadata, output_root):
    """
    Copies the image defined in metadata to the output directory.
    """
    original_path = Path(metadata['original_path'])
    concept_name = metadata['concept_name']
    
    # Define output directory for this concept
    concept_output_dir = os.path.join(output_root, concept_name)
    os.makedirs(concept_output_dir, exist_ok=True)
    
    output_image_path = os.path.join(concept_output_dir, original_path.name)
    try:
        shutil.copy2(original_path, output_image_path)
    except Exception as e:
        print(f"Error copying image {original_path}: {e}")

def save_caption(metadata, generated_caption, output_root, merge_captions=True):
    """
    Saves the caption, optionally merging with existing tags.
    """
    original_path = Path(metadata['original_path'])
    concept_name = metadata['concept_name']
    
    concept_output_dir = os.path.join(output_root, concept_name)
    os.makedirs(concept_output_dir, exist_ok=True)
    
    final_caption = generated_caption.strip()
    
    if merge_captions:
        # Check for existing txt file
        existing_txt_path = original_path.with_suffix('.txt')
        if existing_txt_path.exists():
            try:
                with open(existing_txt_path, 'r', encoding='utf-8') as f:
                    existing_caption = f.read().strip()
                
                if existing_caption:
                    tags = [t.strip() for t in existing_caption.split(',')]
                    
                    # If last tag has more than 10 words, discard it
                    if tags:
                        last_tag = tags[-1]
                        if len(last_tag.split()) > 10:
                            tags.pop()
                            
                    if tags:
                        # Append generated caption
                        tags.append(final_caption)
                        final_caption = ", ".join(tags)
                    else:
                        final_caption = generated_caption
            except Exception as e:
                print(f"Error reading existing caption {existing_txt_path}: {e}")
                
    output_txt_path = os.path.join(concept_output_dir, original_path.stem + ".txt")
    with open(output_txt_path, "w", encoding='utf-8') as f:
        f.write(final_caption)

def process_image_and_caption(metadata, generated_caption, output_root, merge_captions=True):
    """
    Convenience wrapper to do both (legacy/fallback).
    """
    copy_image(metadata, output_root)
    save_caption(metadata, generated_caption, output_root, merge_captions)