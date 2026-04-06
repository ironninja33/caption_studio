# Caption Studio

A PyQt6 desktop application for preparing image training data for generative image models. Provides tools for captioning images with AI models, managing tags, merging datasets, and uploading to HuggingFace.

## Features

### Manual Captioner
Four-pane interface for editing individual image captions and tags:
- Browse subdirectories and thumbnails
- Edit captions and tags inline with autocomplete
- Search captions with regex
- Caption selected images with Gemini API or HuggingFace (LLaVA) models
- Drag-and-drop tag reordering, bulk tag operations on multi-select

### Bulk Captioner
Batch-caption entire subdirectory structures at scale using the Gemini API:
- Multi-select subdirectories for processing
- Reorderable prompt waterfall (failed images retry with next prompt)
- Resume interrupted jobs from saved state files
- Real-time progress and logs

### Merge Subdirectories
Combine image/caption data from multiple subdirectories into an output directory:
- Three-pane analysis view showing new vs. existing vs. conflicting files
- Conflict resolution: overwrite or keep existing
- Optional source file deletion after merge

### Upload to HuggingFace
Upload the current dataset to a HuggingFace dataset repository:
- Resilient upload using `upload_large_folder` (resumable on interruption)
- Configurable worker count for connection reliability
- Private/public dataset toggle
- Mirrors local subdirectory structure on HuggingFace

## Caption File Format

Each image has a corresponding `.txt` file with the same base name:

```
tag1, tag2, tag3, Caption text starting with an uppercase letter.
```

- Tags are lowercase, comma-separated
- The caption follows the last tag, separated by a comma
- Tags are optional (file can contain only a caption)

Supported image formats: `.jpg`, `.jpeg`, `.png`, `.gif`, `.bmp`, `.tiff`, `.webp`

## Setup

### Prerequisites
- Python 3.11+
- Conda environment `image_preprocessing`
- CUDA-capable GPU (for HuggingFace model inference)

### Install Dependencies

```bash
conda create -n image_preprocessing python=3.11
conda activate image_preprocessing
pip install -r requirements.txt
```

### Run

```bash
./run.sh
```

Or directly:

```bash
conda run -n image_preprocessing python -m src.main
```

## Configuration

Settings are stored in `~/.config/image_preprocessing/settings.json` and managed through the Settings dialog (File > Settings):

- **Gemini API Key** - for Gemini captioning and bulk batch jobs
- **HuggingFace API Key** - for dataset uploads to HuggingFace Hub
- **Model lists** - configurable Gemini and HuggingFace model names
- **Prompts** - system prompts stored as `.txt` files in `~/.config/image_preprocessing/prompts/`

## Project Structure

```
src/
  app.py, main.py              Entry point
  controllers/
    app_controller.py           Top-level orchestration
    manual_controller.py        Manual captioner logic
    bulk_controller.py          Bulk captioner logic
    settings_controller.py      Settings dialog management
  views/
    main_window.py              Main window, menu bar, tabs
    settings_dialog.py          Settings UI
    merge_dialog.py             Merge feature dialog
    hf_upload_dialog.py         HuggingFace upload dialog
    manual/                     Manual captioner panes
    bulk/                       Bulk captioner view
  services/
    gemini_service.py           Google Gemini API wrapper
    huggingface_service.py      LLaVA model inference
    gemini_batch_service.py     Batch job management
    gemini_workflow.py          Batch workflow orchestration
    gemini_batch_handler.py     Batch API interactions
    caption_file_service.py     Caption file I/O
  models/
    settings.py                 AppSettings singleton
    directory_model.py          Directory tree model
    image_collection.py         Image collection with search/filter
    caption_item.py             Caption + tag parsing and serialization
    tag_vocabulary.py           Tag frequency index for autocomplete
  utils/
    config.py                   Constants (IMAGE_EXTENSIONS, etc.)
    workers.py                  Captioning QThread workers
    loading_worker.py           Directory and search workers
    merge_worker.py             Merge operation worker
    hf_upload_worker.py         HuggingFace upload worker
    caption_utils.py            Caption file helpers
```

## Dependencies

- **PyQt6** - GUI framework
- **google-genai** - Google Gemini API
- **transformers** - HuggingFace model inference (LLaVA)
- **torch** - PyTorch with CUDA
- **huggingface-hub** - Dataset uploads
- **Pillow** - Image processing
- **tqdm** - Progress bars
