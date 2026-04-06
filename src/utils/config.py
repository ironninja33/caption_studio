import hashlib

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp'}
NUM_UPLOAD_WORKERS = 8
FAILURE_TERMS = frozenset(["unable", "cannot", "violates", "safety", "policy", "policies"])
DEFAULT_JOBS_DIR = "./jobs"


def get_md5(input_string: str) -> str:
    return hashlib.md5(input_string.encode()).hexdigest()
