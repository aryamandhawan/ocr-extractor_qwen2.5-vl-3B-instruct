"""
Qwen2.5-VL-3B inference script optimized for RTX 3070 8GB.
Batch processes images, extracts data, and answers questions using vision-language model.
"""

import torch
import argparse
import time
import logging
import json
import os
import threading
from pathlib import Path
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from datetime import datetime
from typing import Generator
from dataclasses import dataclass, asdict
from tqdm import tqdm

# Setup logging to file and console
log_dir = Path(os.environ.get("LOG_DIR", "./logs"))
log_dir.mkdir(exist_ok=True)
log_level = getattr(logging, os.environ.get("LOG_LEVEL", "INFO").upper(), logging.INFO)
log_file = log_dir / f"inference_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(
    level=log_level,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Suppress excessive HTTP logging
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)

# Suppress transformers generation config warnings (e.g., temperature flag warning)
import transformers
transformers.logging.set_verbosity_error()


def get_dtype_from_env() -> torch.dtype:
    """Get dtype from environment variable."""
    dtype_str = os.environ.get("MODEL_DTYPE", "float16").lower()
    if dtype_str == "bfloat16":
        return torch.bfloat16
    return torch.float16


# Configuration for RTX 3070 8GB (can be overridden via environment variables)
CONFIG = {
    "dtype": get_dtype_from_env(),
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "batch_size": int(os.environ.get("BATCH_SIZE", "1")),
    "max_new_tokens": int(os.environ.get("MAX_NEW_TOKENS", "256")),
    "max_qa_tokens": int(os.environ.get("MAX_QA_TOKENS", "1024")),
    "max_image_size": int(os.environ.get("MAX_IMAGE_SIZE", "672")),
    "model_id": os.environ.get("MODEL_ID", "Qwen/Qwen2.5-VL-3B-Instruct"),
    "supported_formats": {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tiff"},
    "context_file": os.environ.get("CONTEXT_FILE", "./context/extracted_context.json"),
}


@dataclass
class ExtractedData:
    """Container for extracted image data."""
    filename: str
    filepath: str
    extracted_text: str
    original_size: tuple
    processed_size: tuple
    extraction_time: float
    timestamp: str


class ContextManager:
    """Manages extracted data context for Q&A."""
    
    def __init__(self, context_file: str = CONFIG["context_file"]):
        self.context_file = Path(context_file)
        self.data: dict[str, ExtractedData] = {}
        self._load_context()
    
    def _load_context(self):
        """Load existing context from file."""
        if self.context_file.exists():
            try:
                with open(self.context_file, "r", encoding="utf-8") as f:
                    raw_data = json.load(f)
                    for key, value in raw_data.items():
                        # Convert tuple lists back to tuples
                        value["original_size"] = tuple(value["original_size"])
                        value["processed_size"] = tuple(value["processed_size"])
                        self.data[key] = ExtractedData(**value)
                logger.info(f"📂 Loaded {len(self.data)} entries from context file")
            except Exception as e:
                logger.warning(f"⚠️ Could not load context: {e}")
                self.data = {}
    
    def save_context(self):
        """Save context to file (path always from env/CONFIG)."""
        self.context_file = Path(os.environ.get("CONTEXT_FILE", CONFIG["context_file"]))
        self.context_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.context_file, "w", encoding="utf-8") as f:
            json.dump({k: asdict(v) for k, v in self.data.items()}, f, indent=2)
        logger.info(f"💾 Saved {len(self.data)} entries to {self.context_file}")
    
    def add(self, data: ExtractedData):
        """Add extracted data to context."""
        self.data[data.filename] = data
    
    def get_context_summary(self, max_chars: int = 8000) -> str:
        """Get a summary of all extracted data for Q&A context."""
        if not self.data:
            return "No data has been extracted yet."
        
        summary_parts = []
        total_chars = 0
        
        for filename, data in self.data.items():
            entry = f"\n--- {filename} ---\n{data.extracted_text}\n"
            if total_chars + len(entry) > max_chars:
                summary_parts.append(f"\n... and {len(self.data) - len(summary_parts)} more files (truncated)")
                break
            summary_parts.append(entry)
            total_chars += len(entry)
        
        return "".join(summary_parts)
    
    def clear(self):
        """Clear all context data and remove file (path always from env/CONFIG)."""
        self.data = {}
        self.context_file = Path(os.environ.get("CONTEXT_FILE", CONFIG["context_file"]))
        if self.context_file.exists():
            self.context_file.unlink()
        logger.info("🗑️ Context cleared")


def setup_model(model_id: str, dtype: torch.dtype, device: str):
    """Initialize Qwen2.5-VL model and processor with optimizations."""
    logger.info(f"Loading {model_id}...")
    logger.info(f"Using device: {device}, dtype: {dtype}")
    
    # Check HuggingFace cache location
    hf_cache = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    logger.info(f"📦 HuggingFace cache: {hf_cache}")
    
    start_time = time.time()

    # Load processor - try cache first
    try:
        processor = AutoProcessor.from_pretrained(model_id, use_fast=True, local_files_only=True)
        logger.info("✅ Processor loaded from cache")
    except Exception:
        logger.info("⬇️ Downloading processor...")
        processor = AutoProcessor.from_pretrained(model_id, use_fast=True)
    
    # Load model - try cache first with Flash Attention
    try:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map=device,
            trust_remote_code=True,
            attn_implementation="flash_attention_2",
            local_files_only=True,
        )
        logger.info("✅ Model loaded from cache with Flash Attention 2")
    except Exception:
        # Not in cache or Flash Attention issue - download
        try:
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_id,
                torch_dtype=dtype,
                device_map=device,
                trust_remote_code=True,
                attn_implementation="flash_attention_2",
            )
            logger.info("⬇️ Downloaded model with Flash Attention 2")
        except Exception as e:
            logger.warning(f"⚠️ Flash Attention 2 not available: {e}")
            logger.info("Falling back to standard attention")
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_id,
                torch_dtype=dtype,
                device_map=device,
                trust_remote_code=True,
            )

    model = model.to(device)
    model.eval()
    
    # Try torch.compile for additional speedup
    try:
        logger.info("Compiling model with torch.compile (first run will be slower)...")
        model = torch.compile(model, mode="reduce-overhead")
        logger.info("✅ Torch compile enabled")
    except Exception as e:
        logger.warning(f"⚠️ Torch compile not available: {e}")

    load_time = time.time() - start_time
    logger.info(f"Model loaded in {load_time:.2f}s")
    logger.info(f"CUDA memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    return processor, model


def optimize_image(image_path: Path, max_size: int = 672) -> tuple[Image.Image, tuple, tuple]:
    """Load and optimize image for processing."""
    image = Image.open(image_path).convert("RGB")
    original_size = image.size
    
    if max(image.size) > max_size:
        image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    
    return image, original_size, image.size


def stream_images(directory: Path) -> Generator[Path, None, None]:
    """Stream image files from directory."""
    supported = CONFIG["supported_formats"]
    
    for file_path in sorted(directory.iterdir()):
        if file_path.is_file() and file_path.suffix.lower() in supported:
            yield file_path


def count_images(directory: Path) -> int:
    """Count supported images in directory."""
    supported = CONFIG["supported_formats"]
    return sum(1 for f in directory.iterdir() if f.is_file() and f.suffix.lower() in supported)


def scan_directory(directory: Path) -> list[tuple[Path, int]]:
    """Scan directory for images and return list of (path, size) tuples."""
    supported = CONFIG["supported_formats"]
    files = []
    
    for file_path in sorted(directory.iterdir()):
        if file_path.is_file() and file_path.suffix.lower() in supported:
            files.append((file_path, file_path.stat().st_size))
    
    return files


def format_size(size_bytes: int) -> str:
    """Format bytes as human readable string."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"


def infer_image(
    processor,
    model,
    image: Image.Image,
    query: str,
    dtype: torch.dtype,
    device: str,
    max_new_tokens: int = 256,
) -> str:
    """Run inference on a pre-loaded image."""
    try:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": query},
                ],
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=text, images=[image], padding=True, return_tensors="pt")
        inputs = inputs.to(device)
        with torch.no_grad():
            with torch.amp.autocast('cuda', dtype=dtype):
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
        generated_text = processor.decode(output_ids[0], skip_special_tokens=True)
        # Extract only the assistant's response
        if "assistant" in generated_text.lower():
            parts = generated_text.split("assistant")
            if len(parts) > 1:
                generated_text = parts[-1].strip()
        return generated_text
    except KeyboardInterrupt:
        print("\n⚠️ Inference interrupted by user. Returning to prompt.")
        return None


def infer_with_context(
    processor,
    model,
    query: str,
    context: str,
    dtype: torch.dtype,
    device: str,
    max_new_tokens: int = 512,
) -> str:
    """Run text-only inference with extracted context."""
    try:
        system_prompt = """You are analyzing data extracted from multiple images. \
Use the provided context to answer questions accurately. \
If the answer isn't in the context, say so."""
        full_prompt = f"{system_prompt}\n\n=== EXTRACTED DATA ===\n{context}\n=== END DATA ===\n\nQuestion: {query}"
        
        # Only log full prompt at debug level (use LOG_LEVEL=DEBUG to see)
        logger.debug(f"Full prompt:\n{full_prompt}\n")
        
        messages = [
            {"role": "user", "content": full_prompt}
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=text, padding=True, return_tensors="pt")
        inputs = inputs.to(device)
        with torch.no_grad():
            with torch.amp.autocast('cuda', dtype=dtype):
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
        generated_text = processor.decode(output_ids[0], skip_special_tokens=True)
        if "assistant" in generated_text.lower():
            parts = generated_text.split("assistant")
            if len(parts) > 1:
                generated_text = parts[-1].strip()
        return generated_text
    except KeyboardInterrupt:
        print("\n⚠️ Inference interrupted by user. Returning to prompt.")
        return None


def batch_extract(
    processor,
    model,
    directory: Path,
    context_manager: ContextManager,
    dtype: torch.dtype,
    device: str,
    skip_existing: bool = True,
) -> None:
    """Batch process images from directory with progress tracking."""
    
    total_images = count_images(directory)
    if total_images == 0:
        logger.warning(f"⚠️ No supported images found in {directory}")
        logger.info(f"Supported formats: {CONFIG['supported_formats']}")
        return
    
    logger.info(f"\n{'='*60}")
    logger.info(f"📁 Processing {total_images} images from: {directory}")
    logger.info(f"{'='*60}\n")
    
    extraction_query = "Extract all text visible in this image. Be comprehensive and preserve formatting."
    
    processed = 0
    skipped = 0
    errors = 0
    last_logged_pct = 0
    
    interrupted = False
    
    try:
        with tqdm(total=total_images, desc="Processing", unit="img", 
                  bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]") as pbar:
            
            for image_path in stream_images(directory):
                filename = image_path.name
                
                # Skip if already processed
                if skip_existing and filename in context_manager.data:
                    pbar.set_postfix_str(f"⏭️ {filename[:20]}... (cached)")
                    skipped += 1
                    pbar.update(1)
                    continue
                
                pbar.set_postfix_str(f"🔄 {filename[:20]}...")
                
                try:
                    start_time = time.time()
                    
                    # Optimize image
                    image, original_size, processed_size = optimize_image(
                        image_path, CONFIG["max_image_size"]
                    )
                    
                    # Extract text
                    extracted_text = infer_image(
                        processor, model, image, extraction_query,
                        dtype, device, CONFIG["max_new_tokens"]
                    )
                    
                    extraction_time = time.time() - start_time
                    
                    # Store result
                    data = ExtractedData(
                        filename=filename,
                        filepath=str(image_path),
                        extracted_text=extracted_text,
                        original_size=original_size,
                        processed_size=processed_size,
                        extraction_time=extraction_time,
                        timestamp=datetime.now().isoformat(),
                    )
                    context_manager.add(data)
                    
                    processed += 1
                    pbar.set_postfix_str(f"✅ {filename[:20]}... ({extraction_time:.1f}s)")
                    
                    # Log progress every 10%
                    current_pct = int((processed + skipped) / total_images * 100)
                    if current_pct >= last_logged_pct + 10:
                        last_logged_pct = (current_pct // 10) * 10
                        logger.info(f"📊 Progress: {last_logged_pct}% ({processed} processed, {skipped} cached)")
                    
                    # Clear CUDA cache periodically
                    if processed % 5 == 0:
                        torch.cuda.empty_cache()
                    
                except KeyboardInterrupt:
                    raise  # Re-raise to outer handler
                except Exception as e:
                    logger.error(f"❌ Error processing {filename}: {e}")
                    errors += 1
                    pbar.set_postfix_str(f"❌ {filename[:20]}...")
                
                pbar.update(1)
                
    except KeyboardInterrupt:
        interrupted = True
        print("\n\n⚠️ Interrupted! Saving progress...")
    
    # Save context after batch
    context_manager.save_context()
    
    logger.info(f"\n{'='*60}")
    if interrupted:
        logger.info(f"⚠️ Batch Processing Interrupted")
    else:
        logger.info(f"📊 Batch Processing Complete")
    logger.info(f"{'='*60}")
    logger.info(f"✅ Processed: {processed}")
    logger.info(f"⏭️ Skipped (cached): {skipped}")
    logger.info(f"❌ Errors: {errors}")
    logger.info(f"💾 Context saved to: {context_manager.context_file}")
    if interrupted:
        remaining = total_images - processed - skipped - errors
        logger.info(f"⏸️ Remaining: {remaining} (resume with 'batch {directory}')")
    logger.info(f"{'='*60}\n")


def interactive_qa(
    processor,
    model,
    context_manager: ContextManager,
    dtype: torch.dtype,
    device: str,
) -> None:
    """Interactive Q&A session over extracted data."""
    if not context_manager.data:
        logger.warning("⚠️ No extracted data available. Run batch extraction first.")
        return
    print(f"\n{'='*60}")
    print(f"💬 Interactive Q&A Mode")
    print(f"{'='*60}")
    print(f"📚 Context: {len(context_manager.data)} documents loaded")
    print(f"Commands: 'quit' to exit, 'list' to show files, 'clear' to reset context")
    print(f"{'='*60}\n")
    interrupted = False
    while True:
        try:
            query = input("❓ Your question: ").strip()
            interrupted = False
        except EOFError:
            print("\n👋 Goodbye!")
            break
        except KeyboardInterrupt:
            print("\n(Interrupted. Type 'exit' or 'quit' to leave, or press Enter to continue.)")
            interrupted = True
            continue
        if interrupted and query.lower() in ("exit", "quit", "q"):
            print("👋 Goodbye!")
            break
        if interrupted:
            interrupted = False
            continue
        if not query:
            continue
        if query.lower() in ('quit', 'exit', 'q'):
            print("👋 Goodbye!")
            break
        if query.lower() == 'list':
            print("\n📁 Extracted files:")
            for i, (filename, data) in enumerate(context_manager.data.items(), 1):
                preview = data.extracted_text[:50].replace('\n', ' ')
                print(f"  {i}. {filename} - {preview}...")
            print()
            continue
        if query.lower() == 'clear':
            context_manager.clear()
            print("🗑️ Context cleared\n")
            continue
        if query.lower() == 'show':
            print("\n📄 Full extracted content:")
            for filename, data in context_manager.data.items():
                print(f"\n--- {filename} ---")
                print(data.extracted_text)
            print()
            continue
        # Get context and answer
        context = context_manager.get_context_summary()
        
        print("🤔 Thinking...", end=" ", flush=True)
        start_time = time.time()
        
        try:
            answer = infer_with_context(
                processor, model, query, context,
                dtype, device, max_new_tokens=CONFIG["max_qa_tokens"]
            )
            elapsed = time.time() - start_time
            print(f"({elapsed:.1f}s)")
            print(f"\n💡 Answer:\n{answer}\n")
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


def extract_single_image(
    processor,
    model,
    image_path: Path,
    context_manager: ContextManager,
    dtype: torch.dtype,
    device: str,
) -> str:
    """Extract text from a single image."""
    
    logger.info(f"\n{'='*60}")
    logger.info(f"📄 Extracting text from: {image_path}")
    logger.info(f"{'='*60}\n")
    
    start_time = time.time()
    logger.info(f"\n")

    image, original_size, processed_size = optimize_image(
        image_path, CONFIG["max_image_size"]
    )
    
    if original_size != processed_size:
        logger.info(f"📐 Resized: {original_size} → {processed_size}")
    
    extraction_query = "Extract all text visible in this image. Be comprehensive and preserve formatting."
    extracted_text = infer_image(
        processor, model, image, extraction_query,
        dtype, device, CONFIG["max_new_tokens"]
    )
    
    extraction_time = time.time() - start_time
    
    # Store in context
    data = ExtractedData(
        filename=image_path.name,
        filepath=str(image_path),
        extracted_text=extracted_text,
        original_size=original_size,
        processed_size=processed_size,
        extraction_time=extraction_time,
        timestamp=datetime.now().isoformat(),
    )
    context_manager.add(data)
    context_manager.save_context()
    
    return extracted_text


# Legacy function for backwards compatibility
def infer(
    processor,
    model,
    image_path: str,
    query: str,
    dtype: torch.dtype,
    device: str,
    max_new_tokens: int = 256,
    max_image_size: int = 672,
):
    """Run inference on image file path (legacy interface)."""
    image, _, _ = optimize_image(Path(image_path), max_image_size)
    return infer_image(processor, model, image, query, dtype, device, max_new_tokens)


def interactive_session(
    processor,
    model,
    context_manager: ContextManager,
    dtype: torch.dtype,
    device: str,
) -> None:
    """Main interactive session - keeps model in memory until exit."""
    print(f"\n{'='*60}")
    print(f"🚀 Qwen2.5-VL-3B Interactive Session")
    print(f"{'='*60}")
    print(f"📚 Context: {len(context_manager.data)} documents loaded")
    print(f"\nCommands:")
    print(f"  scan <dir>      - List all images in directory")
    print(f"  extract <path>  - Extract text from single image")
    print(f"  batch <dir>     - Batch process directory")
    print(f"  ask <question>  - Ask question about extracted data")
    print(f"  list            - Show extracted files in context")
    print(f"  show            - Show all extracted content")
    print(f"  clear           - Clear context")
    print(f"  status          - Show memory/context status")
    print(f"  help            - Show this help")
    print(f"  exit/quit       - Exit and unload model")
    print(f"{'='*60}\n")
    interrupted = False
    while True:
        try:
            user_input = input(">>> ").strip()
            interrupted = False
        except (EOFError):
            print("\n👋 Goodbye!")
            break
        except KeyboardInterrupt:
            print("\n(Interrupted. Type 'exit' or 'quit' to leave, or press Enter to continue.)")
            interrupted = True
            continue
        if interrupted and user_input.lower() in ("exit", "quit", "q"):
            print("👋 Goodbye!")
            break
        if interrupted:
            interrupted = False
            continue
        if not user_input:
            continue
        # Parse command
        parts = user_input.split(maxsplit=1)
        command = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""
        
        # Exit commands
        if command in ('exit', 'quit', 'q'):
            print("👋 Goodbye!")
            break
        
        # Help
        elif command == 'help':
            print(f"\nCommands:")
            print(f"  scan <dir>      - List all images in directory")
            print(f"  extract <path>  - Extract text from single image")
            print(f"  batch <dir>     - Batch process directory")
            print(f"  ask <question>  - Ask question about extracted data")
            print(f"  list            - Show extracted files in context")
            print(f"  show            - Show all extracted content")
            print(f"  clear           - Clear context")
            print(f"  status          - Show memory/context status")
            print(f"  exit/quit       - Exit and unload model\n")
        
        # Status
        elif command == 'status':
            print(f"\n📊 Status:")
            print(f"  Context entries: {len(context_manager.data)}")
            print(f"  VRAM allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
            print(f"  Peak VRAM: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
            print(f"  Context file: {context_manager.context_file}\n")
        
        # Scan directory
        elif command == 'scan':
            if not arg:
                print("❌ Usage: scan <directory>\n")
                continue
            
            dir_path = Path(arg)
            if not dir_path.exists() or not dir_path.is_dir():
                print(f"❌ Directory not found: {dir_path}\n")
                continue
            
            files = scan_directory(dir_path)
            if not files:
                print(f"📭 No supported images found in {dir_path}")
                print(f"   Supported formats: {', '.join(CONFIG['supported_formats'])}\n")
                continue
            
            total_size = sum(size for _, size in files)
            cached = sum(1 for path, _ in files if path.name in context_manager.data)
            
            print(f"\n📁 Images in {dir_path}")
            print(f"{'='*60}")
            print(f"{'#':<4} {'Filename':<35} {'Size':>10} {'Status':>8}")
            print(f"{'-'*60}")
            
            for i, (path, size) in enumerate(files, 1):
                status = "✓" if path.name in context_manager.data else ""
                print(f"{i:<4} {path.name[:35]:<35} {format_size(size):>10} {status:>8}")
            
            print(f"{'-'*60}")
            print(f"📊 Total: {len(files)} files, {format_size(total_size)}")
            if cached:
                print(f"✅ Cached: {cached}/{len(files)} already processed")
            print(f"{'='*60}\n")
        
        # List files
        elif command == 'list':
            if not context_manager.data:
                print("📭 No files in context\n")
            else:
                print(f"\n📁 Extracted files ({len(context_manager.data)}):")
                for i, (filename, data) in enumerate(context_manager.data.items(), 1):
                    preview = data.extracted_text[:50].replace('\n', ' ')
                    print(f"  {i}. {filename} - {preview}...")
                print()
        
        # Show all content
        elif command == 'show':
            if not context_manager.data:
                print("📭 No files in context\n")
            else:
                print("\n📄 Full extracted content:")
                for filename, data in context_manager.data.items():
                    print(f"\n{'='*40}")
                    print(f"📄 {filename}")
                    print(f"{'='*40}")
                    print(data.extracted_text)
                print()
        
        # Clear context
        elif command == 'clear':
            context_manager.clear()
            print("🗑️ Context cleared\n")
        
        # Extract single image
        elif command == 'extract':
            if not arg:
                print("❌ Usage: extract <image_path>\n")
                continue
            
            image_path = Path(arg)
            if not image_path.exists():
                print(f"❌ Image not found: {image_path}\n")
                continue
            
            print(f"🔄 Extracting from {image_path.name}...", end=" ", flush=True)
            start_time = time.time()
            
            try:
                result = extract_single_image(
                    processor, model, image_path, context_manager,
                    dtype, device
                )
                elapsed = time.time() - start_time
                print(f"✅ ({elapsed:.1f}s)")
                print(f"\n{result}\n")
            except Exception as e:
                print(f"❌ Error: {e}\n")
        
        # Batch process directory
        elif command == 'batch':
            if not arg:
                print("❌ Usage: batch <directory>\n")
                continue
            
            dir_path = Path(arg)
            if not dir_path.exists() or not dir_path.is_dir():
                print(f"❌ Directory not found: {dir_path}\n")
                continue
            
            batch_extract(
                processor, model, dir_path, context_manager,
                dtype, device, skip_existing=True
            )
        
        # Ask question
        elif command == 'ask':
            if not arg:
                print("❌ Usage: ask <your question>\n")
                continue
            
            if not context_manager.data:
                print("⚠️ No context available. Extract images first with 'extract' or 'batch'\n")
                continue
            
            context = context_manager.get_context_summary()
            print("🤔 Thinking...", end=" ", flush=True)
            start_time = time.time()
            
            try:
                answer = infer_with_context(
                    processor, model, arg, context,
                    dtype, device, max_new_tokens=CONFIG["max_qa_tokens"]
                )
                elapsed = time.time() - start_time
                print(f"({elapsed:.1f}s)")
                print(f"\n💡 {answer}\n")
            except Exception as e:
                print(f"❌ Error: {e}\n")
        
        # Force batch (reprocess)
        elif command == 'force':
            if not arg:
                print("❌ Usage: force <directory>\n")
                continue
            
            dir_path = Path(arg)
            if not dir_path.exists() or not dir_path.is_dir():
                print(f"❌ Directory not found: {dir_path}\n")
                continue
            
            batch_extract(
                processor, model, dir_path, context_manager,
                dtype, device, skip_existing=False  # Force reprocess
            )
        
        # Unknown command - treat as question
        else:
            # If it looks like a path, try to extract
            potential_path = Path(user_input)
            if potential_path.exists() and potential_path.is_file():
                print(f"🔄 Extracting from {potential_path.name}...", end=" ", flush=True)
                start_time = time.time()
                try:
                    result = extract_single_image(
                        processor, model, potential_path, context_manager,
                        dtype, device
                    )
                    elapsed = time.time() - start_time
                    print(f"✅ ({elapsed:.1f}s)")
                    print(f"\n{result}\n")
                except Exception as e:
                    print(f"❌ Error: {e}\n")
            elif context_manager.data:
                # Treat as a question
                context = context_manager.get_context_summary()
                print("🤔 Thinking...", end=" ", flush=True)
                start_time = time.time()
                try:
                    answer = infer_with_context(
                        processor, model, user_input, context,
                        dtype, device, max_new_tokens=CONFIG["max_qa_tokens"]
                    )
                    elapsed = time.time() - start_time
                    print(f"({elapsed:.1f}s)")
                    print(f"\n💡 {answer}\n")
                except Exception as e:
                    print(f"❌ Error: {e}\n")
            else:
                print(f"❓ Unknown command: {command}")
                print("Type 'help' for available commands\n")


def main():
    parser = argparse.ArgumentParser(
        description="Qwen2.5-VL-3B: Batch extract and Q&A on images",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Start interactive session (recommended)
  python inference.py

  # Extract from single image then stay interactive
  python inference.py --image photo.jpg

  # Batch process a directory then stay interactive
  python inference.py --dir ./images

  # Batch process and start Q&A mode
  python inference.py --dir ./images --qa

  # One-shot: process and exit (no interactive)
  python inference.py --dir ./images --no-interactive

  # Clear context and reprocess
  python inference.py --dir ./images --force
        """
    )
    
    # Input options
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument("--image", type=str, help="Path to single image file")
    input_group.add_argument("--dir", type=str, help="Directory of images to batch process")
    
    # Processing options
    parser.add_argument("--qa", action="store_true", help="Start in Q&A mode (legacy)")
    parser.add_argument("--force", action="store_true", help="Reprocess even if cached")
    parser.add_argument("--clear", action="store_true", help="Clear existing context before processing")
    parser.add_argument("--no-interactive", action="store_true", help="Exit after processing (no interactive session)")
    
    # Query options
    parser.add_argument("--query", type=str, help="Single question to ask (exits after answering)")
    
    # Legacy options
    parser.add_argument("--task", type=str, choices=["extract", "qa"], help="(Legacy) Task type")
    
    args = parser.parse_args()

    # Initialize context manager
    context_manager = ContextManager()
    
    if args.clear:
        context_manager.clear()

    # Initialize model (always, unless just clearing)
    if args.clear and not (args.image or args.dir or args.qa or args.query):
        print("🗑️ Context cleared")
        return

    # Get context file size if exists
    context_file_path = Path(os.environ.get("CONTEXT_FILE", CONFIG["context_file"]))
    context_size_mb = f"{context_file_path.stat().st_size / 1024 / 1024:.2f}" if context_file_path.exists() else "0.00"
    
    logger.info("")
    logger.info("=" * 60)
    logger.info("🚀 Starting Qwen2.5-VL-3B OCR + Q&A")
    logger.info("-" * 60)
    logger.info(f"📦 Model      : {CONFIG['model_id']}")
    logger.info(f"🔧 Dtype      : {CONFIG['dtype']}")
    logger.info(f"📏 Max Image  : {CONFIG['max_image_size']}px")
    logger.info(f"📝 Max Tokens : {CONFIG['max_new_tokens']} (extract) / {CONFIG['max_qa_tokens']} (Q&A)")
    logger.info("-" * 60)
    logger.info(f"📁 Log file   : {log_file}")
    logger.info(f"📄 Context    : {context_file_path} ({context_size_mb} MB)")
    logger.info("=" * 60)
    
    processor, model = setup_model(
        CONFIG["model_id"], CONFIG["dtype"], CONFIG["device"]
    )

    # Process single image if specified
    if args.image:
        image_path = Path(args.image)
        if not image_path.exists():
            logger.error(f"❌ Image not found: {image_path}")
            return
        
        result = extract_single_image(
            processor, model, image_path, context_manager,
            CONFIG["dtype"], CONFIG["device"]
        )
        
        print(f"\n{'='*60}")
        print("✅ EXTRACTED TEXT")
        print(f"{'='*60}")
        print(result)
        print(f"{'='*60}\n")

    # Batch process directory if specified
    if args.dir:
        dir_path = Path(args.dir)
        if not dir_path.exists() or not dir_path.is_dir():
            logger.error(f"❌ Directory not found: {dir_path}")
            return
        
        batch_extract(
            processor, model, dir_path, context_manager,
            CONFIG["dtype"], CONFIG["device"],
            skip_existing=not args.force
        )

    # Single query mode (one-shot, exits after)
    if args.query:
        if context_manager.data:
            context = context_manager.get_context_summary()
            answer = infer_with_context(
                processor, model, args.query, context,
                CONFIG["dtype"], CONFIG["device"],
                max_new_tokens=CONFIG["max_qa_tokens"]
            )
            print(f"\n💡 Answer:\n{answer}\n")
        else:
            logger.warning("⚠️ No context available. Process images first with --dir or --image")
        
        if args.no_interactive:
            return

    # Exit if --no-interactive specified
    if args.no_interactive:
        logger.info(f"\n{'='*60}")
        logger.info(f"📊 Session Summary")
        logger.info(f"{'='*60}")
        logger.info(f"Peak VRAM: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
        logger.info(f"Context entries: {len(context_manager.data)}")
        logger.info(f"{'='*60}")
        return

    # Start interactive session (model stays loaded)
    if args.qa:
        # Legacy Q&A mode
        interactive_qa(
            processor, model, context_manager,
            CONFIG["dtype"], CONFIG["device"]
        )
    else:
        # New full interactive session
        interactive_session(
            processor, model, context_manager,
            CONFIG["dtype"], CONFIG["device"]
        )

    # Performance summary on exit
    logger.info(f"\n{'='*60}")
    logger.info(f"📊 Session Summary")
    logger.info(f"{'='*60}")
    logger.info(f"Peak VRAM: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    logger.info(f"Context entries: {len(context_manager.data)}")
    logger.info(f"Log saved to: {log_file}")
    logger.info(f"{'='*60}")


if __name__ == "__main__":
    main()
