from typing import List, Dict, Optional, Tuple, Any
from collections import OrderedDict
import asyncio
import time
import re
import nltk
from transformers import AutoTokenizer
import logging
from concurrent.futures import ThreadPoolExecutor


class ContextManager:
    """Enhanced Context Manager with parallel processing capabilities"""

    def __init__(
        self,
        avg_chars_per_token: int = 4,
        max_cache_size: int = 1000,
        max_parallel_chunks: int = 5,
    ):
        """
        Initialize ContextManager with configuration.

        Args:
            avg_chars_per_token (int): Average characters per token for estimation
            max_cache_size (int): Maximum size of token cache
            max_parallel_chunks (int): Maximum chunks to process in parallel
        """
        self.avg_chars_per_token = avg_chars_per_token
        self.max_cache_size = max_cache_size
        self.max_parallel_chunks = max_parallel_chunks

        # Initialize caches
        self.token_cache = OrderedDict()
        self.context_cache = OrderedDict()

        # Performance metrics
        self.metrics = {
            "token_counts": [],
            "processing_times": [],
            "cache_hits": 0,
            "cache_misses": 0,
            "parallel_operations": 0,
        }

        # Configure logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

    async def process_large_context(
        self, text: str, max_tokens: int = 2000, chunk_size: int = 1000
    ) -> List[str]:
        """
        Process large context in parallel chunks.

        Args:
            text (str): Text to process
            max_tokens (int): Maximum tokens per chunk
            chunk_size (int): Target size for each chunk

        Returns:
            List[str]: List of processed chunks
        """
        start_time = time.time()

        try:
            # Split text into semantic chunks
            chunks = await self._split_into_chunks(text, chunk_size)

            # Create processing tasks
            async def process_chunk(chunk: str, chunk_id: int) -> Dict[str, Any]:
                try:
                    processed = await self._process_single_chunk(chunk, max_tokens)
                    return {
                        "chunk_id": chunk_id,
                        "content": processed,
                        "status": "success",
                    }
                except Exception as e:
                    self.logger.error(f"Error processing chunk {chunk_id}: {str(e)}")
                    return {"chunk_id": chunk_id, "error": str(e), "status": "failed"}

            # Process chunks in batches to control memory usage
            processed_results = []
            for i in range(0, len(chunks), self.max_parallel_chunks):
                batch = chunks[i : i + self.max_parallel_chunks]
                tasks = [
                    process_chunk(chunk, i + idx) for idx, chunk in enumerate(batch)
                ]
                batch_results = await asyncio.gather(*tasks)
                processed_results.extend(batch_results)

            # Sort and combine results
            processed_chunks = []
            for result in sorted(processed_results, key=lambda x: x["chunk_id"]):
                if result["status"] == "success":
                    processed_chunks.append(result["content"])
                else:
                    self.logger.warning(
                        f"Chunk {result['chunk_id']} failed: {result.get('error')}"
                    )

            # Update metrics
            self.metrics["parallel_operations"] += 1
            self.metrics["processing_times"].append(
                ("parallel_processing", time.time() - start_time)
            )

            return processed_chunks

        except Exception as e:
            self.logger.error(f"Error in parallel processing: {str(e)}")
            raise

    async def _split_into_chunks(self, text: str, chunk_size: int) -> List[str]:
        """Split text into semantic chunks preserving context"""
        chunks = []

        # Extract and preserve code blocks
        text, code_blocks = await self._preserve_code_blocks(text)

        # Split into sentences
        sentences = nltk.sent_tokenize(text)

        current_chunk = []
        current_size = 0

        for sentence in sentences:
            sentence_size = len(sentence)
            if current_size + sentence_size > chunk_size and current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = [sentence]
                current_size = sentence_size
            else:
                current_chunk.append(sentence)
                current_size += sentence_size

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        # Restore code blocks
        chunks = await self._restore_code_blocks_to_chunks(chunks, code_blocks)

        return chunks

    async def _process_single_chunk(self, chunk: str, max_tokens: int) -> str:
        """Process a single chunk with context window management"""
        # Check cache first
        cache_key = hash(chunk)
        if cache_key in self.context_cache:
            self.metrics["cache_hits"] += 1
            return self.context_cache[cache_key]

        self.metrics["cache_misses"] += 1

        try:
            # Use character-based estimation
            estimated_tokens = len(chunk) // self.avg_chars_per_token

            if estimated_tokens > max_tokens:
                # Truncate if needed
                chunk = self._character_based_truncation(chunk, max_tokens)

            # Cache result
            self._update_cache(cache_key, chunk)

            return chunk

        except Exception as e:
            self.logger.error(f"Error processing chunk: {str(e)}")
            return self._character_based_truncation(chunk, max_tokens)

    async def _preserve_code_blocks(self, text: str) -> Tuple[str, Dict[str, str]]:
        """Extract and preserve code blocks"""
        code_blocks = {}
        placeholder_format = "CODE_BLOCK_{}"

        def replace_code_block(match):
            nonlocal code_blocks
            placeholder = placeholder_format.format(len(code_blocks))
            code_blocks[placeholder] = match.group(0)
            return placeholder

        processed_text = re.sub(r"```[\s\S]*?```", replace_code_block, text)
        return processed_text, code_blocks

    async def _restore_code_blocks_to_chunks(
        self, chunks: List[str], code_blocks: Dict[str, str]
    ) -> List[str]:
        """Restore code blocks to processed chunks"""
        restored_chunks = []
        for chunk in chunks:
            restored_chunk = chunk
            for placeholder, code in code_blocks.items():
                if placeholder in chunk:
                    restored_chunk = restored_chunk.replace(placeholder, code)
            restored_chunks.append(restored_chunk)
        return restored_chunks

    def _character_based_truncation(self, text: str, max_tokens: int) -> str:
        """Enhanced character-based truncation preserving code blocks"""
        max_chars = max_tokens * self.avg_chars_per_token

        if len(text) <= max_chars:
            return text

        # Split into lines to preserve structure
        lines = text.split("\n")
        truncated_lines = []
        current_chars = 0
        in_code_block = False
        current_block = []

        for line in lines:
            line_length = len(line) + 1  # +1 for newline

            if line.strip().startswith("```"):
                in_code_block = not in_code_block
                if not in_code_block:  # End of block
                    block_chars = sum(len(l) + 1 for l in current_block)
                    if current_chars + block_chars <= max_chars:
                        truncated_lines.extend(current_block)
                        current_chars += block_chars
                    current_block = []
                truncated_lines.append(line)
                current_chars += line_length
                continue

            if in_code_block:
                current_block.append(line)
            else:
                if current_chars + line_length > max_chars:
                    break
                truncated_lines.append(line)
                current_chars += line_length

        return "\n".join(truncated_lines)

    def _update_cache(self, key: Any, value: str):
        """Update cache with size management"""
        self.context_cache[key] = value
        if len(self.context_cache) > self.max_cache_size:
            self.context_cache.popitem(last=False)

    def get_metrics(self) -> Dict[str, Any]:
        """Get performance metrics"""
        avg_time = 0
        if self.metrics["processing_times"]:
            total_time = sum(t for _, t in self.metrics["processing_times"])
            avg_time = total_time / len(self.metrics["processing_times"])

        return {
            "cache_hits": self.metrics["cache_hits"],
            "cache_misses": self.metrics["cache_misses"],
            "parallel_operations": self.metrics["parallel_operations"],
            "average_processing_time": avg_time,
        }

    async def manage_context_window(
        self, prompt: str, context: str, max_tokens: int = 2000
    ) -> str:
        """
        Manage context window with parallel processing for large contexts.

        Args:
            prompt (str): The prompt text
            context (str): The context text
            max_tokens (int): Maximum allowed tokens

        Returns:
            str: Processed context
        """
        # For large contexts, use parallel processing
        if len(context) > 10000:  # Threshold for parallel processing
            chunks = await self.process_large_context(context, max_tokens)
            return "\n".join(chunks)

        # For smaller contexts, use regular processing
        try:
            # Estimate prompt tokens
            prompt_tokens = len(prompt) // self.avg_chars_per_token
            available_tokens = max_tokens - prompt_tokens - 500  # Buffer

            if available_tokens <= 0:
                return ""

            # Estimate context tokens
            context_tokens = len(context) // self.avg_chars_per_token

            if context_tokens > available_tokens:
                return self._character_based_truncation(context, available_tokens)

            return context

        except Exception as e:
            self.logger.error(f"Error in context window management: {str(e)}")
            return self._character_based_truncation(context, max_tokens)
