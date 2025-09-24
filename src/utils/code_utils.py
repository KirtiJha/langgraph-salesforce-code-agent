import re
from typing import List, Union, Dict, Any, Optional
import dataclasses
from langchain_core.documents import Document
import numpy as np
from src.utils.logging import log_agent_step, log_state_update
from src.core.llm import LLMProvider

llm_provider = LLMProvider()
llm = llm_provider.llm
query_llm = llm_provider.query_llm
stream_llm = llm_provider.stream_llm
gen_llm = llm_provider.gen_llm


def prioritize_chunks(chunks: List[Document], max_chunks: int = 3) -> List[Document]:
    """Filter and prioritize most relevant chunks based on similarity score"""
    # Remove duplicates based on content hash
    unique_chunks = {}
    for chunk in chunks:
        content_hash = hash(chunk.page_content.strip())
        if content_hash not in unique_chunks or chunk.metadata.get(
            "similarity", 0
        ) > unique_chunks[content_hash].metadata.get("similarity", 0):
            unique_chunks[content_hash] = chunk

    # Sort unique chunks by similarity
    sorted_chunks = sorted(
        unique_chunks.values(),
        key=lambda x: x.metadata.get("similarity", 0),
        reverse=True,
    )
    return sorted_chunks[:max_chunks]


def clean_code_chunk(content: str) -> str:
    """Clean code chunks to remove unnecessary whitespace and comments"""
    # Remove multi-line comments
    content = re.sub(r"/\*[\s\S]*?\*/", "", content)
    # Remove single-line comments
    content = re.sub(r"//.*", "", content)
    # Remove @AuraEnabled and similar annotations
    content = re.sub(r"@\w+(\([^)]*\))?", "", content)
    # Remove empty lines while preserving indentation
    lines = [line for line in content.splitlines() if line.strip()]
    # Preserve proper indentation
    if lines:
        content = "\n".join(lines)
    return content


def process_document_metadata(
    docs: Union[Document, List[Document], Dict[str, List[Document]]],
) -> Union[Document, List[Document], Dict[str, List[Document]]]:
    """Process document metadata to ensure all values are serializable.

    Args:
        docs: Can be a single Document, List[Document], or Dict[str, List[Document]]

    Returns:
        Processed version of the same type as input
    """
    try:

        def process_single_metadata(metadata: Dict) -> Dict:
            """Process a single document's metadata"""
            processed = {}
            for key, value in metadata.items():
                if isinstance(value, np.float32):
                    processed[key] = float(value)
                elif isinstance(value, np.integer):
                    processed[key] = int(value)
                elif isinstance(value, np.ndarray):
                    processed[key] = value.tolist()
                else:
                    processed[key] = value
            return processed

        # Handle single document
        if isinstance(docs, Document):
            docs.metadata = process_single_metadata(docs.metadata)
            return docs

        # Handle list of documents
        elif isinstance(docs, list):
            for doc in docs:
                doc.metadata = process_single_metadata(doc.metadata)
            return docs

        # Handle dictionary of document lists
        elif isinstance(docs, dict):
            for key, value in docs.items():
                if isinstance(value, list):
                    for doc in value:
                        if isinstance(doc, Document):
                            doc.metadata = process_single_metadata(doc.metadata)
                elif isinstance(value, dict):
                    for sub_key, sub_value in value.items():
                        if isinstance(sub_value, list):
                            for doc in sub_value:
                                if isinstance(doc, Document):
                                    doc.metadata = process_single_metadata(doc.metadata)
            return docs

        else:
            raise ValueError(f"Unsupported type for metadata processing: {type(docs)}")

    except Exception as e:
        log_agent_step("Metadata Processing", f"Error in metadata processing: {str(e)}")
        return docs


def format_chunks_for_display(
    chunks: Union[List[Document], Dict[str, Any], Document], max_length: int = 200
) -> str:
    """Format chunks in a user-friendly way for display in progress messages.

    This function takes either a list of Document objects, a single Document, or a dictionary
    containing lists of Document objects and formats them into a readable summary.

    Args:
        chunks: A list of Document objects, a single Document, or a dictionary containing lists of Document objects
        max_length: Maximum length of the content to display for each chunk

    Returns:
        A formatted string containing a summary of the chunks
    """
    try:
        # Handle single document
        if isinstance(chunks, Document):
            return _format_single_document(chunks, max_length)

        # Handle list of documents
        elif isinstance(chunks, list) and all(
            isinstance(doc, Document) for doc in chunks
        ):
            return _format_document_list(chunks, max_length)

        # Handle dictionary structure (e.g., {"primary_chunks": {"js": [...], "html": [...]}, "related_chunks": {...}})
        elif isinstance(chunks, dict):
            return _format_chunks_dict(chunks, max_length)

        # Return raw string representation for other cases
        else:
            # Just return a summary count if the chunks are not in an expected format
            if isinstance(chunks, list):
                return f"Found {len(chunks)} items"
            return "Retrieved chunks processed successfully"

    except Exception as e:
        return f"Error formatting chunks: {str(e)}"


def _format_single_document(doc: Document, max_length: int) -> str:
    """Format a single document for display."""
    meta = doc.metadata
    source = meta.get("source", "unknown")
    doc_type = meta.get("type", "code")
    content_preview = doc.page_content[:max_length] + (
        "..." if len(doc.page_content) > max_length else ""
    )

    # Handle common metadata fields
    class_name = meta.get("class_name", meta.get("lwc_component", ""))
    lines_info = ""
    if "start_line" in meta and "end_line" in meta:
        lines_info = f" (lines {meta['start_line']}-{meta['end_line']})"

    return f"Source: {source}\nType: {doc_type}{' ' + class_name if class_name else ''}{lines_info}\nPreview: {content_preview}"


def _format_document_list(docs: List[Document], max_length: int) -> str:
    """Format a list of documents for display."""
    if not docs:
        return "No chunks found"

    # Group by source/type for more organized display
    by_type = {}
    for doc in docs:
        doc_type = doc.metadata.get("type", "code")
        if doc_type not in by_type:
            by_type[doc_type] = []
        by_type[doc_type].append(doc)

    # Create a summary
    summary = [f"Found {len(docs)} chunks:"]
    for doc_type, type_docs in by_type.items():
        summary.append(f"- {len(type_docs)} {doc_type} chunks")

    # Add details for up to 3 chunks
    for i, doc in enumerate(docs[:3]):
        if i > 0:
            summary.append("---")
        summary.append(_format_single_document(doc, max_length // 2))

    if len(docs) > 3:
        summary.append(f"...and {len(docs) - 3} more")

    return "\n".join(summary)


def _format_chunks_dict(chunks_dict: Dict, max_length: int) -> str:
    """Format a dictionary of chunks for display."""
    summary = ["Retrieved chunks summary:"]

    # Handle nested dictionaries like {"primary_chunks": {"js": [...], "html": [...]}}
    def process_dict(d, prefix=""):
        results = []
        for key, value in d.items():
            if isinstance(value, dict):
                sub_results = process_dict(value, f"{prefix}{key}.")
                results.extend(sub_results)
            elif isinstance(value, list):
                if value and isinstance(value[0], Document):
                    results.append(f"- {prefix}{key}: {len(value)} chunks")
                    # Add sample of the first chunk if available
                    if value:
                        doc = value[0]
                        source = doc.metadata.get("source", "unknown")
                        doc_type = doc.metadata.get("type", "unknown")
                        results.append(
                            f"  Sample ({doc_type} from {source}): {doc.page_content[:50]}..."
                            if len(doc.page_content) > 50
                            else doc.page_content
                        )
        return results

    summary.extend(process_dict(chunks_dict))

    # Count total chunks
    total = 0
    for key, value in chunks_dict.items():
        if isinstance(value, list) and value and isinstance(value[0], Document):
            total += len(value)
        elif isinstance(value, dict):
            for sub_key, sub_value in value.items():
                if (
                    isinstance(sub_value, list)
                    and sub_value
                    and isinstance(sub_value[0], Document)
                ):
                    total += len(sub_value)

    summary.insert(1, f"Total: {total} chunks")

    return "\n".join(summary)
