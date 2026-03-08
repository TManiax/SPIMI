# -------------------------------------------------------------
# AUTHOR: Bryce Jimenez Stone
# FILENAME: SPIMI_index.py
# SPECIFICATION: Implementation of SPIMI-based inverted index construction
# FOR: CS 5180- Assignment #2
# TIME SPENT: 3 hours
# -----------------------------------------------------------*/

# importing required libraries
import pandas as pd
import heapq
from sklearn.feature_extraction.text import CountVectorizer
import os

# -----------------------------
# PARAMETERS
# -----------------------------
INPUT_PATH = "corpus.tsv"  # Adjust path as needed
BLOCK_SIZE = 100
NUM_BLOCKS = 10

READ_BUFFER_LINES_PER_FILE = 100
WRITE_BUFFER_LINES = 500


# ---------------------------------------------------------
# 1) READ FIRST BLOCK OF 100 DOCUMENTS USING PANDAS
# ---------------------------------------------------------
# Use pandas.read_csv with chunksize=100.
# Each chunk corresponds to one memory block.
# Convert docIDs like "D0001" to integers.
# ---------------------------------------------------------
def read_block(chunk):
    """
    Convert a pandas chunk to list of (doc_id, text) with integer doc_ids.
    """
    documents = []
    for _, row in chunk.iterrows():
        doc_id_str = row.iloc[0]  # First column is doc_id
        text = row.iloc[1]  # Second column is text

        # Convert D0001 format to integer (remove 'D' and convert)
        doc_id = int(doc_id_str[1:])
        documents.append((doc_id, text))

    return documents


# ---------------------------------------------------------
# 2) BUILD PARTIAL INDEX (SPIMI STYLE) FOR CURRENT BLOCK
# ---------------------------------------------------------
# - Use CountVectorizer(stop_words='english')
# - Fit and transform the 100 documents
# - Reconstruct binary postings lists from the sparse matrix
# - Store postings in a dictionary: term -> set(docIDs)
# ---------------------------------------------------------
def build_partial_index(documents):
    """
    Build a binary inverted index for a block of documents.
    Returns: dict term -> sorted list of docIDs
    """
    # Extract texts and doc_ids
    texts = [doc[1] for doc in documents]
    doc_ids = [doc[0] for doc in documents]

    # Initialize CountVectorizer with English stopwords
    vectorizer = CountVectorizer(stop_words='english')

    # Create term-document matrix
    X = vectorizer.fit_transform(texts)

    # Get feature names (terms)
    terms = vectorizer.get_feature_names_out()

    # Initialize index dictionary
    index = {}

    # Convert sparse matrix to postings lists
    # X is a sparse matrix where rows are documents, columns are terms
    for term_idx, term in enumerate(terms):
        # Find which documents contain this term
        doc_col = X.getcol(term_idx)

        # Get indices where term appears (non-zero entries)
        doc_indices = doc_col.nonzero()[0]

        if len(doc_indices) > 0:
            # Convert to actual doc_ids
            postings = [doc_ids[idx] for idx in doc_indices]

            # Sort postings (they should already be in order from doc_ids)
            postings.sort()

            # Store in index
            index[term] = postings

    return index


# ---------------------------------------------------------
# 3) FLUSH PARTIAL INDEX TO DISK
# ---------------------------------------------------------
# - Sort terms lexicographically
# - Sort postings lists (ascending docID)
# - Write to: block_1.txt, block_2.txt, ..., block_10.txt
# - Format: term:docID1,docID2,docID3
# ---------------------------------------------------------
def flush_index_to_disk(index, block_num):
    """
    Write the index for a block to disk.
    """
    filename = f"block_{block_num}.txt"

    with open(filename, 'w', encoding='utf-8') as f:
        # Sort terms lexicographically
        for term in sorted(index.keys()):
            # Get sorted postings (they should already be sorted)
            postings = index[term]

            # Format: term:docID1,docID2,docID3
            line = f"{term}:{','.join(map(str, postings))}\n"
            f.write(line)


# ---------------------------------------------------------
# 4) REPEAT STEPS 1–3 FOR ALL 10 BLOCKS
# ---------------------------------------------------------
# - Continue reading next 100-doc chunks
# - After processing each block, flush to disk
# - Do NOT keep previous blocks in memory
# ---------------------------------------------------------
def process_all_blocks():
    """
    Process all blocks using pandas chunks.
    """
    # Read the TSV file in chunks of 100 documents
    chunk_iter = pd.read_csv(INPUT_PATH, sep='\t', header=None,
                             chunksize=BLOCK_SIZE, encoding='utf-8')

    block_num = 1
    for chunk in chunk_iter:
        if block_num > NUM_BLOCKS:
            break

        print(f"Processing block {block_num}...")

        # Read block
        documents = read_block(chunk)

        # Build partial index
        index = build_partial_index(documents)

        # Flush to disk
        flush_index_to_disk(index, block_num)

        print(f"Block {block_num} complete: {len(index)} terms")

        block_num += 1

    return block_num - 1  # Return number of blocks processed


# ---------------------------------------------------------
# 5) FINAL MERGE PHASE
# ---------------------------------------------------------
# After all block files are created:
# - Open block_1.txt ... block_10.txt simultaneously
# ---------------------------------------------------------
def initialize_read_buffers(num_blocks, buffer_size):
    """
    Initialize file handles and buffers for each block file.
    Returns: list of file objects and list of buffers
    """
    files = []
    buffers = []

    for i in range(1, num_blocks + 1):
        filename = f"block_{i}.txt"
        if os.path.exists(filename):
            f = open(filename, 'r', encoding='utf-8')
            files.append(f)
            buffers.append([])  # Empty buffer initially
        else:
            print(f"Warning: {filename} not found")
            files.append(None)
            buffers.append([])

    return files, buffers


# ---------------------------------------------------------
# 6) INITIALIZE READ BUFFERS
# ---------------------------------------------------------
# For each block file:
# - Read up to READ_BUFFER_LINES_PER_FILE lines
# - Parse each line into (term, postings_list)
# - Store in a per-file buffer
# ---------------------------------------------------------
def parse_line(line):
    """
    Parse a line in format "term:docID1,docID2,docID3"
    Returns: (term, postings_list)
    """
    line = line.strip()
    if not line:
        return None, None

    parts = line.split(':', 1)
    if len(parts) != 2:
        return None, None

    term = parts[0]
    postings_str = parts[1]

    if postings_str:
        postings = [int(doc_id) for doc_id in postings_str.split(',')]
    else:
        postings = []

    return term, postings


def refill_buffer(file_obj, buffer, buffer_size):
    """
    Read up to buffer_size lines from file into buffer.
    Each buffer entry is (term, postings_list)
    """
    buffer.clear()
    lines_read = 0

    while lines_read < buffer_size:
        line = file_obj.readline()
        if not line:  # EOF
            break

        term, postings = parse_line(line)
        if term is not None:
            buffer.append((term, postings))
            lines_read += 1


# ---------------------------------------------------------
# 7) INITIALIZE MIN-HEAP (OR SORTED STRUCTURE)
# ---------------------------------------------------------
# - Push the first term from each buffer into a min-heap
# - Heap elements: (term, file_index)
# ---------------------------------------------------------
def initialize_heap(buffers):
    """
    Create min-heap with first term from each non-empty buffer.
    Returns: heap and list of current positions in buffers
    """
    heap = []
    positions = [0] * len(buffers)

    for i, buffer in enumerate(buffers):
        if buffer and len(buffer) > 0:
            term, _ = buffer[0]
            heapq.heappush(heap, (term, i))

    return heap, positions


# ---------------------------------------------------------
# 8) MERGE LOOP
# ---------------------------------------------------------
# While heap is not empty:
#   1. Pop smallest term
#   2. Collect all buffers whose current term matches
#   3. Merge postings lists (sorted + deduplicated)
#   4. Advance corresponding buffer pointers
#   5. If a buffer is exhausted, read next 100 lines (if available)
# ---------------------------------------------------------
def merge_all_blocks(num_blocks, write_buffer_limit):
    """
    Merge all block files into final_index.txt
    """
    # Initialize files and buffers
    files, buffers = initialize_read_buffers(num_blocks, READ_BUFFER_LINES_PER_FILE)

    # Fill buffers initially
    for i, file_obj in enumerate(files):
        if file_obj:
            refill_buffer(file_obj, buffers[i], READ_BUFFER_LINES_PER_FILE)

    # Initialize heap
    heap, positions = initialize_heap(buffers)

    # Initialize write buffer
    write_buffer = []

    # Output file
    output_file = open("final_index.txt", 'w', encoding='utf-8')

    # Merge loop
    while heap:
        # Pop smallest term
        current_term, file_idx = heapq.heappop(heap)

        # Collect all files with this term
        matching_indices = [file_idx]

        # Check if any other buffers have the same term
        while heap and heap[0][0] == current_term:
            _, idx = heapq.heappop(heap)
            matching_indices.append(idx)

        # Merge postings from all matching buffers
        all_postings = []
        for idx in matching_indices:
            buffer = buffers[idx]
            pos = positions[idx]

            if pos < len(buffer):
                _, postings = buffer[pos]
                all_postings.extend(postings)

        # Sort and deduplicate postings
        merged_postings = sorted(set(all_postings))

        # Create output line
        line = f"{current_term}:{','.join(map(str, merged_postings))}\n"
        write_buffer.append(line)

        # Flush write buffer if limit reached
        if len(write_buffer) >= write_buffer_limit:
            output_file.writelines(write_buffer)
            write_buffer.clear()

        # Advance pointers for all matching buffers
        for idx in matching_indices:
            positions[idx] += 1

            # Check if buffer needs refilling
            if positions[idx] >= len(buffers[idx]) and files[idx]:
                refill_buffer(files[idx], buffers[idx], READ_BUFFER_LINES_PER_FILE)
                positions[idx] = 0

            # Push next term from this buffer if available
            if positions[idx] < len(buffers[idx]):
                next_term, _ = buffers[idx][positions[idx]]
                heapq.heappush(heap, (next_term, idx))

    # Flush remaining write buffer
    if write_buffer:
        output_file.writelines(write_buffer)

    # Close all files
    output_file.close()
    for file_obj in files:
        if file_obj:
            file_obj.close()

    print("Merge complete: final_index.txt created")


# ---------------------------------------------------------
# 10) CLEANUP
# ---------------------------------------------------------
# - Close all open block files
# - Ensure final_index.txt is properly written
# ---------------------------------------------------------
def cleanup():
    """
    Ensure all files are properly closed (already handled in merge function)
    """
    print("Cleanup complete.")


# ---------------------------------------------------------
# MAIN EXECUTION
# ---------------------------------------------------------
def main():
    print("=" * 50)
    print("SPIMI Inverted Index Construction")
    print("=" * 50)

    # Process all blocks
    print("\n[PHASE 1] Building block indexes...")
    num_blocks = process_all_blocks()
    print(f"Completed: {num_blocks} block files created")

    # Merge all blocks
    print("\n[PHASE 2] Merging block files...")
    merge_all_blocks(num_blocks, WRITE_BUFFER_LINES)

    # Cleanup
    cleanup()

    print("\n" + "=" * 50)
    print("Process complete!")
    print("=" * 50)


if __name__ == "__main__":
    main()