import pandas as pd
import numpy as np
from functools import reduce, partial
from typing import List, Tuple, Dict, Callable
import re
import unicodedata
from collections import defaultdict
import math


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize('NFKD', text)


def remove_urls_emails(text: str) -> str:
    text = re.sub(r'http\S+|www.\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    return text


def remove_special_chars(text: str) -> str:
    text = re.sub(r'[#@]', '', text)
    return text


def remove_extra_whitespace(text: str) -> str:
    return ' '.join(text.split())


def lowercase_text(text: str) -> str:
    return text.lower()


def remove_duplicate_words(text: str) -> str:
    words = text.split()
    unique_words = []
    for word in words:
        if not unique_words or word != unique_words[-1]:
            unique_words.append(word)
    return ' '.join(unique_words)


def preprocess_text(text: str) -> str:
    if pd.isna(text) or text == '':
        return ''
    
    text = str(text)
    pipeline = [
        normalize_unicode,
        remove_urls_emails,
        remove_special_chars,
        remove_extra_whitespace,
        lowercase_text,
        remove_duplicate_words,
        remove_extra_whitespace
    ]
    
    return reduce(lambda t, func: func(t), pipeline, text)


def batch_preprocess(texts: List[str]) -> List[str]:
    return list(map(preprocess_text, texts))


def tokenize_text(text: str, ngram_range: Tuple[int, int] = (1, 2)) -> List[str]:
    words = text.split()
    tokens = []
    
    for n in range(ngram_range[0], ngram_range[1] + 1):
        for i in range(len(words) - n + 1):
            token = ' '.join(words[i:i+n])
            tokens.append(token)
    
    return tokens


def build_vocabulary(all_texts: List[str], ngram_range: Tuple[int, int] = (1, 2)) -> Dict[str, int]:
    vocab = defaultdict(int)
    
    for text in all_texts:
        tokens = tokenize_text(text, ngram_range)
        for token in set(tokens):
            vocab[token] += 1
    
    return {token: idx for idx, (token, _) in enumerate(sorted(vocab.items(), key=lambda x: -x[1])[:5000])}


def compute_tf(text: str, vocab: Dict[str, int], ngram_range: Tuple[int, int] = (1, 2)) -> Dict[int, float]:
    tokens = tokenize_text(text, ngram_range)
    token_counts = defaultdict(int)
    
    for token in tokens:
        if token in vocab:
            token_counts[vocab[token]] += 1
    
    total = len(tokens)
    return {idx: count / total if total > 0 else 0 for idx, count in token_counts.items()}


def compute_idf(all_texts: List[str], vocab: Dict[str, int], ngram_range: Tuple[int, int] = (1, 2)) -> Dict[int, float]:
    doc_count = len(all_texts)
    doc_frequency = defaultdict(int)
    
    for text in all_texts:
        tokens = set(tokenize_text(text, ngram_range))
        for token in tokens:
            if token in vocab:
                doc_frequency[vocab[token]] += 1
    
    return {idx: math.log(doc_count / (1 + count)) for idx, count in doc_frequency.items()}


def compute_tfidf_vector(text: str, vocab: Dict[str, int], idf: Dict[int, float], ngram_range: Tuple[int, int] = (1, 2)) -> Dict[int, float]:
    tf = compute_tf(text, vocab, ngram_range)
    return {idx: tf.get(idx, 0) * idf.get(idx, 0) for idx in set(list(tf.keys()) + list(idf.keys()))}


def dict_to_dense_vector(vec_dict: Dict[int, float], vocab_size: int) -> np.ndarray:
    vec = np.zeros(vocab_size)
    for idx, val in vec_dict.items():
        if idx < vocab_size:
            vec[idx] = val
    return vec


def cosine_similarity_vectors(vec1: np.ndarray, vec2: np.ndarray) -> float:
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return float(dot_product / (norm1 * norm2))



def token_overlap_similarity(text1: str, text2: str) -> float:
    tokens1 = set(text1.split())
    tokens2 = set(text2.split())
    
    if not tokens1 and not tokens2:
        return 1.0
    if not tokens1 or not tokens2:
        return 0.0
    
    intersection = len(tokens1 & tokens2)
    union = len(tokens1 | tokens2)
    
    return intersection / union if union > 0 else 0.0


def levenshtein_distance(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    
    if len(s2) == 0:
        return len(s1)
    
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    
    return previous_row[-1]


def levenshtein_similarity(s1: str, s2: str) -> float:
    max_len = max(len(s1), len(s2))
    if max_len == 0:
        return 1.0
    
    distance = levenshtein_distance(s1, s2)
    return 1.0 - (distance / max_len)



def compute_tfidf_similarity_matrix(texts: List[str]) -> np.ndarray:
    print("  Building vocabulary...")
    vocab = build_vocabulary(texts, ngram_range=(1, 2))
    
    print("  Computing IDF...")
    idf = compute_idf(texts, vocab, ngram_range=(1, 2))
    
    print("  Computing TF-IDF vectors...")
    tfidf_vectors = []
    for text in texts:
        vec_dict = compute_tfidf_vector(text, vocab, idf, ngram_range=(1, 2))
        dense_vec = dict_to_dense_vector(vec_dict, len(vocab))
        tfidf_vectors.append(dense_vec)
    
    print("  Computing similarity matrix...")
    n = len(texts)
    similarity_matrix = np.zeros((n, n))
    
    for i in range(n):
        for j in range(i, n):
            sim = cosine_similarity_vectors(tfidf_vectors[i], tfidf_vectors[j])
            similarity_matrix[i, j] = sim
            similarity_matrix[j, i] = sim
    
    return similarity_matrix


def compute_hybrid_similarity_matrix(texts: List[str]) -> np.ndarray:
    n = len(texts)
    print(f"  Computing similarity for {n} texts...")
    
    # Token overlap similarity
    print("  Computing token overlap similarity...")
    overlap_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            sim = token_overlap_similarity(texts[i], texts[j])
            overlap_matrix[i, j] = sim
            overlap_matrix[j, i] = sim
    
    # Levenshtein similarity (on shorter texts for performance)
    print("  Computing string similarity...")
    leven_matrix = np.zeros((n, n))
    for i in range(min(n, 200)):  # Limit to first 200 for performance
        for j in range(i, min(n, 200)):
            sim = levenshtein_similarity(texts[i][:100], texts[j][:100])  # Compare first 100 chars
            leven_matrix[i, j] = sim
            leven_matrix[j, i] = sim
    
    # Combine with weights
    hybrid_matrix = (0.4 * overlap_matrix) + (0.3 * leven_matrix)
    
    # Fill remaining cells with overlap similarity if not computed
    for i in range(n):
        for j in range(n):
            if hybrid_matrix[i, j] == 0 and i != j:
                hybrid_matrix[i, j] = token_overlap_similarity(texts[i], texts[j])
    
    return hybrid_matrix



def get_top_matches(
    source_idx: int,
    similarity_scores: np.ndarray,
    top_k: int = 3
) -> List[Tuple[int, float]]:
    scores = similarity_scores[source_idx].copy()
    scores[source_idx] = -1
    
    top_indices = np.argsort(scores)[::-1][:top_k]
    top_scores = scores[top_indices]
    
    return list(zip(top_indices, top_scores))


def filter_by_threshold(
    matches: List[Tuple[int, float]],
    threshold: float = 0.5
) -> List[Tuple[int, float]]:
    return [(idx, score) for idx, score in matches if score >= threshold]


def create_match_records(
    source_id: int,
    source_text: str,
    matches: List[Tuple[int, float]],
    all_ids: np.ndarray,
    all_texts: List[str]
) -> List[Dict]:
    return [
        {
            'source_id': source_id,
            'source_post_snippet': source_text,
            'matched_id': all_ids[matched_idx],
            'matched_post_snippet': all_texts[matched_idx],
            'similarity_score': round(float(score), 4)
        }
        for matched_idx, score in matches
    ]


def match_all_texts(
    ids: np.ndarray,
    texts: List[str],
    similarity_matrix: np.ndarray,
    top_k: int = 3,
    threshold: float = 0.5
) -> List[Dict]:
    all_records = []
    
    for idx in range(len(texts)):
        matches = get_top_matches(idx, similarity_matrix, top_k)
        filtered_matches = filter_by_threshold(matches, threshold)
        
        if filtered_matches:
            records = create_match_records(ids[idx], texts[idx], filtered_matches, ids, texts)
            all_records.extend(records)
    
    return all_records


def cluster_similar_texts(
    records: List[Dict],
    similarity_threshold: float = 0.75
) -> List[Dict]:
    cluster_map = {}
    cluster_counter = 0
    
    def assign_cluster(record: Dict) -> Dict:
        nonlocal cluster_counter
        source_id = record['source_id']
        
        if source_id not in cluster_map:
            cluster_map[source_id] = f"Topic_{cluster_counter}"
            cluster_counter += 1
        
        record['cluster_id'] = cluster_map[source_id]
        record['cluster_title'] = f"Similar_Posts_{cluster_map[source_id]}"
        
        return record
    
    return list(map(assign_cluster, records))



def read_excel_file(file_path: str, columns_map: Dict = None) -> pd.DataFrame:
    df = pd.read_excel(file_path, skiprows=0)
    
    if columns_map:
        df = df.rename(columns=columns_map)
    
    return df


def clean_data(df: pd.DataFrame, text_column: str = 'Content') -> pd.DataFrame:
    df = df.dropna(subset=[text_column])
    df = df[df[text_column].str.strip() != '']
    return df.reset_index(drop=True)


def extract_data_for_processing(
    df: pd.DataFrame,
    text_column: str = 'Content',
    author_column: str = 'Author'
) -> Tuple[np.ndarray, List[str], List[str]]:
    ids = np.arange(len(df))
    texts = df[text_column].tolist()
    authors = df[author_column].tolist() if author_column in df.columns else [''] * len(df)
    
    return ids, texts, authors


def save_results(results: List[Dict], output_file: str) -> None:
    df = pd.DataFrame(results)
    df.to_csv(output_file, index=False, encoding='utf-8')
    print(f"✓ Results saved to {output_file}")


def add_author_info(record: Dict, authors: List[str]) -> Dict:
    source_id = record['source_id']
    matched_id = record['matched_id']
    
    if source_id < len(authors):
        record['source_author'] = authors[source_id]
    if matched_id < len(authors):
        record['matched_author'] = authors[matched_id]
    
    return record



def run_similarity_analysis(
    file_path: str,
    output_file: str = 'C:/Users/virtu/Downloads/files (3)/similarity_matches2.csv',
    method: str = 'hybrid',
    top_k: int = 3,
    threshold: float = 0.5
) -> Dict:
    
    print("\n" + "=" * 80)
    print("SIMILAR POST TEXT MATCHING - FUNCTIONAL APPROACH")
    print("=" * 80)
    
    # Step 1: Read data
    print("\n[1] Reading Excel file...")
    column_mapping = {
        'UTTAR PRADESH POLICE': 'Platform',
        'Unnamed: 1': 'Author',
        'Unnamed: 2': 'Content',
        'Unnamed: 3': 'Date'
    }
    
    df = read_excel_file(file_path, column_mapping)
    print(f"    ✓ Loaded {len(df)} rows")
    
    # Step 2: Clean data
    print("\n[2] Cleaning data...")
    df = clean_data(df, text_column='Content')
    print(f"    ✓ Cleaned: {len(df)} valid records")
    
    # Step 3: Extract data
    print("\n[3] Extracting data for processing...")
    ids, texts, authors = extract_data_for_processing(df)
    print(f"    ✓ Extracted {len(texts)} texts")
    
    # Step 4: Preprocess texts
    print("\n[4] Preprocessing texts...")
    processed_texts = batch_preprocess(texts)
    print("    ✓ Preprocessing complete")
    
    # Step 5: Compute similarity
    print(f"\n[5] Computing similarity matrix ({method} method)...")
    
    if method == 'tfidf':
        similarity_matrix = compute_tfidf_similarity_matrix(processed_texts)
    else:  # hybrid (default and recommended)
        similarity_matrix = compute_hybrid_similarity_matrix(processed_texts)
    
    print(f"    ✓ Similarity matrix computed ({similarity_matrix.shape})")
    
    # Step 6: Find matches
    print(f"\n[6] Finding top {top_k} matches (threshold: {threshold})...")
    results = match_all_texts(ids, texts, similarity_matrix, top_k, threshold)
    print(f"    ✓ Found {len(results)} matching pairs")
    
    # Step 7: Add metadata
    print("\n[7] Adding metadata and clustering...")
    add_author = partial(add_author_info, authors=authors)
    results_with_metadata = list(map(add_author, results))
    results_with_clusters = cluster_similar_texts(results_with_metadata)
    print(f"    ✓ Added author info and cluster labels")
    
    # Step 8: Save results
    print(f"\n[8] Saving results...")
    save_results(results_with_clusters, output_file)
    
    # Step 9: Compute statistics
    print("\n[9] Computing statistics...")
    unique_authors = len(set(authors))
    stats = {
        'total_records': len(df),
        'valid_records': len(processed_texts),
        'total_matches_found': len(results_with_clusters),
        'unique_authors': unique_authors,
        'method': method,
        'top_k': top_k,
        'similarity_threshold': threshold
    }
    
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    for key, value in stats.items():
        print(f"  {key}: {value}")
    print("=" * 80)
    
    return stats



if __name__ == "__main__":
    input_file = 'C:/Users/virtu/Downloads/files (3)\MATRIX_Hierarchy_2026-03-09.xlsx'
    output_file = 'C:/Users/virtu/Downloads/files (3)/similarity_matches2.csv'
    
    stats = run_similarity_analysis(
        input_file,
        output_file,
        method='hybrid',
        top_k=5,
        threshold=0.3
    )
    
    print("\n✓ Processing complete!\n")
