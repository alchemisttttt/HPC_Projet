// score.cpp : BM25 scoring of a batch of queries, in parallel with OpenMP.
//
// Python (NumPy) loads the index and prepares the queries. This function only
// does the heavy part: for every query, add up BM25 scores over the posting
// lists of its terms and keep the best k documents.
//
// Parallelism: ONE QUERY PER THREAD. The index is read-only and every thread
// has its own scores array, so there are no locks and no race conditions.
//
// The formula and the order of the operations are the same as engine.py (V1),
// so the results must match V1 (scores equal up to a tiny rounding error).
//
// Two kernels: score_batch (V2) and score_batch_blocked (V3, cache blocking,
// at the end of this file). Term frequencies are uint16, like the saved index.

#include <algorithm>
#include <cstdint>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

// 1 if the library was compiled with OpenMP, else 0 (flag forgotten at build time).
EXPORT int32_t compiled_with_openmp() {
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}

// Number of threads OpenMP would use by default (number of logical cores).
EXPORT int32_t default_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

// Query q uses the term IDs q_terms[q_offsets[q]] .. q_terms[q_offsets[q+1] - 1].
// Term IDs of one query: no duplicates, sorted ascending (same order as V1).
// Output: row q of out_ids / out_scores holds the best k documents of query q,
// best first. Rows with fewer than k results are padded with -1 / 0.0.
EXPORT void score_batch(
    // the index (read-only)
    const int32_t* doc_ids, const uint16_t* tfs, const int64_t* offsets,
    const int32_t* doc_len, const double* idf,
    int64_t n_docs, double avg_len, double k1, double b,
    // the queries
    const int32_t* q_terms, const int64_t* q_offsets, int64_t n_queries,
    // settings
    int32_t k, int32_t n_threads,
    // results
    int32_t* out_ids, double* out_scores)
{
    if (n_threads < 1) n_threads = 1;

    #pragma omp parallel num_threads(n_threads)
    {
        // private to this thread, created once and reused for all its queries
        std::vector<double> scores((size_t)n_docs, 0.0);
        std::vector<int32_t> touched;                  // documents with a score > 0

        // dynamic schedule: queries cost very different amounts (long or short
        // posting lists), so threads take a new query as soon as they are free
        #pragma omp for schedule(dynamic, 4)
        for (int64_t q = 0; q < n_queries; ++q) {

            // 1. add the BM25 contribution of every term, in the given order
            for (int64_t i = q_offsets[q]; i < q_offsets[q + 1]; ++i) {
                const int32_t t = q_terms[i];
                const double idf_t = idf[t];
                for (int64_t p = offsets[t]; p < offsets[t + 1]; ++p) {
                    const int32_t d = doc_ids[p];
                    const double tf = (double)tfs[p];
                    const double length_factor =
                        (1.0 - b) + b * (double)doc_len[d] / avg_len;   // same order as V1
                    const double contribution =
                        idf_t * tf * (k1 + 1.0) / (tf + k1 * length_factor);
                    // every contribution is > 0, so a score of 0 means "first visit"
                    if (scores[d] == 0.0) touched.push_back(d);
                    scores[d] += contribution;
                }
            }

            // 2. keep the best k: higher score first, equal scores by lower doc ID
            const size_t m = touched.size();
            const size_t kk = std::min((size_t)(k > 0 ? k : 0), m);
            auto better = [&scores](int32_t x, int32_t y) {
                if (scores[x] != scores[y]) return scores[x] > scores[y];
                return x < y;
            };
            std::partial_sort(touched.begin(), touched.begin() + kk, touched.end(), better);

            // 3. write row q of the output (this thread is the only one writing it)
            int32_t* row_ids = out_ids + q * (int64_t)k;
            double* row_scores = out_scores + q * (int64_t)k;
            for (size_t j = 0; j < (size_t)k; ++j) {
                if (j < kk) {
                    row_ids[j] = touched[j];
                    row_scores[j] = scores[touched[j]];
                } else {
                    row_ids[j] = -1;
                    row_scores[j] = 0.0;
                }
            }

            // 4. reset only the entries we touched (cheaper than clearing all n_docs)
            for (size_t j = 0; j < m; ++j) scores[touched[j]] = 0.0;
            touched.clear();
        }
    }
}

// ---------------------------------------------------------------------------
// V3: the same search, with CACHE BLOCKING of the document space.
//
// Problem of score_batch on a big index: every thread owns a scores array of
// n_docs doubles (968,775 docs = 7.75 MB). With 6 threads that is 46 MB, far
// more than the caches (L2 512 KB per core, L3 8 MB), so every "scores[d] +="
// is a cache miss to RAM. The cores wait for memory and adding threads does
// not help.
//
// Fix: split the documents into blocks of block_size docs (32,768 docs =
// 256 KB of scores) and process one block at a time. Posting lists are sorted
// by doc ID, so every term keeps a cursor that only moves forward: for each
// block we read the postings with doc_id < block end. The scores array now has
// block_size entries and stays in the L2 cache of its core.
// The best k documents seen so far are kept in a small heap.
//
// Every document still adds its terms in the same order and with the same
// arithmetic, so the scores are bit-for-bit the same as score_batch and V1.
// ---------------------------------------------------------------------------
EXPORT void score_batch_blocked(
    const int32_t* doc_ids, const uint16_t* tfs, const int64_t* offsets,
    const int32_t* doc_len, const double* idf,
    int64_t n_docs, double avg_len, double k1, double b,
    const int32_t* q_terms, const int64_t* q_offsets, int64_t n_queries,
    int32_t k, int32_t n_threads, int64_t block_size,
    int32_t* out_ids, double* out_scores)
{
    if (n_threads < 1) n_threads = 1;
    if (block_size < 1) block_size = 1;
    if (block_size > n_docs) block_size = n_docs;

    // k1 * length factor of every document, computed once and shared read-only
    // (same expression as V1, so the same bits: this removes one division per posting)
    std::vector<double> k1_norm((size_t)n_docs);
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int64_t d = 0; d < n_docs; ++d)
        k1_norm[d] = k1 * ((1.0 - b) + b * (double)doc_len[d] / avg_len);
    const double k1_plus_1 = k1 + 1.0;

    #pragma omp parallel num_threads(n_threads)
    {
        std::vector<double> scores((size_t)block_size, 0.0);  // fits in L2
        std::vector<int32_t> touched;                         // offsets in the block
        std::vector<int64_t> cursor, stop;                    // one per query term
        std::vector<std::pair<double, int32_t>> heap;         // best k so far, worst on top

        // a before b when a has the higher score, or the same score and a lower doc ID
        auto better = [](const std::pair<double, int32_t>& x,
                         const std::pair<double, int32_t>& y) {
            if (x.first != y.first) return x.first > y.first;
            return x.second < y.second;
        };

        #pragma omp for schedule(dynamic, 4)
        for (int64_t q = 0; q < n_queries; ++q) {
            const int64_t t0 = q_offsets[q], n_terms = q_offsets[q + 1] - t0;
            cursor.resize((size_t)n_terms);
            stop.resize((size_t)n_terms);
            int64_t first_doc = n_docs;                       // lowest doc ID of the query
            for (int64_t i = 0; i < n_terms; ++i) {
                const int32_t t = q_terms[t0 + i];
                cursor[i] = offsets[t];
                stop[i] = offsets[t + 1];
                if (cursor[i] < stop[i]) first_doc = std::min<int64_t>(first_doc, doc_ids[cursor[i]]);
            }
            heap.clear();

            // blocks start at the first doc of the query: empty blocks are skipped
            for (int64_t start = first_doc; start < n_docs; ) {
                const int64_t end = std::min(start + block_size, n_docs);

                // 1. BM25 contributions of the docs in [start, end), terms in order
                for (int64_t i = 0; i < n_terms; ++i) {
                    const double idf_t = idf[q_terms[t0 + i]];
                    int64_t p = cursor[i];
                    const int64_t pe = stop[i];
                    for (; p < pe && doc_ids[p] < end; ++p) {
                        const int32_t d = doc_ids[p];
                        const double tf = (double)tfs[p];
                        const double contribution =
                            idf_t * tf * k1_plus_1 / (tf + k1_norm[d]);
                        const int32_t j = (int32_t)(d - start);
                        if (scores[j] == 0.0) touched.push_back(j);
                        scores[j] += contribution;
                    }
                    cursor[i] = p;
                }

                // 2. offer the docs of this block to the top-k heap, then reset them
                for (const int32_t j : touched) {
                    const std::pair<double, int32_t> c(scores[j], (int32_t)(start + j));
                    if ((int64_t)heap.size() < k) {
                        heap.push_back(c);
                        std::push_heap(heap.begin(), heap.end(), better);
                    } else if (k > 0 && better(c, heap.front())) {
                        std::pop_heap(heap.begin(), heap.end(), better);
                        heap.back() = c;
                        std::push_heap(heap.begin(), heap.end(), better);
                    }
                    scores[j] = 0.0;
                }
                touched.clear();

                // 3. next block: jump to the next posting of any term
                int64_t next = n_docs;
                for (int64_t i = 0; i < n_terms; ++i)
                    if (cursor[i] < stop[i]) next = std::min<int64_t>(next, doc_ids[cursor[i]]);
                start = std::max(end, next);
            }

            // 4. write row q, best first, padded with -1 / 0.0
            std::sort(heap.begin(), heap.end(), better);
            int32_t* row_ids = out_ids + q * (int64_t)k;
            double* row_scores = out_scores + q * (int64_t)k;
            for (int64_t j = 0; j < k; ++j) {
                if (j < (int64_t)heap.size()) {
                    row_ids[j] = heap[j].second;
                    row_scores[j] = heap[j].first;
                } else {
                    row_ids[j] = -1;
                    row_scores[j] = 0.0;
                }
            }
        }
    }
}


// ---------------------------------------------------------------------------
// V4: ONE query, scored on several cores (used by the web server).
//
// A server answers one query at a time, so "one query per thread" would use a
// single core. Here the DOCUMENT SPACE is split instead: blocks of block_size
// docs (256 KB of scores, fits in L2) are handed out to the threads
// (schedule dynamic). For each block, every term finds where its postings for
// that block start with a binary search (posting lists are sorted by doc ID).
// Each thread keeps its own top-k; the top-k lists are merged at the end.
//
// The posting lists are the arrays the server already has (from its cache):
// term i has len[i] postings, doc IDs at docs[i] (int32) and term frequencies
// at tfs[i], stored on tf_bytes[i] = 1 (uint8) or 2 (uint16) bytes.
// Same arithmetic, same term order and same tie rule as V1, so the results are
// bit-for-bit the same as engine.search. Returns the number of results (<= k).
// ---------------------------------------------------------------------------
EXPORT int32_t score_query(
    int32_t n_terms, const int32_t* const* docs, const void* const* tfs,
    const int32_t* tf_bytes, const int64_t* len, const double* term_idf,
    const int32_t* doc_len, int64_t n_docs, double avg_len, double k1, double b,
    int32_t k, int32_t n_threads, int64_t block_size, int64_t min_parallel_postings,
    int32_t* out_ids, double* out_scores)
{
    if (k <= 0 || n_terms <= 0 || n_docs <= 0) return 0;
    if (n_threads < 1) n_threads = 1;
    if (block_size < 1) block_size = 1;
    if (block_size > n_docs) block_size = n_docs;

    // small queries: starting threads costs more than it saves
    int64_t total = 0;
    for (int32_t i = 0; i < n_terms; ++i) total += len[i];
    if (total < min_parallel_postings) n_threads = 1;

    // only the blocks between the lowest and the highest doc ID of the query
    int64_t lo = n_docs, hi = 0;
    for (int32_t i = 0; i < n_terms; ++i)
        if (len[i] > 0) {
            lo = std::min<int64_t>(lo, docs[i][0]);
            hi = std::max<int64_t>(hi, (int64_t)docs[i][len[i] - 1] + 1);
        }
    if (lo >= hi) return 0;
    const int64_t first_block = lo / block_size;
    const int64_t n_blocks = (hi + block_size - 1) / block_size - first_block;

    typedef std::pair<double, int32_t> Hit;
    auto better = [](const Hit& x, const Hit& y) {
        if (x.first != y.first) return x.first > y.first;   // higher score first
        return x.second < y.second;                          // then lower doc ID
    };
    std::vector<Hit> merged;                                 // every thread's top-k

    #pragma omp parallel num_threads(n_threads)
    {
        std::vector<double> scores((size_t)block_size, 0.0);
        std::vector<int32_t> touched;
        std::vector<Hit> heap;                               // worst of the k on top

        #pragma omp for schedule(dynamic, 1)
        for (int64_t c = 0; c < n_blocks; ++c) {
            const int64_t start = (first_block + c) * block_size;
            const int64_t end = std::min(start + block_size, n_docs);

            for (int32_t i = 0; i < n_terms; ++i) {          // terms in V1 order
                const int32_t* d_list = docs[i];
                const int64_t n = len[i];
                int64_t p = std::lower_bound(d_list, d_list + n, (int32_t)start) - d_list;
                const double idf_t = term_idf[i];
                const uint8_t* tf8 = (const uint8_t*)tfs[i];
                const uint16_t* tf16 = (const uint16_t*)tfs[i];
                const bool narrow = tf_bytes[i] == 1;
                for (; p < n && d_list[p] < end; ++p) {
                    const int32_t d = d_list[p];
                    const double tf = narrow ? (double)tf8[p] : (double)tf16[p];
                    const double length_factor =
                        (1.0 - b) + b * (double)doc_len[d] / avg_len;
                    const double contribution =
                        idf_t * tf * (k1 + 1.0) / (tf + k1 * length_factor);
                    const int32_t j = (int32_t)(d - start);
                    if (scores[j] == 0.0) touched.push_back(j);
                    scores[j] += contribution;
                }
            }

            for (const int32_t j : touched) {
                const Hit h(scores[j], (int32_t)(start + j));
                if ((int64_t)heap.size() < k) {
                    heap.push_back(h);
                    std::push_heap(heap.begin(), heap.end(), better);
                } else if (better(h, heap.front())) {
                    std::pop_heap(heap.begin(), heap.end(), better);
                    heap.back() = h;
                    std::push_heap(heap.begin(), heap.end(), better);
                }
                scores[j] = 0.0;
            }
            touched.clear();
        }

        #pragma omp critical
        merged.insert(merged.end(), heap.begin(), heap.end());
    }

    const size_t n_out = std::min(merged.size(), (size_t)k);
    std::partial_sort(merged.begin(), merged.begin() + n_out, merged.end(), better);
    for (size_t j = 0; j < n_out; ++j) {
        out_ids[j] = merged[j].second;
        out_scores[j] = merged[j].first;
    }
    return (int32_t)n_out;
}
