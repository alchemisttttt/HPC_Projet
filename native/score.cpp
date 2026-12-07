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
    const int32_t* doc_ids, const int32_t* tfs, const int64_t* offsets,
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
                        (1.0 - b) + b * ((double)doc_len[d] / avg_len);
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