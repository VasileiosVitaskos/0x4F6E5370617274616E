/* Post-processing helpers: lower bounds between words a run has already
 * written, for the evaluation tasks (1-NN, clustering, TLB). Not part of
 * the representation: the stream never calls them, and their memory and
 * time are not in its complexity. Kept apart from spartan.c so that the
 * caches they use for speed stay out of the representation code. The
 * question they answer is the one a database query over stored words
 * would ask. */
#ifndef SPARTAN_QUERY_H
#define SPARTAN_QUERY_H

/* The three ways a pair written in DIFFERENT epochs is bounded (inside one
 * epoch all three are the same MINDIST). The pair always lives in the OLDER
 * of its two epochs; the later row is carried there:
 *   SEARCH  the later row's window is cut again by the older epoch's basis
 *           and dictionary, then the ordinary MINDIST. No slack. Needs the
 *           window of the later row
 *   BOX     the later row's box is carried by the epoch map, sin(theta) * r
 *           off, r the residual stored with its word (words.csv's r).
 *           Words and r; z-normed windows
 *   JOIN    the same, r from the word alone. Words only; z-normed windows */
#define SPARTAN_FORM_SEARCH 0
#define SPARTAN_FORM_BOX 1
#define SPARTAN_FORM_JOIN 2

/* What is measured once both words are in one epoch: MINDIST, a lower bound
 * of the Euclidean distance, or the symbolic L1, sum_j |a_j - b_j| on the
 * letters, no bound (what methods without a lower bound use). L1 is defined
 * for SEARCH only */
#define SPARTAN_METRIC_MINDIST 0
#define SPARTAN_METRIC_L1 1
#define SPARTAN_METRIC_BOTH \
  2 /* one pass, shared recuts: MINDIST then L1 plane; SEARCH only */

/**
 * @brief The residual r when only the word survives: the window has length
 * at most x_max, and the kept part is at least as long as the point of the
 * word's box nearest the origin.
 *
 *   r = sqrt( x_max^2 - sum_j near_j^2 ),  near_j = 0 if the cell holds 0
 *
 * @param lo, hi The word's box (word_box), k each.
 * @param x_max sqrt(m) for z-normed windows.
 * @return r, never negative [same units as the windows].
 */
double residual_from_box(const double* lo, const double* hi, int k,
                         double x_max);

/**
 * @brief Every lower bound between a set of query rows and a set of
 * candidate rows of ONE run: out[i * nc + j] for query i, candidate j.
 *
 * @param form SPARTAN_FORM_SEARCH, _BOX or _JOIN (see above).
 * @param metric SPARTAN_METRIC_MINDIST, or SPARTAN_METRIC_L1 / _BOTH with
 * SEARCH.
 * @param d, m_time, k Channels, frames per window, letters per word.
 * @param window_znorm As the run had it: the windows are z-normed here
 * exactly as the stream z-normed them.
 * @param n_epochs, bases, bkpts, alphabets Every epoch of the run: bases
 * n_epochs blocks of k*m, bkpts n_epochs blocks of k*MAX_ALPHABET, alphabets
 * n_epochs blocks of k.
 * @param nq, wq, eq, resq, xq Query rows: words (nq*k), epochs (nq), the
 * residuals stored with the words (nq) or NULL, raw windows (nq*m, as the
 * stream received them) or NULL. Box reads resq, search reads xq, join
 * neither.
 * Live queries: wq and eq NULL, xq given, form SEARCH only. A live window
 * belongs to no epoch and is newer than all of them, so each pair lives in
 * the candidate's epoch, where the window is cut again: no slack.
 * @param nc, wc, ec, resc, xc Candidate rows, the same.
 * @param out nq*nc doubles; 2*nq*nc for SPARTAN_METRIC_BOTH.
 * @return 0; -1 on a bad argument (L1 with box or join among them), an
 * epoch out of range, a missing window that search needed or a missing r
 * that box needed; -2 for box or join on raw windows (window_znorm off);
 * -3 on a failed allocation.
 *
 * Edge cases:
 *   Windows (search) and r (box) are needed only for the LATER row of a
 *   cross-epoch pair, so a query set that is always later (a test set after
 *   its train set) may come with them and the candidates without.
 *   A pair of epochs the epoch map refuses (90 degrees apart) gets 0, which
 *   is always a valid lower bound.
 */
int spartan_distance_matrix(int form, int metric, int d, int m_time, int k,
                            int window_znorm, int n_epochs, const double* bases,
                            const double* bkpts, const int* alphabets, long nq,
                            const int* wq, const int* eq, const double* resq,
                            const double* xq, long nc, const int* wc,
                            const int* ec, const double* resc, const double* xc,
                            double* out);

#endif
