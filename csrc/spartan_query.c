/* Post-processing helpers: lower bounds between words a run has already
 * written, for the evaluation tasks (1-NN, clustering, TLB). Not part of
 * the representation: the stream never calls them, and their memory and
 * time are not in its complexity. Kept apart from spartan.c so that the
 * caches they use for speed stay out of the representation code. The
 * question they answer is the one a database query over stored words
 * would ask. */
#include "spartan_query.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "spartan.h"

double residual_from_box(const double* lo, const double* hi, int k,
                         double x_max) {
  double kept = 0.0;
  for (int j = 0; j < k; j++) {
    double near = 0.0;
    if (!(lo[j] <= 0.0 && hi[j] >= 0.0))
      near = fabs(lo[j]) < fabs(hi[j]) ? fabs(lo[j]) : fabs(hi[j]);
    kept += near * near;
  }
  double d = x_max * x_max - kept;
  return sqrt(d > 0.0 ? d : 0.0);
}

/* One side of a distance matrix: its rows, and everything about them that
 * does not depend on the other side, computed once. */
typedef struct {
  long n;
  const int* w;           /* n words of k */
  const int* ep;          /* n epochs */
  double *lo, *hi;        /* n boxes of k, in the row's own epoch */
  const double* r_stored; /* n residuals written with the words (box);
                            NULL if not given */
  double* r_word;         /* n residuals from the word alone */
  double* zx; /* n windows as the words saw them, m each; NULL if none */
  int* recut; /* n * n_epochs words of k: the window cut by an older
                 epoch, filled on first use; NULL if no windows */
  signed char* rdone; /* n * n_epochs: 1 once that recut is filled */
  double *clo, *chi;  /* n * n_epochs boxes of k: the box carried into every
                         older epoch, filled on first use */
  signed char* cdone; /* n * n_epochs: 1 once clo/chi of that cell is filled */
} DistSide;

static void side_free(DistSide* s) {
  free(s->zx);
  free(s->rdone);
  free(s->lo);
  free(s->hi);
  free(s->r_word);
  free(s->recut);
  free(s->clo);
  free(s->chi);
  free(s->cdone);
}

static int side_prepare(DistSide* s, long n, const int* w, const int* ep,
                        const double* r, const double* x, int need_boxes, int d,
                        int m_time, int k, int window_znorm, int n_epochs,
                        const double* bkpts, const int* alphabets) {
  int m = d * m_time;
  double x_max = sqrt((double)m);
  long na = n > 0 ? n : 1; /* malloc(0) may return NULL: size by >= 1 row */
  s->n = n;
  s->w = w;
  s->ep = ep;
  s->r_stored = r;
  // ep NULL: live windows, newer than every epoch, no word of their own
  for (long i = 0; ep && i < n; i++)
    if (ep[i] < 0 || ep[i] >= n_epochs) return -1;
  if (need_boxes) {
    size_t cells = (size_t)na * n_epochs;
    s->lo = malloc((size_t)na * k * sizeof(double));
    s->hi = malloc((size_t)na * k * sizeof(double));
    s->r_word = malloc((size_t)na * sizeof(double));
    s->clo = malloc(cells * k * sizeof(double));
    s->chi = malloc(cells * k * sizeof(double));
    s->cdone = calloc(cells, 1);
    if (!s->lo || !s->hi || !s->r_word || !s->clo || !s->chi || !s->cdone)
      return -3;
    for (long i = 0; i < n; i++) {
      int e = ep[i];
      word_box(&w[i * k], &bkpts[(size_t)e * k * MAX_ALPHABET],
               &alphabets[(size_t)e * k], k, x_max, &s->lo[i * k],
               &s->hi[i * k]);
      s->r_word[i] = residual_from_box(&s->lo[i * k], &s->hi[i * k], k, x_max);
    }
  }
  if (!x) return 0;
  s->zx = malloc((size_t)na * m * sizeof(double));
  s->recut = malloc((size_t)na * n_epochs * k * sizeof(int));
  s->rdone = calloc((size_t)na * n_epochs, 1);
  if (!s->zx || !s->recut || !s->rdone) return -3;
  for (long i = 0; i < n; i++) {
    double* z = &s->zx[i * m];
    memcpy(z, &x[i * m], (size_t)m * sizeof(double));
    // The window exactly as the stream saw it: the same znorm_row, channel
    // by channel, so a window cut by its own epoch gives back its own word
    if (window_znorm)
      for (int c = 0; c < d; c++) znorm_row(&z[c * m_time], m_time);
  }
  return 0;
}

/* The window of row i cut by epoch e's basis and dictionary, computed the
 * first time a pair asks for it. y is k doubles of scratch. */
static const int* side_recut(DistSide* s, long i, int e, int n_epochs, int k,
                             int m, const double* bases, const double* bkpts,
                             const int* alphabets, double* y) {
  size_t cell = (size_t)i * n_epochs + e;
  int* w = &s->recut[cell * k];
  if (!s->rdone[cell]) {
    OjaPCA b = {(double*)&bases[(size_t)e * k * m], NULL, k, m};
    project(&b, &s->zx[i * m], y);
    digitize(y, &bkpts[(size_t)e * k * MAX_ALPHABET], k,
             &alphabets[(size_t)e * k], w);
    s->rdone[cell] = 1;
  }
  return w;
}

/* MINDIST between two words of one epoch, from its table of squared gaps:
 * t[(j * A + a) * A + b] is the squared gap between cells a and b of
 * position j (0 for equal or neighbouring cells), A the widest alphabet of
 * the run. A pair of words costs k additions and one sqrt. */
static double table_mindist(const int* a, const int* b, int k, int A,
                            const double* t) {
  double sum = 0.0;
  for (int j = 0; j < k; j++) sum += t[((size_t)j * A + a[j]) * A + b[j]];
  return sqrt(sum);
}

/* The distance between two words of one epoch: MINDIST from its table of
 * squared gaps (see table_mindist), or the symbolic L1, sum_j |a_j - b_j|
 * on the letters as integers [letters]. */
static double word_dist(const int* a, const int* b, int k, int A,
                        const double* t, int l1) {
  if (!l1) return table_mindist(a, b, k, A, t);
  int sum = 0;
  for (int j = 0; j < k; j++) sum += abs(a[j] - b[j]);
  return (double)sum;
}

/* out[at] = the pair's distance; BOTH: MINDIST at out[at], L1 at out[plane +
 * at] */
static void put_dist(double* out, size_t at, size_t plane, int metric,
                     const int* a, const int* b, int k, int A,
                     const double* t) {
  if (metric == SPARTAN_METRIC_BOTH) {
    out[at] = word_dist(a, b, k, A, t, 0);
    out[plane + at] = word_dist(a, b, k, A, t, 1);
  } else {
    out[at] = word_dist(a, b, k, A, t, metric == SPARTAN_METRIC_L1);
  }
}

int spartan_distance_matrix(int form, int metric, int d, int m_time, int k,
                            int window_znorm, int n_epochs, const double* bases,
                            const double* bkpts, const int* alphabets, long nq,
                            const int* wq, const int* eq, const double* resq,
                            const double* xq, long nc, const int* wc,
                            const int* ec, const double* resc, const double* xc,
                            double* out) {
  int m = d * m_time;
  if (form < SPARTAN_FORM_SEARCH || form > SPARTAN_FORM_JOIN ||
      (metric != SPARTAN_METRIC_MINDIST && metric != SPARTAN_METRIC_L1 &&
       metric != SPARTAN_METRIC_BOTH) ||
      d < 1 || m_time < 1 || k < 1 || n_epochs < 1 || nq < 0 || nc < 0 ||
      !bases || !bkpts || !alphabets || !out || (nq && wq && !eq) ||
      (nc && (!wc || !ec)))
    return -1;
  // L1 compares letters, and only search puts both words of a pair in one
  // epoch's letters; box and join carry a box, which has no letters
  if (metric != SPARTAN_METRIC_MINDIST && form != SPARTAN_FORM_SEARCH)
    return -1;
  size_t plane = (size_t)nq * nc; /* where the L1 plane starts, BOTH only */
  // box and join bound the residual by sqrt(m), the length of a z-normed
  // window; a raw window has no such bound
  if (form != SPARTAN_FORM_SEARCH && !window_znorm) return -2;
  // Live queries have only their windows: search, and the windows given
  int live = !wq;
  if (nq && live && (form != SPARTAN_FORM_SEARCH || !xq)) return -1;

  int boxes = form != SPARTAN_FORM_SEARCH;
  // Windows serve search only: box reads the stored r, join the word
  const double* xq_use = form == SPARTAN_FORM_SEARCH ? xq : NULL;
  const double* xc_use = form == SPARTAN_FORM_SEARCH ? xc : NULL;
  DistSide q = {0}, c = {0};
  size_t ee = (size_t)n_epochs * n_epochs;
  // The widest alphabet of the run sets the stride of the gap tables
  int A = 1;
  for (size_t t = 0; t < (size_t)n_epochs * k; t++)
    if (alphabets[t] > A) A = alphabets[t];
  size_t per_epoch = (size_t)k * A * A;
  double* gap2 = calloc((size_t)n_epochs * per_epoch, sizeof(double));
  double* maps = boxes ? malloc(ee * k * k * sizeof(double)) : NULL;
  double* sins = boxes ? malloc(ee * sizeof(double)) : NULL;
  double* axis_sins = boxes ? malloc(ee * k * sizeof(double)) : NULL;
  signed char* mok = boxes ? calloc(ee, 1) : NULL; /* 1 usable, 0 refused */
  double* scratch = malloc((size_t)(2 * k * k + k) * sizeof(double));
  double* rot = malloc((size_t)k * k * sizeof(double));
  double* y = malloc((size_t)k * sizeof(double));
  int rc = 0;
  if (!gap2 || !scratch || !rot || !y ||
      (boxes && (!maps || !sins || !axis_sins || !mok)))
    rc = -3;
  if (rc == 0)
    rc = side_prepare(&q, nq, wq, eq, resq, xq_use, boxes, d, m_time, k,
                      window_znorm, n_epochs, bkpts, alphabets);
  if (rc == 0)
    rc = side_prepare(&c, nc, wc, ec, resc, xc_use, boxes, d, m_time, k,
                      window_znorm, n_epochs, bkpts, alphabets);

  // Squared gaps of every epoch: cell s is (bkpt[s-1], bkpt[s]], so cells
  // lo < hi with at least one cell between them are hi's bottom minus lo's
  // top apart, bkpt[hi-1] - bkpt[lo]; neighbours touch and give 0
  for (int e = 0; rc == 0 && e < n_epochs; e++)
    for (int j = 0; j < k; j++) {
      const double* b = &bkpts[((size_t)e * k + j) * MAX_ALPHABET];
      int a = alphabets[(size_t)e * k + j];
      double* t = &gap2[e * per_epoch + (size_t)j * A * A];
      for (int u = 0; u < a; u++)
        for (int v = u + 2; v < a; v++) {
          double g = b[v - 1] - b[u];
          t[u * A + v] = t[v * A + u] = g * g;
        }
    }
  // Every epoch map a pair can need, older <- newer
  for (int eo = 0; rc == 0 && boxes && eo < n_epochs; eo++)
    for (int en = eo + 1; en < n_epochs; en++) {
      size_t pe = (size_t)eo * n_epochs + en;
      OjaPCA to = {(double*)&bases[(size_t)eo * k * m], NULL, k, m};
      OjaPCA from = {(double*)&bases[(size_t)en * k * m], NULL, k, m};
      mok[pe] = epoch_map(&to, &from, scratch, &maps[pe * k * k], rot,
                          &sins[pe]) == 0;
      const double* M = &maps[pe * k * k];
      if (mok[pe]) {
        for (int i = 0; i < k; i++) {
          double sum = 0.0;
          for (int j = 0; j < k; j++) {
            double v = M[i * k + j];
            sum += v * v;
          }
          axis_sins[pe * k + i] = sqrt(sum < 1.0 ? 1.0 - sum : 0.0);
        }
      }
    }

  for (long i = 0; rc == 0 && i < nq; i++) {
    for (long j = 0; j < nc; j++) {
      if (live) {
        // A live window is newer than every epoch: the pair lives in the
        // candidate's epoch, where the window is cut again. No slack
        int e = c.ep[j];
        const int* wl =
            side_recut(&q, i, e, n_epochs, k, m, bases, bkpts, alphabets, y);
        put_dist(out, (size_t)i * nc + j, plane, metric, wl, &c.w[j * k], k, A,
                 &gap2[e * per_epoch]);
        continue;
      }
      int ei = q.ep[i], ej = c.ep[j];
      double* o = &out[i * nc + j];
      if (ei == ej) {
        put_dist(out, (size_t)i * nc + j, plane, metric, &q.w[i * k],
                 &c.w[j * k], k, A, &gap2[ei * per_epoch]);
        continue;
      }
      // The pair lives in the OLDER epoch; the later row is the one that is
      // carried there, the earlier one is used as it was stored
      DistSide *L = ei > ej ? &q : &c, *E = ei > ej ? &c : &q;
      long l = ei > ej ? i : j, r = ei > ej ? j : i;
      int e_new = L->ep[l], e_old = E->ep[r];
      if (form == SPARTAN_FORM_SEARCH) {
        if (!L->recut) {
          rc = -1; /* search needs the window of the later row */
          break;
        }
        const int* wl =
            side_recut(L, l, e_old, n_epochs, k, m, bases, bkpts, alphabets, y);
        put_dist(out, (size_t)i * nc + j, plane, metric, wl, &E->w[r * k], k, A,
                 &gap2[e_old * per_epoch]);
        continue;
      }
      size_t pe = (size_t)e_old * n_epochs + e_new;
      if (!mok[pe]) {
        *o = 0.0; /* two epochs the map refuses: 0 is always a lower bound */
        continue;
      }
      double rr;
      if (form == SPARTAN_FORM_BOX) {
        if (!L->r_stored) {
          rc = -1; /* box needs the stored r of the later row */
          break;
        }
        rr = L->r_stored[l];
      } else {
        rr = L->r_word[l];
      }
      // The carried box depends on the later row and the older epoch only,
      // not on the earlier row: computed once, reused for every partner
      size_t cell = (size_t)l * n_epochs + e_old;
      if (!L->cdone[cell]) {
        box_through(&maps[pe * k * k], &L->lo[l * k], &L->hi[l * k], k,
                    &L->clo[cell * k], &L->chi[cell * k]);
        L->cdone[cell] = 1;
      }
      *o = cross_epoch_mindist(&L->clo[cell * k], &L->chi[cell * k],
                               &E->lo[r * k], &E->hi[r * k], &axis_sins[pe * k],
                               k, sins[pe], rr);
    }
  }
  side_free(&q);
  side_free(&c);
  free(gap2);
  free(maps);
  free(sins);
  free(axis_sins);
  free(mok);
  free(scratch);
  free(rot);
  free(y);
  return rc;
}
