/* Online SPARTAN - the stream: what used to be the loop of main.c.
 *
 * One SpartanStream holds everything the algorithm remembers between two
 * windows. spartan_stream_push is the body of the old loop, moved here line
 * for line: the same operations in the same order, so the same numbers come
 * out (tests/golden.py checks that, byte for byte). What stayed in main.c is
 * what is about files: reading frames, writing words, epochs, bases and
 * dictionaries, and the run summary.
 *
 * Knows nothing about files. Every diagnostic line goes to the FILE* given
 * at creation, or nowhere when that is NULL.
 */

// open_memstream (spartan_stream_settings) is POSIX, not C11
#define _POSIX_C_SOURCE 200809L

#include "spartan_stream.h"

#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

#include "config.h"
#include "stream.h"

/* How an epoch is re-based when the angle crosses the threshold.
 *
 * Default: at once, with exact PCA on the last ring_w windows, the same
 * operation as the warm-up. Nothing is predicted, so nothing can fire early,
 * and the incoming basis is never older than the ring itself.
 *
 * STAGING_A: the previous design, kept compiled out for comparison on real
 * data. Build it with the Makefile's flags plus the switch (CFLAGS+= on the
 * make command line would REPLACE the flags, losing -O2 and the warnings):
 *     make A        -> build/spartan_A, next to build/spartan_toy (B)
 * It predicted the crossing from the rate
 * of the angle, froze a candidate at a warn, filled a ring of projections on
 * it and promoted it at the crossing. Measured on tsb_drift_strong: an early
 * warn froze the candidate 2500 windows before the crossing, so it took over
 * 44.6 deg behind the data and a second re-basing followed 165 windows late.
 * Cost of the default: the ring holds windows, ring_w x m doubles (1 MB at
 * 512 x 256), instead of projections, ring_w x k.
 */
#ifdef STAGING_A
// How fast the smoothed angle rate forgets. Memory is about 1/this readings,
// so at 0.3 it reflects roughly the last three. NOT a setting: it is internal
// to the detector, and a knob here would only invite tuning it on one dataset
#define RATE_BLEND 0.3
// Ceiling on the freeze-ahead scale. A tiny theta_max would send the factor
// to the moon, and past four the prediction is guesswork whatever the data
// does. NOT a setting: freeze_ahead is the knob, this only stops it running
// away when the denominator is small
#define FREEZE_AHEAD_MAX 4.0
#endif

/* Everything the algorithm remembers between two windows. The names are the
 * names the locals of main() had, so the code below reads as it did there.
 */
struct SpartanStream {
  Config cfg; /* a copy: the caller's may be gone */
  FILE *log;  /* diagnostics, or NULL for silence */

  /* buffers, sized at creation */
  double *win;         /* the window in hand, z-normed if set, m */
  double *xc;          /* the window centred for Oja, m */
  double *y;           /* projection on the basis that writes, k */
  double *y_cand;      /* projection on the candidate, k */
  double *bkpt;        /* cut points, k * MAX_ALPHABET */
  double *warmup_proj; /* warm-up projections, warmup * k; freed at epoch 0 */
  double *warm_x;      /* warm-up windows, warmup * m; freed at epoch 0 */
#ifndef STAGING_A
  double *win_ring; /* the last ring_w z-normed windows, ring order */
  int win_pos;      /* where the next window goes, in [0, ring_w) */
  int win_count;    /* how many are in, saturating at ring_w */
#endif
  double *ev;              /* importances of the current split, k */
  int *bits;               /* bits of the current split, k */
  int *alphabet_arr;       /* 2^bits, k */
  double *ev_live;         /* importances of the ring right now, k */
  double *angles_scratch;  /* k*k Gram + k singular values */
  double *angles;          /* k principal angles [radians] */
  double *advance_scratch; /* 2k^2 + k + 2m, for subspace_advance */
  int *perm;               /* row order from build_dictionary, k */

  RunningMean my_stats; /* running mean of the windows, Oja's centre */
  double oja_ms;        /* running mean of |xc|^2 / m, raw windows only */
  long oja_ms_n;        /* windows in it */
  OjaPCA oja_live;
  OjaPCA oja_avg;
  OjaPCA oja_frozen;
  OjaPCA oja_cand;
  const OjaPCA *symbol_basis; /* oja_avg in the warm-up, oja_frozen after */
  ProjRing ring;
  ProjRing cand_ring;

  int warm_count;
  int have_bkpt;
  long n_seen;
  long n_words;
  double worst_dot_seen;
  double worst_len_seen;
  double worst_dot_avg;
  double worst_len_avg;
  double worst_noise;
#ifdef STAGING_A
  double theta_prev;
  long theta_prev_at;
  double theta_rate; /* radians per window, smoothed */
  int have_rate;
  double worst_rate;
  int warned_infeasible;
#endif
  long epoch_start; /* window the current epoch's basis took over at; the
                       angles are measured against that basis, so they start
                       at zero there. Used for the REPORTED per-plane rates,
                       not for the warn: see below */
#ifdef STAGING_A
  int staging;
  int cand_ready;
#endif
  long n_epochs;      /* epochs opened after the warm-up one, both types */
  long n_type1;       /* of those, how many only re-split the bits */
  long late_since;    /* window we first went past the policy with no ready
                         ring, or -1 when we are not late */
  long worst_late;    /* worst run of windows spent waiting [windows] */
  double worst_stale; /* worst staleness at a promotion [radians] */
  long quiet_until;
  double worst_over;
  int was_below;

  /* frames handed over by spartan_stream_attach, read by spartan_stream_run.
     The values are the caller's and are not copied */
  WindowStream reader;
  int have_reader;
  double *run_win; /* one window cut from the frames, m; allocated at attach */
};

/* fprintf to the log, or nothing when there is none. Every line the library
 * prints goes through here, so silence is one NULL away. */
static void say(FILE *log, const char *fmt, ...) {
  if (!log)
    return;
  va_list ap;
  va_start(ap, fmt);
  vfprintf(log, fmt, ap);
  va_end(ap);
}

/* Makes cand the basis that writes, in the row order the new dictionary
 * expects. Shared by all three ways an epoch opens: the warm-up, a type 1
 * (same directions, new split) and a type 2 (new directions).
 *
 *   1. reorder cand's rows by perm, so row j describes cut-point row j
 *   2. if an outgoing basis exists, keep the orientation: when the map from
 *      the old frame to the new one would be a reflection, flip the last
 *      row, the matching column of r, and re-cut
 *   3. copy cand into frozen
 *
 * Type 1 passes cand == frozen: the same basis, only reordered, done in
 * place with no copy and without touching oja_cand, which may be holding a
 * type 2 candidate. The map from the old frame to the new one is then the
 * permutation matrix itself, so its orientation is the parity of perm.
 *
 * frozen     on entry the OUTGOING basis (ignored when have_prev is 0),
 *            on exit the incoming one
 * cand       the incoming basis; reordered, maybe flipped, in place.
 *            May be frozen itself, see above
 * r          the projections the cut points came from, already in perm
 *            order (build_dictionary did that). NULL only when have_prev is 0
 * perm       from build_dictionary
 * alphabet   the new dictionary's alphabets, read only
 * bkpt       the new cut points, re-cut after a flip
 * scratch    k*k doubles, overwritten
 * have_prev  0 at the warm-up: there is nothing to orient against
 * at         window index, for the log line only
 * log        diagnostics, or NULL
 *
 * Returns 0, or -1 if a step refused.
 *
 * Edge cases:
 *   The orientation test MUST come after the reordering: a permutation has
 *   a determinant of its own.
 *   frozen is read in step 2 and only written in step 3, so it is still the
 *   outgoing basis when the orientation is compared against it.
 *   A flip changes no variance, so bits and alphabet stay; only the cut
 *   points of the flipped row move, and they are re-cut by the one function
 *   that makes cut points rather than mirrored by hand.
 */
static int promote_basis(OjaPCA *frozen, OjaPCA *cand, ProjRing *r,
                         const int *perm, const int *alphabet, double *bkpt,
                         double *scratch, int have_prev, long at, FILE *log) {
  int k = cand->k, m = cand->m;
  int in_place = (cand == frozen);

  if (oja_permute_rows(cand, perm) != 0) {
    say(log, "Error: could not reorder the incoming basis\n");
    return -1;
  }

  // Would the map from the old frame to the new one be a reflection?
  int reflected = 0;
  if (in_place) {
    // Parity of a permutation: (k - number of cycles) is even or odd
    int seen[k];
    int cycles = 0;
    for (int i = 0; i < k; i++)
      seen[i] = 0;
    for (int i = 0; i < k; i++) {
      if (seen[i])
        continue;
      cycles++;
      for (int j = i; !seen[j]; j = perm[j]) // walk the cycle through i
        seen[j] = 1;
    }
    reflected = (k - cycles) % 2;
  } else if (have_prev) {
    reflected = basis_det_sign(cand, frozen, scratch) < 0;
  }

  if (reflected) {
    int last = k - 1;
    for (int i = 0; i < m; i++)
      cand->v[last * m + i] = -cand->v[last * m + i];
    for (int row = 0; row < r->count; row++)
      r->buf[row * k + last] = -r->buf[row * k + last];
    pring_refresh(r); // the sums went stale with the column
    compute_breakpoints(r->buf, r->count, k, alphabet, bkpt);
    say(log, "flip,%ld,%d\n", at, last);
  }

  if (!in_place && oja_copy_from(frozen, cand) != 0) {
    say(log, "Error: could not promote the incoming basis\n");
    return -1;
  }
  return 0;
}

static int build_dictionary(const Config *cfg, double *proj, int n_proj,
                            const char *why, int *perm, double *ev, int *bits,
                            int *alphabet, double *bkpt, double *score,
                            FILE *log) {
  estimate_eigenvalues(proj, n_proj, cfg->k, ev);

  for (int i = 0; i < cfg->k; i++) {
    perm[i] = i;
  }

  for (int i = 0; i < cfg->k - 1; i++) {
    int max_idx = i;
    for (int j = i + 1; j < cfg->k; j++) {
      if (ev[perm[j]] >
          ev[perm[max_idx]]) { // Indirect selection sort on index array perm
                               // to rank eigenvalues descending without
                               // mutating ev yet
        max_idx = j;
      }
    }
    if (max_idx != i) {
      int tmp = perm[i];
      perm[i] = perm[max_idx];
      perm[max_idx] = tmp;
    }
  }

  int is_identity = 1;
  for (int i = 0; i < cfg->k; i++) {
    if (perm[i] != i) {
      is_identity = 0;
      break;
    }
  }

  if (!is_identity) {
    double tmp_ev[cfg->k];
    for (int i = 0; i < cfg->k; i++) {
      tmp_ev[i] = ev[perm[i]];
    }
    for (int i = 0; i < cfg->k; i++) {
      ev[i] = tmp_ev[i];
    }
    double tmp_row[cfg->k];
    for (int r = 0; r < n_proj; r++) {
      for (int i = 0; i < cfg->k; i++) {
        tmp_row[i] =
            proj[r * cfg->k +
                 perm[i]]; // Gather column perm[i] into slot i via temporary
                           // row buffer to avoid overwriting unvisited columns
      }
      for (int i = 0; i < cfg->k; i++) {
        proj[r * cfg->k + i] = tmp_row[i];
      }
    }
  }

  // Step 2: split total_bits across the k positions. Greedy auction, the
  // exact optimum here: config validation keeps us inside daa_exact
  double local_score = 0.0;
  if (daa_allocate(ev, cfg->k, cfg->total_bits, cfg->lambda, NULL, bits,
                   &local_score) != 0) {
    return -1;
  }
  if (score)
    *score = local_score;
  // Step 3: clamp to what digitize can represent, and note the widest
  // alphabet, since that is the one that needs the most rows to resolve
  int max_a = 0;
  for (int j = 0; j < cfg->k; j++) {
    if (bits[j] > MAX_BITS) {
      say(log, "Warning: Position %d wanted %d bits, clamped to %d\n", j,
          bits[j], MAX_BITS);
      bits[j] = MAX_BITS;
    }
    alphabet[j] = 1 << bits[j];
    if (alphabet[j] > max_a) {
      max_a = alphabet[j];
    }
  }
  // Step 4: a cut point is a quantile. With alphabet A the thinnest cell
  // holds about n_proj/A rows, and a quantile drawn from a handful of rows is
  // noise
  if (n_proj < 10 * max_a) {
    say(log,
        "Warning: %s %d is small for largest alphabet %d, cut points will "
        "be noisy, want at least %d\n",
        why, n_proj, max_a, 10 * max_a);
  }
  // Step 5: the cut points, one row of MAX_ALPHABET per position
  compute_breakpoints(proj, n_proj, cfg->k, alphabet, bkpt);
  // Step 6: one log line, so both paths report identically
  say(log, "ev       =");
  for (int j = 0; j < cfg->k; j++)
    say(log, " %.4f", ev[j]);
  say(log, "\nbits     =");
  for (int j = 0; j < cfg->k; j++)
    say(log, " %d", bits[j]);
  say(log, "\nalphabet =");
  for (int j = 0; j < cfg->k; j++)
    say(log, " %d", alphabet[j]);
  say(log, "\nscore    = %.6f\n", local_score);
  return 0;
}

/* Fills step->epoch: the record main.c used to write on the spot. */
static void opened(SpartanStep *step, long number, long first, int type,
                   double theta, double stale, double score) {
  step->opened_epoch = 1;
  step->epoch.number = number;
  step->epoch.first_window = first;
  step->epoch.type = type;
  step->epoch.theta = theta;
  step->epoch.staleness = stale;
  step->epoch.score = score;
}

/* ---------------- creating and freeing ---------------- */

void spartan_stream_free(SpartanStream *s) {
  if (!s)
    return;
  free(s->win);
  free(s->xc);
  free(s->y);
  free(s->y_cand);
  free(s->bkpt);
  free(s->warmup_proj);
  free(s->warm_x);
#ifndef STAGING_A
  free(s->win_ring);
#endif
  free(s->ev);
  free(s->ev_live);
  free(s->bits);
  free(s->alphabet_arr);
  free(s->angles_scratch);
  free(s->angles);
  free(s->advance_scratch);
  free(s->perm);
  oja_free(&s->oja_live);
  oja_free(&s->oja_frozen);
  oja_free(&s->oja_avg);
  oja_free(&s->oja_cand);
  rmean_free(&s->my_stats);
  pring_free(&s->ring);
  pring_free(&s->cand_ring);
  if (s->have_reader)
    stream_free(&s->reader);
  free(s->run_win);
  free(s);
}

SpartanStream *spartan_stream_create(const Config *cfg_in, FILE *log) {
  // calloc: every pointer starts NULL and every counter 0, so a failure half
  // way can hand the whole struct to spartan_stream_free safely
  SpartanStream *s = calloc(1, sizeof(*s));
  if (!s) {
    say(log, "Error: Memory allocation failed\n");
    return NULL;
  }
  s->cfg = *cfg_in;
  s->log = log;
  const Config *cfg = &s->cfg;

  s->symbol_basis = &s->oja_avg;
#ifdef STAGING_A
  s->theta_prev_at = -1;
#endif
  s->late_since = -1;
  s->was_below = 1;

  // Allocate algorithm buffers based on runtime configuration
  s->win = calloc((size_t)cfg->m, sizeof(double));
  s->xc = calloc((size_t)cfg->m, sizeof(double));
  s->y = calloc((size_t)cfg->k, sizeof(double));
  s->y_cand = calloc((size_t)cfg->k, sizeof(double));
  s->bkpt = calloc((size_t)cfg->k * MAX_ALPHABET, sizeof(double));
  s->warmup_proj = calloc((size_t)cfg->warmup * cfg->k, sizeof(double));
  s->warm_x = calloc((size_t)cfg->warmup * cfg->m, sizeof(double));
#ifndef STAGING_A
  s->win_ring = calloc((size_t)cfg->ring_w * cfg->m, sizeof(double));
  if (!s->win_ring) {
    say(log, "Error: Memory allocation failed for the window ring\n");
    spartan_stream_free(s);
    return NULL;
  }
#endif
  s->ev = calloc((size_t)cfg->k, sizeof(double));
  s->bits = calloc((size_t)cfg->k, sizeof(int));
  s->angles_scratch = calloc(
      (size_t)cfg->k * (size_t)(cfg->k + 1),
      sizeof(double)); // Pre-allocate k*k cross-Gram matrix plus k singular
                       // values in one contiguous block for subspace_angles
  s->angles = calloc((size_t)cfg->k, sizeof(double));
  s->perm = calloc((size_t)cfg->k, sizeof(int));
  s->alphabet_arr = calloc((size_t)cfg->k, sizeof(int));
  s->ev_live = calloc((size_t)cfg->k, sizeof(double));
  s->advance_scratch =
      calloc((size_t)(2 * cfg->k * cfg->k + cfg->k + 2 * cfg->m),
             sizeof(double)); // Overlap table, accumulated Jacobi rotations
                              // and cosines, plus one principal direction and
                              // its partner, for subspace_advance

  if (!s->win || !s->xc || !s->y || !s->y_cand || !s->bkpt || !s->warmup_proj ||
      !s->warm_x || !s->ev || !s->bits || !s->ev_live || !s->alphabet_arr ||
      !s->angles_scratch || !s->angles || !s->advance_scratch || !s->perm) {
    say(log, "Error: Memory allocation failed\n");
    spartan_stream_free(s);
    return NULL;
  }

  // Initialize computational components
  if (rmean_init(&s->my_stats, cfg->m) != 0) {
    say(log, "Error: rmean_init failed\n");
    spartan_stream_free(s);
    return NULL;
  }

  if (oja_init(&s->oja_live, cfg->k, cfg->m) != 0) {
    say(log, "Error: oja_init failed, components must not exceed "
             "channels * window\n");
    spartan_stream_free(s);
    return NULL;
  }

  if (oja_init(&s->oja_avg, cfg->k, cfg->m) != 0) {
    say(log, "Error: oja_init failed for the averaged basis\n");
    spartan_stream_free(s);
    return NULL;
  }

  if (oja_init(&s->oja_frozen, cfg->k, cfg->m) != 0) {
    say(log, "Error: oja_init failed for the frozen basis\n");
    spartan_stream_free(s);
    return NULL;
  }

  if (oja_init(&s->oja_cand, cfg->k, cfg->m) != 0) {
    say(log, "Error: oja_init failed for the candidate basis\n");
    spartan_stream_free(s);
    return NULL;
  }

  if (pring_init(&s->ring, cfg->ring_w, cfg->k) != 0) {
    say(log, "Error: pring_init failed\n");
    spartan_stream_free(s);
    return NULL;
  }
  if (pring_init(&s->cand_ring, cfg->ring_w, cfg->k) != 0) {
    say(log, "Error: pring_init failed for the candidate ring\n");
    spartan_stream_free(s);
    return NULL;
  }
  return s;
}

long spartan_stream_bytes(const SpartanStream *s) {
  if (!s)
    return 0;
  const Config *cfg = &s->cfg;
  // long: ring_w * m overflows an int for long windows over many channels
  long m = cfg->m, k = cfg->k, w = cfg->warmup, rw = cfg->ring_w;
  long dbl = 0, ints = 0;

  dbl += 2 * m;            // win, xc
  dbl += 5 * k;            // y, y_cand, ev, ev_live, angles
  ints += 3 * k;           // bits, alphabet_arr, perm
  dbl += k * MAX_ALPHABET; // bkpt
  if (s->warm_x)
    dbl += w * m; // freed when epoch 0 opens
  if (s->warmup_proj)
    dbl += w * k;
#ifndef STAGING_A
  dbl += rw * m; // win_ring: whole windows, default build only
#endif
  dbl += k * (k + 1);           // angles_scratch
  dbl += 2 * k * k + k + 2 * m; // advance_scratch
  dbl += 4 * (k * m +
              m); // oja_live, oja_avg, oja_frozen, oja_cand: v (k*m) + u (m)
  dbl += m;       // my_stats.mean
  dbl += 2 * (rw * k + 2 * k); // ring, cand_ring: buf (ring_w*k) + s1 + s2
  if (s->run_win)
    dbl += m; // only once frames are attached
  if (s->have_reader)
    dbl += (long)cfg->m_time * cfg->d; // the reader's own ring

  return (long)sizeof(*s) + dbl * (long)sizeof(double) +
         ints * (long)sizeof(int);
}

SpartanStream *spartan_stream_open(const char *settings, FILE *log) {
  Config cfg;
  RunOptions run;
  if (config_load_text(settings, &cfg, &run) != 0)
    return NULL;
  return spartan_stream_create(&cfg, log);
}

long spartan_stream_settings(const SpartanStream *s, char *buf, long cap) {
  // open_memstream: a FILE* that writes into memory it grows itself, so
  // config_dump, which prints to a FILE*, needs no change and no size guess
  char *text = NULL;
  size_t len = 0;
  FILE *f = open_memstream(&text, &len);
  if (!f)
    return -1;
  RunOptions run;
  Config unused;
  config_defaults(&unused, &run); /* only the file keys, which mean nothing
                                     here: input builtin, words to stdout */
  config_dump(f, &s->cfg, &run);
  fprintf(f, "# const MAX_ALPHABET = %d\n", MAX_ALPHABET);
  fprintf(f, "# const SPARTAN_EPS = %.17g\n", SPARTAN_EPS);
  fclose(f); /* len is final only after the close */
  if (buf && cap > 0) {
    long n = (long)len < cap - 1 ? (long)len : cap - 1;
    memcpy(buf, text, (size_t)n);
    buf[n] = '\0';
  }
  free(text);
  return (long)len;
}

long spartan_stream_sizeof(int which) {
  if (which == 0)
    return (long)sizeof(SpartanStep);
  if (which == 1)
    return (long)sizeof(SpartanStats);
  return 0;
}

/* ---------------- one window ---------------- */

int spartan_stream_push(SpartanStream *s, const double *window, int *word,
                        double *resid, SpartanStep *step) {
  const Config *cfg = &s->cfg;
  FILE *log = s->log;
  step->wrote_word = 0;
  step->opened_epoch = 0;

  memcpy(s->win, window, (size_t)cfg->m * sizeof(double));
  double *win = s->win;
  double *xc = s->xc;
  s->n_seen++;

  // Channel-wise z-score normalization. Off: the raw window goes on,
  // level and amplitude included
  if (cfg->window_znorm) {
    for (int c = 0; c < cfg->d; c++) {
      znorm_row(&win[c * cfg->m_time],
                cfg->m_time); // Normalize each contiguous m_time channel
                              // slice independently inside the Mode-1
                              // unfolded window
    }
  }

  // Center window by removing the running streaming mean. xc feeds Oja
  // ONLY: Oja learns directions of spread, so it needs a centred input.
  // Every word, cut point and PCA re-basing uses win itself (see project)
  rmean_update(&s->my_stats, win);
  for (int i = 0; i < cfg->m; i++) {
    xc[i] = win[i] - s->my_stats.mean[i];
  }

  // Raw windows only: give Oja the scale z-norm would have given it.
  // lr = step / m is tuned for |xc|^2 ~ m. Divide xc by the running RMS
  // of its own size, from past and present windows only (causal):
  //   ms_n = ms_{n-1} + (|xc|^2 / m - ms_{n-1}) / n,   xc <- xc / sqrt(ms_n)
  // then cap |xc| at 2*sqrt(m), the largest a z-normed xc can be
  // (|win| <= sqrt(m) and |mean| <= sqrt(m)), so one jump cannot take a
  // larger Oja step than the z-normed pipeline ever takes. Words never see
  // this: they use win. Off with window_znorm, so that path is unchanged
  if (!cfg->window_znorm) {
    double sq = dot_product(xc, xc, cfg->m);
    s->oja_ms_n++;
    s->oja_ms += (sq / cfg->m - s->oja_ms) / (double)s->oja_ms_n;
    if (s->oja_ms > SPARTAN_EPS) {
      double sc = 1.0 / sqrt(s->oja_ms);
      double cap = 2.0 * sqrt((double)cfg->m);
      if (sc * sqrt(sq) > cap)
        sc = cap / sqrt(sq);
      for (int i = 0; i < cfg->m; i++)
        xc[i] *= sc;
    }
  }

  // Online PCA update via Oja's rule
  oja_update(&s->oja_live, xc, cfg->lr);

  // And the smoothed copy follows it. Oja never settles, so freezing one
  // point of its wandering freezes the whole wander with it; the average
  // cancels what the wandering adds.
  if (oja_blend(&s->oja_avg, &s->oja_live, cfg->beta) != 0) {
    say(log, "Error: oja_blend rejected its arguments\n");
    return -1;
  }

  // Periodically monitor subspace drift and restore orthonormality
  if (s->n_seen % cfg->gs_period == 0) {
    double d_err, l_err;
    oja_orthonormality_error(&s->oja_live, &d_err, &l_err);
    if (d_err > s->worst_dot_seen)
      s->worst_dot_seen = d_err;
    if (l_err > s->worst_len_seen)
      s->worst_len_seen = l_err;

    /* The guarantee is stated about the basis that WRITES, and that is now
       the smoothed one, so its drift is the number with meaning. The raw
       one is kept because it is the early warning that the step is too big.
     */
    double da_err, la_err;
    oja_orthonormality_error(&s->oja_avg, &da_err, &la_err);
    if (da_err > s->worst_dot_avg)
      s->worst_dot_avg = da_err;
    if (la_err > s->worst_len_avg)
      s->worst_len_avg = la_err;

    gram_schmidt(&s->oja_live);
    /* The average of unit vectors is not a unit vector and the average of
       perpendicular ones is not perpendicular, so the smoothed copy needs
       straightening too, at the same moment. */
    gram_schmidt(&s->oja_avg);
    if (s->have_bkpt && s->n_seen % cfg->angle_period == 0) {
      double theta_max = 0.0;
      int ang_rc = subspace_angles(&s->oja_frozen, &s->oja_avg,
                                   s->angles_scratch, s->angles, &theta_max);
      if (ang_rc != 0) {
        say(log,
            "Warning: subspace_angles returned '%d' at window '%ld', "
            "measurement skipped\n",
            ang_rc, s->n_seen - 1);
      } else {
        double theta_noise = 0.0;
        int noise_rc = subspace_angles(&s->oja_avg, &s->oja_live,
                                       s->angles_scratch, NULL, &theta_noise);
        if (noise_rc != 0) {
          say(log,
              "Warning: noise reference returned '%d' at window '%ld', "
              "reported as zero\n",
              noise_rc, s->n_seen - 1);
          theta_noise = 0.0;
        } else if (theta_noise > s->worst_noise) {
          s->worst_noise = theta_noise;
        }
#ifdef STAGING_A
        if (s->theta_prev_at >= 0) {
          long elapsed = s->n_seen - s->theta_prev_at;
          double sample = (theta_max - s->theta_prev) / (double)elapsed;

          if (!s->have_rate) {
            s->theta_rate = sample;
            s->have_rate = 1;
          } else {
            s->theta_rate =
                (1.0 - RATE_BLEND) * s->theta_rate + RATE_BLEND * sample;
          }

          if (s->theta_rate > s->worst_rate)
            s->worst_rate = s->theta_rate;
        }
        s->theta_prev = theta_max;
        s->theta_prev_at = s->n_seen;

        /* How much angle is left before the policy, and how much the basis
 will travel while a fresh ring fills. Both in radians */
        double remaining = cfg->theta_threshold - theta_max;
        double travel = s->theta_rate * (double)cfg->ring_w;
        if (travel < 0.0) {
          /* A basis coming back toward the frozen one needs no head start.
             Clamping here rather than testing the sign later keeps the
             condition below a single expression */
          travel = 0.0;
        }

        if (!s->warned_infeasible && travel >= cfg->theta_threshold) {
          /* A verdict on the configuration, not on the data: at this rate
             the basis crosses the entire policy in fewer windows than the
             preparation needs, so no warning level can arrive in time.
             Printed once, because it would otherwise repeat every reading
           */
          say(log,
              "Warning: at %.4f deg per window the basis crosses the "
              "whole %.2f deg policy in fewer than ring_window %d "
              "windows, so no warning level can prepare in time. Lower "
              "step, raise theta_threshold_deg, or lower ring_window\n",
              s->theta_rate / SPARTAN_DEG_TO_RAD,
              cfg->theta_threshold / SPARTAN_DEG_TO_RAD, cfg->ring_w);
          s->warned_infeasible = 1;
        }

        /* The latch. Once staging begins there is a snapshot and a filling
           ring behind it, so a rate that drops must not undo it: restarting
           would throw the collection away and could repeat forever on a
           wobbly rate, never finishing one ring.
           The margin is the travel we need plus the noise reference, which
           covers where we are now. It does NOT cover the error in the rate
           itself; that shows up as occasional lateness and is measured as
           the overshoot */
        if (!s->staging && remaining <= travel + theta_noise) {
          s->staging = 1;
          say(log, "warn,%ld,%.9f,%.9f,%.9f\n", s->n_seen - 1, theta_max,
              travel, theta_noise);
          /* The candidate. Plain, it is where the data is NOW, which is
             already behind by the time it takes over: that gap is the
             staleness the run reports, and inside the new epoch the angle
             then runs all the way to the policy.
             With freeze_ahead it is pushed further along the SAME motion,
             so the epoch opens AHEAD of the data and the angle runs from
             roughly minus half to plus half instead, which halves the
             worst angle inside the epoch.
                 f = (theta_max + freeze_ahead * threshold) / theta_max
             A wrong prediction costs tightness and nothing else: the
             bound is computed from the two real bases at translation time
             and never reads this. */
          int cand_rc;
          double f = 0.0;
          if (cfg->freeze_ahead > 0.0 && theta_max > SPARTAN_EPS) {
            f = (theta_max + cfg->freeze_ahead * cfg->theta_threshold) /
                theta_max;
            if (f > FREEZE_AHEAD_MAX)
              f = FREEZE_AHEAD_MAX;
          }
          if (f > 1.0) {
            cand_rc = subspace_advance(&s->oja_frozen, &s->oja_avg, f,
                                       &s->oja_cand, s->advance_scratch);
            if (cand_rc != 0) {
              /* Predicting is optional, so a refusal falls back to the
                 plain snapshot rather than stopping the run. */
              say(log,
                  "Warning: subspace_advance returned '%d' at window "
                  "'%ld', freezing where the data is instead\n",
                  cand_rc, s->n_seen - 1);
              cand_rc = oja_copy_from(&s->oja_cand, &s->oja_avg);
            } else {
              say(log, "ahead,%ld,%.6f\n", s->n_seen - 1, f);
            }
          } else {
            cand_rc = oja_copy_from(&s->oja_cand, &s->oja_avg);
          }
          if (cand_rc != 0) {
            say(log, "Error: could not snapshot candidate basis, returned %d\n",
                cand_rc);
            return -1;
          }
          pring_reset(&s->cand_ring);
          s->cand_ready = 0;
        }
#endif
        if (theta_max > cfg->theta_threshold) {
          if (s->was_below) {
            double over = theta_max - cfg->theta_threshold;
            if (over > s->worst_over)
              s->worst_over = over;
          }
          s->was_below = 0;

          if (s->n_seen >= s->quiet_until) {
            say(log, "cut,%ld,%.9f,%.9f,%.9f\n", s->n_seen - 1, theta_max,
                theta_max - cfg->theta_threshold, theta_noise);
            s->quiet_until = s->n_seen + cfg->warmup;
          }
#ifdef STAGING_A
          if (s->staging && s->cand_ready) {
#else
          // The ring is full from the end of the warm-up on, since the
          // warm-up windows went into it too, so this is always ready
          if (s->win_count == cfg->ring_w) {
#endif
            double new_score = 0.0;
#ifndef STAGING_A
            // The new basis is exact PCA on the last ring_w windows, cut
            // on their projections: the same operation as the warm-up.
            // warm_pca centres by the ring's own mean internally; the
            // projections below are of the windows as stored, uncentred
            if (oja_copy_from(&s->oja_cand, &s->oja_avg) != 0)
              return -1;
            int pr = warm_pca(s->win_ring, s->win_count, cfg->m, &s->oja_cand);
            say(log, "rebase_pca,%ld,%d\n", s->n_seen - 1, pr);
            pring_reset(&s->cand_ring);
            for (int r = 0; r < s->win_count; r++) {
              project(&s->oja_cand, &s->win_ring[(size_t)r * cfg->m],
                      s->y_cand);
              pring_push(&s->cand_ring, s->y_cand);
            }
#endif
            if (build_dictionary(cfg, s->cand_ring.buf, s->cand_ring.count,
                                 "rebasis", s->perm, s->ev, s->bits,
                                 s->alphabet_arr, s->bkpt, &new_score,
                                 log) !=
                0) // Pass flat ring buffer directly, column variance and
                   // quantiles are invariant to circular row order
            {
              say(log, "Error: could not build candidate dictionary "
                       "at re-basing\n");
              return -1;
            }
            /* How far the incoming basis already is from the data on the
             * day it starts work. theta_max measures the gap we are fixing;
             * this measures the gap the fix leaves behind. The candidate
             * was frozen at the warn, and whatever the subspace did between
             * the warn and now, it did without it.
             *
             *   staleness = angle(oja_cand, oja_avg) [radians]
             *
             * A re-basing buys theta_max - staleness. Zero staleness is a
             * perfect replacement; staleness equal to theta_max means it
             * bought nothing.
             *
             * Both bases must be orthonormal or these are not angles.
             * oja_avg was straightened at the top of this block; oja_cand
             * is a copy of a straightened basis that no oja_update ever
             * touches. */
            double staleness = 0.0;
            int stale_rc = subspace_angles(&s->oja_cand, &s->oja_avg,
                                           s->angles_scratch, NULL, &staleness);
            if (stale_rc != 0) {
              say(log,
                  "Warning: staleness reference returned '%d' at window "
                  "'%ld', "
                  "reported as zero\n",
                  stale_rc, s->n_seen - 1);
              staleness = 0.0;
            }
            if (staleness > s->worst_stale)
              s->worst_stale = staleness;
            /* Reorder, keep the orientation against the outgoing
               basis, promote. cand_ring is what the cut points came
               from, so a flip negates its column too. */
            if (promote_basis(&s->oja_frozen, &s->oja_cand, &s->cand_ring,
                              s->perm, s->alphabet_arr, s->bkpt,
                              s->angles_scratch, 1, s->n_seen - 1, log) != 0)
              return -1;
            s->symbol_basis = &s->oja_frozen;
            pring_reset(&s->ring);
#ifndef STAGING_A
            // Oja restarts from the new basis, so the angle starts clean
            oja_copy_from(&s->oja_avg, &s->oja_frozen);
            oja_copy_from(&s->oja_live, &s->oja_frozen);
#endif

#ifdef STAGING_A
            s->staging = 0;
            s->cand_ready = 0;
#endif
#ifdef STAGING_A
            s->theta_prev_at = -1;
#endif
            /* The angles restart against the basis that just took over. */
            s->epoch_start = s->n_seen;

            s->n_epochs++;
            opened(step, s->n_epochs, s->n_seen - 1, 2, theta_max, staleness,
                   new_score);
            say(log, "rebasis,%ld,%.9f,%.9f,%.6f\n", s->n_seen - 1, theta_max,
                staleness, new_score);

            if (s->late_since >= 0) {
              long late = s->n_seen - s->late_since;
              if (late > s->worst_late)
                s->worst_late = late;
            }
            s->late_since = -1;

          } else {
            if (s->late_since < 0) {
              s->late_since = s->n_seen;
            }
          }
        } else {
          s->was_below = 1;
          s->late_since = -1;
        }
        say(log, "angle,%ld,%.9f", s->n_seen - 1, theta_max);
        for (int j = 0; j < cfg->k; j++)
          say(log, ",%.9f", s->angles[j]);
#ifdef STAGING_A
        say(log, ",%.9f,%.9f", theta_noise, s->theta_rate);
#else
        // no rate is estimated; 0 keeps the column layout of the log line
        say(log, ",%.9f,%.9f", theta_noise, 0.0);
#endif
        /* The k per-plane rates, in degrees per window, taken straight
           from the displacement since the epoch opened rather than from a
           difference of two readings. Measured, REPORTED, and deliberately
           not fed to the warn above: an average over the whole epoch is
           dominated by the fast start and fires the warning too early,
           which was measured to make staleness worse. A single scalar also
           hides which directions are moving and which stand still, and
           that difference is what says whether the drift has a direction
           worth predicting or is a random walk. */
        long elapsed_ep = s->n_seen - s->epoch_start;
        for (int j = 0; j < cfg->k; j++) {
          double rj =
              (elapsed_ep > 0) ? s->angles[j] / (double)elapsed_ep : 0.0;
          say(log, ",%.9f", rj / SPARTAN_DEG_TO_RAD);
        }
        say(log, "\n");
      }
    }
  }

#ifndef STAGING_A
  memcpy(&s->win_ring[(size_t)s->win_pos * cfg->m], win,
         (size_t)cfg->m * sizeof(double));
  s->win_pos = (s->win_pos + 1) % cfg->ring_w;
  if (s->win_count < cfg->ring_w)
    s->win_count++;
#endif
  // Project the z-normed window, nothing subtracted, onto the epoch's basis
  project(s->symbol_basis, win, s->y);
  pring_push(&s->ring, s->y);

#ifdef STAGING_A
  if (s->staging) {
    project(&s->oja_cand, win, s->y_cand);
    pring_push(&s->cand_ring, s->y_cand);

    if (!s->cand_ready && s->cand_ring.count == s->cand_ring.cap) {
      s->cand_ready = 1;
      say(log, "ready,%ld\n", s->n_seen - 1);
    }
  }
#endif

  // Warmup phase: collect projections to establish DAA bit allocation and
  // breakpoints
  if (!s->have_bkpt) {
    for (int j = 0; j < cfg->k; j++) {
      s->warmup_proj[s->warm_count * cfg->k + j] =
          s->y[j]; // Append k-dimensional projection into row warm_count of
                   // flat warmup matrix
    }
    // Keep the window itself: the epoch-0 basis is computed from these,
    // not from Oja's estimate
    memcpy(&s->warm_x[(size_t)s->warm_count * cfg->m], win,
           (size_t)cfg->m * sizeof(double));
    s->warm_count++;

    if (s->warm_count == cfg->warmup) {
      /* The epoch-0 basis is exact PCA on the warm-up windows, started
         from where Oja got to. Measured on the tsb streams: Oja alone
         needed 2200 to 4400 windows to find the weakest planted part,
         and every type 2 before that was it still converging; PCA on 256
         windows already finds all of it. From here Oja only tracks. */
      int passes = warm_pca(s->warm_x, s->warm_count, cfg->m, &s->oja_avg);
      if (passes == -1) {
        say(log, "Error: warm_pca refused its arguments\n");
        return -1;
      }
      if (passes == -2)
        say(log,
            "Warning: warm_pca did not settle in %d passes, "
            "using the last one\n",
            WARM_PCA_MAX_PASSES);
      else
        say(log, "warm_pca,%d passes\n", passes);
      if (oja_copy_from(&s->oja_live, &s->oja_avg) != 0) {
        say(log, "Error: could not seed the live basis\n");
        return -1;
      }
      // The projections collected during the warm-up were on Oja's basis;
      // the dictionary must be cut on the basis that will write
      for (int r = 0; r < s->warm_count; r++)
        project(&s->oja_avg, &s->warm_x[(size_t)r * cfg->m],
                &s->warmup_proj[r * cfg->k]);
      free(s->warm_x);
      s->warm_x = NULL;

      double warm_score = 0.0;
      if (build_dictionary(cfg, s->warmup_proj, s->warm_count, "warmup",
                           s->perm, s->ev, s->bits, s->alphabet_arr, s->bkpt,
                           &warm_score, log) != 0) {
        say(log, "Error: Could not build dictionary\n");
        return -1;
      }
      gram_schmidt(&s->oja_live);
      gram_schmidt(&s->oja_avg);

      // Nothing to orient against yet: the incoming basis is the
      // averaged one, and promote_basis only reorders it. oja_cand is free
      // here, staging cannot start before the first dictionary exists
      if (oja_copy_from(&s->oja_cand, &s->oja_avg) != 0 ||
          promote_basis(&s->oja_frozen, &s->oja_cand, NULL, s->perm,
                        s->alphabet_arr, s->bkpt, s->angles_scratch, 0,
                        s->n_seen - 1, log) != 0) {
        say(log, "Error: Could not freeze the basis\n");
        return -1;
      }
      s->symbol_basis = &s->oja_frozen;
      opened(step, s->n_epochs, s->n_seen, 0, 0.0, 0.0, warm_score);
      pring_reset(&s->ring);
      s->have_bkpt = 1;
      /* Epoch 0 opens here. */
      s->epoch_start = s->n_seen;
      free(s->warmup_proj);
      s->warmup_proj = NULL;
    }
    return 0;
  }

  // Quantization: convert subspace coordinates into discrete symbols
  digitize(s->y, s->bkpt, cfg->k, s->alphabet_arr, word);
  // The part of the window the word leaves out, from the same projection:
  //   r = sqrt(|win|^2 - |y|^2)   [units of the window]
  if (resid) {
    double dd = dot_product(win, win, (size_t)cfg->m) -
                dot_product(s->y, s->y, (size_t)cfg->k);
    *resid = sqrt(dd > 0.0 ? dd : 0.0);
  }
  s->n_words++;
  step->wrote_word = 1;

  if (s->n_seen % cfg->ring_w == 0)
    pring_refresh(&s->ring);

  if (s->ring.count == s->ring.cap) {
    pring_importances(&s->ring, s->ev_live);
    double gap = daa_gap(s->ev_live, cfg->k, cfg->total_bits, cfg->lambda, NULL,
                         s->bits);
    say(log, "gap,%ld,%.6f\n", s->n_seen - 1, gap);

    /* Type 1: same directions, new split and cut points. Same subspace in
       a new row order, so the angle to the last epoch is 0 and the
       cross-epoch bound pays no slack.
       Checked once per ring_w windows, when the ring was just re-summed,
       so each check sees fresh windows and a near tie cannot flip the
       split back and forth (stationary data: 17 re-splits checking every
       window, 1 checking once per ring).
       Allowed while staging: staging is released only by a type 2, so
       blocking there could block type 1 for the whole run. Row order does
       not affect the angle test, the staleness or the type 2 orientation
       check. */
    if (gap > 0.0 && s->n_seen % cfg->ring_w == 0) {
      double new_score = 0.0;
      if (build_dictionary(cfg, s->ring.buf, s->ring.count, "realloc", s->perm,
                           s->ev, s->bits, s->alphabet_arr, s->bkpt, &new_score,
                           log) != 0) {
        say(log, "Error: could not build the type 1 dictionary\n");
        return -1;
      }
      // build_dictionary reordered ring's columns in place, so its sums
      // are in the old order until recomputed
      pring_refresh(&s->ring);
      // Same basis, new row order: reordered in place
      if (promote_basis(&s->oja_frozen, &s->oja_frozen, &s->ring, s->perm,
                        s->alphabet_arr, s->bkpt, s->angles_scratch, 1,
                        s->n_seen - 1, log) != 0)
        return -1;
      s->n_epochs++;
      s->n_type1++;
      // This window's word was already written with the old split, so
      // the new epoch starts with the next one
      opened(step, s->n_epochs, s->n_seen, 1, 0.0, 0.0, new_score);
      say(log, "realloc,%ld,%.6f,%.6f\n", s->n_seen - 1, gap, new_score);
    }
  }
  return 0;
}

/* ---------------- a whole array of frames ---------------- */

int spartan_stream_attach(SpartanStream *s, const double *frames,
                          long n_values) {
  const Config *cfg = &s->cfg;
  if (s->have_reader) {
    stream_free(&s->reader);
    s->have_reader = 0;
  }
  if (!s->run_win) {
    s->run_win = calloc((size_t)cfg->m, sizeof(double));
    if (!s->run_win) {
      say(s->log, "Error: Memory allocation failed\n");
      return -1;
    }
  }
  // The same reader the CLI uses for a file, fed from memory instead, so
  // the windows are cut exactly as the CLI cuts them
  if (stream_init_array(&s->reader, frames, n_values, cfg->d, cfg->m_time,
                        cfg->stride) != 0) {
    say(s->log, "Error: %ld values cannot be read as frames of %d channels\n",
        n_values, cfg->d);
    return -1;
  }
  s->have_reader = 1;
  return 0;
}

long spartan_stream_run(SpartanStream *s, int *words, double *resid,
                        long *window, long cap, SpartanStep *step, int *done) {
  const Config *cfg = &s->cfg;
  long n = 0;
  *done = 0;
  step->wrote_word = 0;
  step->opened_epoch = 0;
  if (!s->have_reader) {
    say(s->log, "Error: spartan_stream_run with no frames attached\n");
    return -1;
  }
  while (n < cap) {
    if (!stream_next(&s->reader, s->run_win)) {
      *done = 1;
      break;
    }
    if (spartan_stream_push(s, s->run_win, &words[(size_t)n * cfg->k],
                            resid ? &resid[n] : NULL, step) != 0)
      return -1;
    if (step->wrote_word) {
      window[n] = s->n_seen - 1;
      n++;
    }
    // Back to the caller while this epoch's dictionary and basis are the
    // current ones: the next window could already be written by them
    if (step->opened_epoch)
      break;
  }
  return n;
}

/* ---------------- reading the state ---------------- */

const Config *spartan_stream_config(const SpartanStream *s) { return &s->cfg; }

void spartan_stream_dictionary(const SpartanStream *s, double *ev, int *bits,
                               int *alphabet, double *bkpt) {
  int k = s->cfg.k;
  memcpy(ev, s->ev, (size_t)k * sizeof(double));
  memcpy(bits, s->bits, (size_t)k * sizeof(int));
  memcpy(alphabet, s->alphabet_arr, (size_t)k * sizeof(int));
  memcpy(bkpt, s->bkpt, (size_t)k * MAX_ALPHABET * sizeof(double));
}

void spartan_stream_basis(const SpartanStream *s, double *v) {
  memcpy(v, s->oja_frozen.v,
         (size_t)s->oja_frozen.k * (size_t)s->oja_frozen.m * sizeof(double));
}

void spartan_stream_stats(const SpartanStream *s, SpartanStats *out) {
  out->n_seen = s->n_seen;
  out->n_words = s->n_words;
  out->n_epochs = s->n_epochs;
  out->n_type1 = s->n_type1;
  out->worst_dot_seen = s->worst_dot_seen;
  out->worst_len_seen = s->worst_len_seen;
  out->worst_dot_avg = s->worst_dot_avg;
  out->worst_len_avg = s->worst_len_avg;
  out->worst_noise = s->worst_noise;
  out->worst_over = s->worst_over;
  out->worst_stale = s->worst_stale;
  out->worst_late = s->worst_late;
#ifdef STAGING_A
  out->worst_rate = s->worst_rate;
#else
  out->worst_rate = 0.0;
#endif
}
