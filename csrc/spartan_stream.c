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

struct SpartanStream {
  Config cfg;
  FILE *log;

  double *win;
  double *xc;
  double *y;
  double *y_cand;
  double *bkpt;
  double *warmup_proj;
  double *warm_x;
#ifndef STAGING_A
  double *win_ring;
  int win_pos;
  int win_count;
#endif
  double *ev;
  int *bits;
  int *alphabet_arr;
  double *ev_live;
  double *angles_scratch;
  double *angles;
  double *advance_scratch;
  int *perm;

  RunningMean my_stats;
  double oja_ms;
  long oja_ms_n;
  OjaPCA oja_live;
  OjaPCA oja_avg;
  OjaPCA oja_frozen;
  OjaPCA oja_cand;
  const OjaPCA *symbol_basis;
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
  long epoch_start;
#ifdef STAGING_A
  int staging;
  int cand_ready;
#endif
  long n_epochs;
  long n_type1;
  long late_since;
  long worst_late;
  double worst_stale;
  long quiet_until;
  double worst_over;
  int was_below;

  WindowStream reader;
  int have_reader;
  double *run_win;
};

static void say(FILE *log, const char *fmt, ...) {
  if (!log)
    return;
  va_list ap;
  va_start(ap, fmt);
  vfprintf(log, fmt, ap);
  va_end(ap);
}

static int promote_basis(OjaPCA *frozen, OjaPCA *cand, ProjRing *r,
                         const int *perm, const int *alphabet, double *bkpt,
                         double *scratch, int have_prev, long at, FILE *log) {
  int k = cand->k, m = cand->m;
  int in_place = (cand == frozen);

  if (oja_permute_rows(cand, perm) != 0) {
    say(log, "Error: could not reorder the incoming basis\n");
    return -1;
  }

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
      for (int j = i; !seen[j]; j = perm[j])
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
          ev[perm[max_idx]]) {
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

  double local_score = 0.0;
  if (daa_allocate(ev, cfg->k, cfg->total_bits, cfg->lambda, NULL, bits,
                   &local_score) != 0) {
    return -1;
  }
  if (score)
    *score = local_score;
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
  if (n_proj < 10 * max_a) {
    say(log,
        "Warning: %s %d is small for largest alphabet %d, cut points will "
        "be noisy, want at least %d\n",
        why, n_proj, max_a, 10 * max_a);
  }
  compute_breakpoints(proj, n_proj, cfg->k, alphabet, bkpt);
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
      sizeof(double));
  s->angles = calloc((size_t)cfg->k, sizeof(double));
  s->perm = calloc((size_t)cfg->k, sizeof(int));
  s->alphabet_arr = calloc((size_t)cfg->k, sizeof(int));
  s->ev_live = calloc((size_t)cfg->k, sizeof(double));
  s->advance_scratch =
      calloc((size_t)(2 * cfg->k * cfg->k + cfg->k + 2 * cfg->m),
             sizeof(double));

  if (!s->win || !s->xc || !s->y || !s->y_cand || !s->bkpt || !s->warmup_proj ||
      !s->warm_x || !s->ev || !s->bits || !s->ev_live || !s->alphabet_arr ||
      !s->angles_scratch || !s->angles || !s->advance_scratch || !s->perm) {
    say(log, "Error: Memory allocation failed\n");
    spartan_stream_free(s);
    return NULL;
  }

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

  dbl += 2 * m;
  dbl += 5 * k;
  ints += 3 * k;
  dbl += k * MAX_ALPHABET;
  if (s->warm_x)
    dbl += w * m;
  if (s->warmup_proj)
    dbl += w * k;
#ifndef STAGING_A
  dbl += rw * m;
#endif
  dbl += k * (k + 1);
  dbl += 2 * k * k + k + 2 * m;
  dbl += 4 * (k * m +
              m);
  dbl += m;
  dbl += 2 * (rw * k + 2 * k);
  if (s->run_win)
    dbl += m;
  if (s->have_reader)
    dbl += (long)cfg->m_time * cfg->d;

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
  config_defaults(&unused, &run);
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

  if (cfg->window_znorm) {
    for (int c = 0; c < cfg->d; c++) {
      znorm_row(&win[c * cfg->m_time],
                cfg->m_time);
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

  oja_update(&s->oja_live, xc, cfg->lr);

  // And the smoothed copy follows it. Oja never settles, so freezing one
  // point of its wandering freezes the whole wander with it; the average
  // cancels what the wandering adds.
  if (oja_blend(&s->oja_avg, &s->oja_live, cfg->beta) != 0) {
    say(log, "Error: oja_blend rejected its arguments\n");
    return -1;
  }

  if (s->n_seen % cfg->gs_period == 0) {
    double d_err, l_err;
    oja_orthonormality_error(&s->oja_live, &d_err, &l_err);
    if (d_err > s->worst_dot_seen)
      s->worst_dot_seen = d_err;
    if (l_err > s->worst_len_seen)
      s->worst_len_seen = l_err;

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
          if (s->win_count == cfg->ring_w) {
#endif
            double new_score = 0.0;
#ifndef STAGING_A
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
            if (promote_basis(&s->oja_frozen, &s->oja_cand, &s->cand_ring,
                              s->perm, s->alphabet_arr, s->bkpt,
                              s->angles_scratch, 1, s->n_seen - 1, log) != 0)
              return -1;
            s->symbol_basis = &s->oja_frozen;
            pring_reset(&s->ring);
#ifndef STAGING_A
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
        say(log, ",%.9f,%.9f", theta_noise, 0.0);
#endif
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

  if (!s->have_bkpt) {
    for (int j = 0; j < cfg->k; j++) {
      s->warmup_proj[s->warm_count * cfg->k + j] =
          s->y[j];
    }
    memcpy(&s->warm_x[(size_t)s->warm_count * cfg->m], win,
           (size_t)cfg->m * sizeof(double));
    s->warm_count++;

    if (s->warm_count == cfg->warmup) {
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
      s->epoch_start = s->n_seen;
      free(s->warmup_proj);
      s->warmup_proj = NULL;
    }
    return 0;
  }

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
