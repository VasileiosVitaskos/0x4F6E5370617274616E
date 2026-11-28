/* Online SPARTAN - the driver.
 *
 * Reads settings from a file, pulls windows from the data file it names, and
 * writes one row of symbols per window.
 *
 *   ./spartan run.cfg         everything comes from the settings file
 *
 * The algorithm itself lives in spartan_stream.c: this file only moves data
 * between the disk and the stream. Windows in from the data file, and out
 * the words, one dictionary and one basis per epoch, the epoch index, the
 * settings in force and the run summary.
 */

#define _POSIX_C_SOURCE 200809L

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "config.h"
#include "spartan.h"
#include "spartan_stream.h"
#include "stream.h"

// Monotonic wall clock: immune to system time changes, and it measures elapsed
// time rather than CPU time, which is what we want when part of the work waits
// on a disk
static double now_seconds(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

// Open a destination file, or hand back stdout for "-"; the flag tells the
// caller whether it owns the handle and must close it
static FILE *open_sink(const char *path, int *owned) {
  *owned = 0;
  if (strcmp(path, "-") == 0)
    return stdout;
  FILE *f = fopen(path, "w");
  if (f)
    *owned = 1;
  return f;
}

// Persist the frozen dictionary as data; an analysis script needs exactly this
// to recompute distances without re-running the C
static int write_dictionary(const char *path, const Config *cfg,
                            const double *ev, const int *bits,
                            const int *alphabet, const double *bkpt) {
  FILE *f = fopen(path, "w");
  if (!f) {
    fprintf(stderr, "Error: Cannot write dictionary to '%s'\n", path);
    return -1;
  }

  fprintf(f, "pos,alphabet,bits,ev");
  for (int b = 0; b < MAX_ALPHABET; b++)
    fprintf(f, ",bkpt%d", b);
  fprintf(f, "\n");

  for (int j = 0; j < cfg->k; j++) {
    fprintf(f, "%d,%d,%d,%.17g", j, alphabet[j], bits[j], ev[j]);
    for (int b = 0; b < MAX_ALPHABET; b++) {
      double v =
          bkpt[j * MAX_ALPHABET + b]; // Index flat breakpoint table using
                                      // fixed MAX_ALPHABET row stride
      if (b >= alphabet[j])
        fprintf(f, ","); // slot unused at this position
      else if (v == DBL_MAX)
        fprintf(f, ",inf"); // the wall the symbol search always stops at
      else
        fprintf(f, ",%.17g", v);
    }
    fprintf(f, "\n");
  }

  fclose(f);
  return 0;
}

static int epoch_path(char *buf, size_t cap, const char *dir, const char *what,
                      long n) {
  int len = snprintf(buf, cap, "%s/%s_%ld.csv", dir, what, n);
  if (len < 0 || (size_t)len >= cap) {
    fprintf(stderr, "Error: path truncated or invalid for directory '%s'\n",
            dir);
    return -1;
  }
  return 0;
}

/* Writes one basis to a CSV file: one row per direction, m numbers each.
 * v holds k rows of m, row j at v[j*m] (spartan_stream_basis fills it).
 * Returns 0 on success, -1 if the file could not be opened.
 */
static int write_basis(const char *path, const double *v, int k, int m) {
  FILE *f = fopen(path, "w");
  if (!f) {
    fprintf(stderr, "Error: Cannot write basis to '%s'\n", path);
    return -1;
  }

  // Header line: dir,v0,v1,...,v(m-1)
  fprintf(f, "dir");
  for (int i = 0; i < m; i++) {
    fprintf(f, ",v%d", i);
  }
  fprintf(f, "\n");

  // One row per direction: j,v[j*m+0],v[j*m+1],...
  for (int j = 0; j < k; j++) {
    fprintf(f, "%d", j);
    for (int i = 0; i < m; i++) {
      fprintf(f, ",%.17g", v[j * m + i]);
    }
    fprintf(f, "\n");
  }

  fclose(f);
  return 0;
}

/* Writes what one epoch leaves behind: dict_n.csv, basis_n.csv and its line
 * in epochs.csv. Does nothing when no out_dir was given.
 *
 * ep       what spartan_stream_push reported (number, first window, type,
 *          theta and staleness [radians], score)
 * ev, bits, alphabet, bkpt, basis
 *          that epoch's dictionary and basis, as spartan_stream_dictionary
 *          and spartan_stream_basis copied them
 *
 * Returns 0, or -1 if a file could not be written.
 */
static int record_epoch(const RunOptions *run, FILE *epochs_f,
                        const Config *cfg, const SpartanEpoch *ep,
                        const double *ev, const int *bits, const int *alphabet,
                        const double *bkpt, const double *basis) {
  if (!run->out_dir[0])
    return 0;
  char path[512];
  if (epoch_path(path, sizeof(path), run->out_dir, "dict", ep->number) != 0 ||
      write_dictionary(path, cfg, ev, bits, alphabet, bkpt) != 0)
    return -1;
  if (epoch_path(path, sizeof(path), run->out_dir, "basis", ep->number) != 0 ||
      write_basis(path, basis, cfg->k, cfg->m) != 0)
    return -1;
  fprintf(epochs_f, "%ld,%ld,%.9f,%.9f,%.6f,%d\n", ep->number, ep->first_window,
          ep->theta, ep->staleness, ep->score, ep->type);
  return 0;
}

int main(int argc, char *argv[]) {
  Config cfg;
  RunOptions run;

  // Everything comes from the settings file, and it must name the data
  if (argc != 2) {
    fprintf(stderr, "Usage: %s settings-file\n", argv[0]);
    return EXIT_FAILURE;
  }
  if (config_load(argv[1], &cfg, &run) != 0)
    return EXIT_FAILURE;
  if (strcmp(run.input, "builtin") == 0) {
    // "builtin" is what config_defaults leaves when the file has no input
    fprintf(stderr, "Error: '%s' has no 'input = <data file>' line\n", argv[1]);
    return EXIT_FAILURE;
  }
  // Every run describes itself. Written to stderr, which is already the
  // diagnostics channel, and in a shape that can be fed straight back in as a
  // settings file
  config_dump(stderr, &cfg, &run);

  // Default exit code and safe initialization of pointers and state
  int rc = EXIT_FAILURE;
  SpartanStream *sp = NULL;
  double *win = NULL;   /* the window stream_next hands out, m */
  int *word = NULL;     /* the word of that window, k */
  double *ev = NULL;    /* an epoch's dictionary, read back to write it */
  int *bits = NULL;     /*   k */
  int *alphabet = NULL; /*   k */
  double *bkpt = NULL;  /*   k * MAX_ALPHABET */
  double *basis = NULL; /* an epoch's basis, k * m */
  FILE *out = NULL;
  FILE *epochs_f = NULL;
  int out_owned = 0;
  WindowStream stream = {0};
  long n_win = 0; /* windows read so far */
  double t_io = 0.0;
  double t_algo = 0.0;

  win = calloc((size_t)cfg.m, sizeof(double));
  word = calloc((size_t)cfg.k, sizeof(int));
  ev = calloc((size_t)cfg.k, sizeof(double));
  bits = calloc((size_t)cfg.k, sizeof(int));
  alphabet = calloc((size_t)cfg.k, sizeof(int));
  bkpt = calloc((size_t)cfg.k * MAX_ALPHABET, sizeof(double));
  basis = calloc((size_t)cfg.k * cfg.m, sizeof(double));
  if (!win || !word || !ev || !bits || !alphabet || !bkpt || !basis) {
    fprintf(stderr, "Error: Memory allocation failed\n");
    goto cleanup;
  }

  // The algorithm, with its diagnostics on stderr as before
  sp = spartan_stream_create(&cfg, stderr);
  if (!sp)
    goto cleanup;

  // The input stream
  if (stream_init_file(&stream, run.input, cfg.d, cfg.m_time, cfg.stride) !=
      0) {
    fprintf(stderr, "Error: Failed to open input '%s'\n", run.input);
    goto cleanup;
  }

  // Open the symbol sink and write the CSV header
  out = open_sink(run.words_out, &out_owned);
  if (!out) {
    fprintf(stderr, "Error: Cannot write words to '%s'\n", run.words_out);
    goto cleanup;
  }

  fprintf(out, "window");
  for (int j = 0; j < cfg.k; j++)
    fprintf(out, ",sym%d", j);
  fprintf(out, "\n");
  // The epoch index, one line per epoch. Opened with "w" so every run starts
  // a clean file
  if (run.out_dir[0]) {
    char idx_path[512];
    int len =
        snprintf(idx_path, sizeof(idx_path), "%s/epochs.csv", run.out_dir);
    if (len < 0 || (size_t)len >= sizeof(idx_path)) {
      fprintf(stderr, "Error: path truncated for '%s/epochs.csv'\n",
              run.out_dir);
      goto cleanup;
    }
    epochs_f = fopen(idx_path, "w");
    if (!epochs_f) {
      fprintf(stderr, "Error: Cannot write epoch index to '%s'\n", idx_path);
      goto cleanup;
    }
    fprintf(epochs_f,
            "epoch,first_window,theta_cut_rad,staleness_rad,score,type\n");

    // The settings this run actually used, every default resolved. The
    // tools read the run's settings from here and nowhere else, so no
    // default exists outside the C. The two compile-time constants they
    // need go in as comments, which keeps the file valid as a settings file
    len = snprintf(idx_path, sizeof(idx_path), "%s/settings.cfg", run.out_dir);
    FILE *sf = (len < 0 || (size_t)len >= sizeof(idx_path))
                   ? NULL
                   : fopen(idx_path, "w");
    if (!sf) {
      fprintf(stderr, "Error: Cannot write '%s/settings.cfg'\n", run.out_dir);
      goto cleanup;
    }
    config_dump(sf, &cfg, &run);
    fprintf(sf, "# const MAX_ALPHABET = %d\n", MAX_ALPHABET);
    fprintf(sf, "# const SPARTAN_EPS = %.17g\n", SPARTAN_EPS);
    fclose(sf);
  }
  // Main stream processing loop; reading and computing are timed separately
  // so a slow text parser can never be mistaken for a slow algorithm
  for (;;) {
    double t0 = now_seconds();
    int got = stream_next(&stream, win);
    t_io += now_seconds() - t0;
    if (!got)
      break;

    t0 = now_seconds();
    SpartanStep step;
    if (spartan_stream_push(sp, win, word, &step) != 0) {
      t_algo += now_seconds() - t0;
      goto cleanup;
    }

    // An epoch opened: write what it leaves behind, read back from the
    // stream. A type 1 opens after this window's word was written with the
    // old split, which is why its first_window is the NEXT one
    if (step.opened_epoch) {
      spartan_stream_dictionary(sp, ev, bits, alphabet, bkpt);
      spartan_stream_basis(sp, basis);
      if (record_epoch(&run, epochs_f, &cfg, &step.epoch, ev, bits, alphabet,
                       bkpt, basis) != 0) {
        t_algo += now_seconds() - t0;
        goto cleanup;
      }
    }

    // Emit symbolic representation for the current window. n_win counts the
    // windows read, the same count the stream keeps, so n_win - 1 is the
    // index of the window in hand
    n_win++;
    if (step.wrote_word) {
      fprintf(out, "%ld", n_win - 1);
      for (int j = 0; j < cfg.k; j++) {
        if (run.pretty) {
          fprintf(out, ",%c", 'a' + word[j]);
        } else {
          fprintf(out, ",%d", word[j]);
        }
      }
      fprintf(out, "\n");
    }
    t_algo += now_seconds() - t0;
  }

  // Check if the stream was aborted due to data corruption or read failure
  if (stream.err) {
    fprintf(stderr,
            "Error: Stream aborted due to invalid formatting or I/O failure\n");
    goto cleanup;
  }

  SpartanStats st;
  spartan_stream_stats(sp, &st);

  // A run that produced nothing must say so rather than look like a success
  if (st.n_seen == 0) {
    fprintf(stderr,
            "Warning: No windows produced, input is shorter than one window of "
            "%d frames\n",
            cfg.m_time);
  } else if (st.n_words == 0) {
    fprintf(stderr,
            "Warning: %ld windows seen but none symbolised, warmup is %d\n",
            st.n_seen, cfg.warmup);
  }

  // Run summary: volume, guarantee slack, and where the time actually went
  fprintf(stderr, "windows  = %ld seen, %ld symbolised\n", st.n_seen,
          st.n_words);
  fprintf(stderr,
          "drift    = overlap %.3e, length %.3e (averaged basis between "
          "straightenings; a health indicator, not the bound, since the basis "
          "that writes is straightened at the freeze)\n",
          st.worst_dot_avg, st.worst_len_avg);
  fprintf(stderr,
          "drift raw= overlap %.3e, length %.3e (raw Oja, watch it for a step "
          "that is too big)\n",
          st.worst_dot_seen, st.worst_len_seen);
  fprintf(stderr,
          "noise    = %.3f deg worst (averaged basis against the raw one, how "
          "much of any displacement is ours)\n",
          st.worst_noise / SPARTAN_DEG_TO_RAD);
#ifdef STAGING_A
  fprintf(stderr, "rate     = %.4f deg/window worst smoothed\n",
          st.worst_rate / SPARTAN_DEG_TO_RAD);
#endif
  fprintf(stderr, "overshoot= %.4f deg worst past the policy when first seen\n",
          st.worst_over / SPARTAN_DEG_TO_RAD);
  fprintf(stderr,
          "epochs   = %ld after the warm-up one: %ld type 1 (new split), "
          "%ld type 2 (new directions)\n",
          st.n_epochs, st.n_type1, st.n_epochs - st.n_type1);
  fprintf(stderr,
          "late     = %ld windows worst spent past the policy waiting for a "
          "full candidate ring\n",
          st.worst_late);
  fprintf(stderr,
          "staleness= %.3f deg worst (how far the incoming basis already was "
          "from the data when it took over)\n",
          st.worst_stale / SPARTAN_DEG_TO_RAD);
  fprintf(stderr, "time     = %.3f s reading, %.3f s algorithm\n", t_io,
          t_algo);

  rc = EXIT_SUCCESS;

cleanup:
  if (out && out_owned)
    fclose(out);
  if (epochs_f)
    fclose(epochs_f);
  free(win);
  free(word);
  free(ev);
  free(bits);
  free(alphabet);
  free(bkpt);
  free(basis);
  spartan_stream_free(sp);
  stream_free(&stream);
  return rc;
}
