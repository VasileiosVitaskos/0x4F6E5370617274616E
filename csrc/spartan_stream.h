#ifndef SPARTAN_STREAM_H
#define SPARTAN_STREAM_H

#include <stdio.h>

#include "spartan.h"

/* Online SPARTAN - the stream as a library.
 *
 * Everything the algorithm remembers between two windows lives in one
 * SpartanStream. Its fields are visible only inside spartan_stream.c: the
 * driver (main.c) and the Python binding hold a pointer and talk through the
 * functions below. The library never opens a file; what to do with an epoch
 * that opened is the caller's decision.
 *
 * Built twice, like the driver: without and with STAGING_A. The two builds
 * have different fields inside SpartanStream, which is harmless precisely
 * because nobody outside spartan_stream.c can see them.
 */
typedef struct SpartanStream SpartanStream;

/* What one window reports when it opened an epoch. */
typedef struct {
  long number;       /* epoch number; 0 is the warm-up one */
  long first_window; /* index of the first window this epoch WRITES. A type 2
                        takes over before the window in hand is projected
                        (first = this window); a type 1 is decided after its
                        word was written (first = the next window) */
  int type;          /* 0 warm-up, 1 same directions new split, 2 new
                        directions */
  double theta;      /* angle that closed the previous epoch [radians]; 0 for
                        types 0 and 1 */
  double staleness;  /* incoming basis against the data [radians]; 0 for
                        types 0 and 1 */
  double score;      /* DAA objective of the new split [no unit] */
} SpartanEpoch;

/* What one window produced. */
typedef struct {
  int wrote_word;   /* 1: the word array was filled; 0: still in the warm-up */
  int opened_epoch; /* 1: epoch below is valid; 0: nothing opened */
  SpartanEpoch epoch;
} SpartanStep;

/* The run summary, what the driver prints at the end. */
typedef struct {
  long n_seen;   /* windows pushed */
  long n_words;  /* windows that got a word */
  long n_epochs; /* epochs opened after the warm-up one, both types */
  long n_type1;  /* of those, type 1 */
  double worst_dot_seen, worst_len_seen; /* raw Oja orthonormality drift */
  double worst_dot_avg, worst_len_avg;   /* averaged basis drift */
  double worst_noise;                    /* [radians] */
  double worst_over;  /* past the policy when first seen [radians] */
  double worst_stale; /* [radians] */
  long worst_late;    /* [windows] */
  double worst_rate;  /* STAGING_A only, 0 otherwise [radians per window] */
} SpartanStats;

/**
 * @brief Allocates a stream for one run.
 *
 * @param cfg Resolved and validated settings (config_load does both), COPIED:
 * the caller may free its own after this returns.
 * @param log Where the diagnostic lines go, the ones main.c printed before
 * the library existed, or NULL for silence.
 * @return The stream, or NULL on a failed allocation (message on log).
 */
SpartanStream *spartan_stream_create(const Config *cfg, FILE *log);

/**
 * @brief Allocates a stream from settings TEXT, the format of a settings
 * file ("key = value" lines).
 *
 * The entry point for a caller with no Config of its own (the Python
 * binding): the text goes through config_load_text, so the same parser,
 * defaults and validation as the CLI apply. Keys about files (input, words,
 * out_dir, pretty) are accepted and ignored.
 *
 * @param settings Zero-terminated settings text; empty means every default.
 * @param log Diagnostics, or NULL for silence. Settings errors always go to
 * stderr, where config.c prints them.
 * @return The stream, or NULL if the settings were refused or an allocation
 * failed.
 */
SpartanStream *spartan_stream_open(const char *settings, FILE *log);

/**
 * @brief The settings in force as text, every default resolved: the same
 * text the CLI writes to settings.cfg, the two '# const' lines included.
 *
 * @param buf Where to write it, zero-terminated, at most cap bytes.
 * @param cap Size of buf [bytes].
 * @return The length of the whole text [bytes, without the terminator], or
 * -1 on failure. A return >= cap means buf was too small and holds a
 * truncated copy: call again with a buffer of return + 1.
 */
long spartan_stream_settings(const SpartanStream *s, char *buf, long cap);

/**
 * @brief sizeof(SpartanStep) for which = 0, sizeof(SpartanStats) for which
 * = 1, 0 otherwise [bytes].
 *
 * The Python binding mirrors these two structs. It compares its own sizes
 * with these at load time, so a field added on one side only stops the
 * binding with a message instead of reading shifted numbers.
 */
long spartan_stream_sizeof(int which);

/**
 * @brief Frees everything the stream allocated. NULL is allowed.
 */
void spartan_stream_free(SpartanStream *s);

/**
 * @brief Heap bytes the stream holds right now: every live allocation plus
 * the struct itself [bytes]. NULL gives 0.
 *
 * The warm-up buffers count only while they exist (freed when epoch 0
 * opens). Past epochs are the caller's and are not included.
 */
long spartan_stream_bytes(const SpartanStream *s);

/**
 * @brief Feeds one window: z-norm (if set), Oja, angle test, epochs, word.
 *
 * @param s The stream.
 * @param window d * m_time numbers, Mode-1 unfolded (the layout stream_next
 * writes). Read only: the library works on its own copy.
 * @param word k ints, filled only when step->wrote_word is 1.
 * @param resid The word's residual, sqrt(|z|^2 - |y|^2) with z the window as
 * projected and y its projection [units of the window]; written with word.
 * NULL: not computed.
 * @param step What happened; always written.
 * @return 0, or -1 if a step inside refused (message on log). After -1 the
 * stream must only be freed.
 *
 * Edge cases:
 *   At most ONE epoch opens per window: a type 2 empties the ring, so the
 *   type 1 test, which needs a full ring, cannot fire in the same window, and
 *   epoch 0 opens in a window that writes no word.
 */
int spartan_stream_push(SpartanStream *s, const double *window, int *word,
                        double *resid, SpartanStep *step);

/**
 * @brief Hands the stream a whole array of frames, to be read by
 * spartan_stream_run.
 *
 * @param frames n_values numbers, frame after frame, channels numbers per
 * frame (the layout of a data file, one frame per line). NOT copied: the
 * array must stay alive and unchanged until spartan_stream_run reports done,
 * or until the next attach or the free.
 * @param n_values Length of frames; must be a multiple of channels.
 * @return 0, or -1 if the length does not divide into frames.
 */
int spartan_stream_attach(SpartanStream *s, const double *frames,
                          long n_values);

/**
 * @brief Pushes the attached frames through the stream, window after window,
 * inside the C: the same windows, in the same order, as the CLI reads from a
 * file.
 *
 * Returns to the caller when the frames run out (*done = 1), when cap words
 * were written, or right after a window that opened an epoch
 * (step->opened_epoch = 1): the epoch's dictionary and basis can then be
 * read before any later window could change them. Call again to go on.
 *
 * @param words Room for cap words, k ints each, filled from words[0].
 * @param resid Room for cap residuals, resid[i] the residual of word i (see
 * spartan_stream_push); NULL: not computed.
 * @param window Room for cap indices: window[i] is the window word i belongs
 * to, counted from 0 over every window, the warm-up included (the first
 * column of the CLI's words.csv).
 * @param cap Words that fit in words and window.
 * @param step The last window pushed.
 * @param done Set to 1 when the frames are used up.
 * @return Words written, or -1 on a refusal inside (message on log).
 */
long spartan_stream_run(SpartanStream *s, int *words, double *resid,
                        long *window, long cap, SpartanStep *step, int *done);

/**
 * @brief The settings in force, every default resolved.
 */
const Config *spartan_stream_config(const SpartanStream *s);

/**
 * @brief Copies the CURRENT epoch's dictionary into caller arrays.
 *
 * @param ev k doubles, the importances [no unit, they add up to 1].
 * @param bits k ints.
 * @param alphabet k ints, 2^bits.
 * @param bkpt k * MAX_ALPHABET doubles, row j starts at j * MAX_ALPHABET.
 *
 * Called right after a push that opened an epoch, this is that epoch's.
 */
void spartan_stream_dictionary(const SpartanStream *s, double *ev, int *bits,
                               int *alphabet, double *bkpt);

/**
 * @brief Copies the CURRENT epoch's basis, k rows of m, into v (k*m doubles,
 * row j starts at v[j*m]).
 */
void spartan_stream_basis(const SpartanStream *s, double *v);

/**
 * @brief Copies the run summary into out.
 */
void spartan_stream_stats(const SpartanStream *s, SpartanStats *out);

#endif /* SPARTAN_STREAM_H */
