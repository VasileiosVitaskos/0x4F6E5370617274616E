#ifndef SPARTAN_STREAM_H
#define SPARTAN_STREAM_H

#include <stdio.h>

#include "spartan.h"

typedef struct SpartanStream SpartanStream;

typedef struct {
  long number;
  long first_window;
  int type;
  double theta;
  double staleness;
  double score;
} SpartanEpoch;

typedef struct {
  int wrote_word;
  int opened_epoch;
  SpartanEpoch epoch;
} SpartanStep;

typedef struct {
  long n_seen;
  long n_words;
  long n_epochs;
  long n_type1;
  double worst_dot_seen, worst_len_seen;
  double worst_dot_avg, worst_len_avg;
  double worst_noise;
  double worst_over;
  double worst_stale;
  long worst_late;
  double worst_rate;
} SpartanStats;

SpartanStream *spartan_stream_create(const Config *cfg, FILE *log);

SpartanStream *spartan_stream_open(const char *settings, FILE *log);

long spartan_stream_settings(const SpartanStream *s, char *buf, long cap);

long spartan_stream_sizeof(int which);

void spartan_stream_free(SpartanStream *s);

long spartan_stream_bytes(const SpartanStream *s);

int spartan_stream_push(SpartanStream *s, const double *window, int *word,
                        double *resid, SpartanStep *step);

int spartan_stream_attach(SpartanStream *s, const double *frames,
                          long n_values);

long spartan_stream_run(SpartanStream *s, int *words, double *resid,
                        long *window, long cap, SpartanStep *step, int *done);

const Config *spartan_stream_config(const SpartanStream *s);

void spartan_stream_dictionary(const SpartanStream *s, double *ev, int *bits,
                               int *alphabet, double *bkpt);

void spartan_stream_basis(const SpartanStream *s, double *v);

void spartan_stream_stats(const SpartanStream *s, SpartanStats *out);

#endif
