#ifndef CONFIG_H
#define CONFIG_H

#include <stdio.h>

#include "spartan.h"

#define CFG_PATH_MAX 512

typedef struct {
  char input[CFG_PATH_MAX];
  char words_out[CFG_PATH_MAX];
  char out_dir[CFG_PATH_MAX];
  int pretty;
} RunOptions;

void config_defaults(Config *cfg, RunOptions *run);

int config_load(const char *path, Config *cfg, RunOptions *run);

int config_load_text(const char *text, Config *cfg, RunOptions *run);

void config_dump(FILE *f, const Config *cfg, const RunOptions *run);

#endif
