#ifndef SPARTAN_H
#define SPARTAN_H

#include <stddef.h>

#define SPARTAN_EPS 1e-12
#define ZNORM_FLAT 1e-8
#define SPARTAN_DEG_TO_RAD 0.017453292519943295
#define MAX_ALPHABET 64
#define MAX_BITS (__builtin_ctz(MAX_ALPHABET))
#define WARM_PCA_TOL 1e-13
#define WARM_PCA_MAX_PASSES 1000
#define WARM_PCA_FLAT                                                          \
  1e-12

typedef struct {
  int k;
  int m;
  int stride;
  double step;
  double beta;
  double lr;
  double theta_threshold_deg;
  double theta_threshold;
  int gs_period;
  int angle_period;
  int warmup;
  int total_bits;
  double lambda;
  int d;
  int m_time;
  int ring_w;
  double freeze_ahead;
  int cross_epoch;
  int window_znorm;
} Config;

#define CROSS_EPOCH_SEARCH 0
#define CROSS_EPOCH_BOX 1
Config config_default(int k, int m);
Config config_default_mv(int k, int d, int m_time);

double dot_product(const double *v1, const double *v2, size_t n);
void znorm_row(double *x, int m);

typedef struct {
  double *mean;
  long n;
  int m;
} RunningMean;
int rmean_init(RunningMean *rm, int m);
void rmean_free(RunningMean *rm);
void rmean_update(RunningMean *rm, const double *x);

typedef struct {
  double *buf;
  double *s1;
  double *s2;
  int cursor;
  int count;
  int cap;
  int k;
} ProjRing;
int pring_init(ProjRing *r, int cap, int k);
void pring_free(ProjRing *r);
void pring_push(ProjRing *r, const double *y);
void pring_importances(const ProjRing *r, double *ev);
void pring_refresh(ProjRing *r);
void pring_reset(ProjRing *r);

typedef struct {
  double *v;
  double *u;
  int k, m;
} OjaPCA;
int oja_init(OjaPCA *p, int k, int m);
void oja_free(OjaPCA *p);
void oja_update(OjaPCA *p, const double *xc, double lr);
int oja_blend(OjaPCA *dst, const OjaPCA *src, double beta);
void gram_schmidt(OjaPCA *p);

int oja_copy_from(OjaPCA *dst, const OjaPCA *src);
int oja_permute_rows(OjaPCA *p, const int *perm);

void oja_orthonormality_error(const OjaPCA *p, double *max_dot,
                              double *max_len);
int svd_values(double *a, int n, double *sv, double *jacc);
int subspace_angles(const OjaPCA *frozen, const OjaPCA *live, double *scratch,
                    double *angles, double *max_angle);
int basis_det_sign(const OjaPCA *to, const OjaPCA *from, double *scratch);
int epoch_map(const OjaPCA *to, const OjaPCA *from, double *scratch,
              double *map, double *rot, double *sin_theta);
void word_box(const int *word, const double *bkpt, const int *alphabet, int k,
              double x_max, double *lo, double *hi);

void box_through(const double *map, const double *lo, const double *hi, int k,
                 double *out_lo, double *out_hi);

double residual_len(const double *y, int k, double x_norm);

double cross_epoch_mindist(const double *q_lo, const double *q_hi,
                           const double *c_lo, const double *c_hi,
                           const double *s, int k, double sin_theta, double r);
int subspace_advance(const OjaPCA *from, const OjaPCA *to, double f,
                     OjaPCA *out, double *scratch);
int warm_pca(const double *X, int n, int m, OjaPCA *p);

void project(const OjaPCA *p, const double *x, double *y);
void estimate_eigenvalues(const double *proj, int n, int k, double *ev);
void compute_breakpoints(const double *proj, int n, int k, const int *alphabet,
                         double *bkpt);
void digitize(const double *y, const double *bkpt, int k, const int *alphabet,
              int *word);

int daa_exact(int k, int total_bits, double lamda, const int *ref_bits);

int daa_allocate(const double *ev, int k, int total_bits, double lamda,
                 const int *ref_bits, int *bits, double *score);

double daa_score(const double *ev, int k, int total_bits, double lamda,
                 const int *ref_bits, const int *bits);
double daa_gap(const double *ev, int k, int total_bits, double lamda,
               const int *ref_bits, const int *bits);
#endif
