#include "spartan.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

double dot_product(const double *v1, const double *v2, size_t n) {
  double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
  size_t i = 0;
  double t_sum = 0.0;
  if (n >= 4) {
    for (; i <= n - 4;
         i += 4) { // Unroll 4x into independent accumulators to break FMA
                   // latency chains and enable SIMD vectorization
      sum0 += v1[i] * v2[i];
      sum1 += v1[i + 1] * v2[i + 1];
      sum2 += v1[i + 2] * v2[i + 2];
      sum3 += v1[i + 3] * v2[i + 3];
    }
  }
  t_sum = sum0 + sum1 + sum2 + sum3;
  for (; i < n; i++) {
    t_sum += v1[i] * v2[i];
  }
  return t_sum;
}

void znorm_row(double *x, int m) {
  double sum = 0.0;
  double variance = 0.0;
  double mean, std_dev;

  for (int i = 0; i < m; i++) {
    sum += x[i];
  }
  mean = sum / m;

  for (int i = 0; i < m; i++) {
    /* d * d, not pow(d, 2). glibc's pow is not always correctly rounded
       (measured: 1 ulp off d * d in 16643 of 2e7 random values), and gcc
       turns pow(d, 2) into d * d at -O2 but calls pow at -O0, so the debug
       and the optimised builds wrote bases that differed in the last bit.
       numpy's (x - mean) ** 2 in the reference is d * d as well. */
    double d = x[i] - mean;
    variance += d * d;
  }

  double sd = sqrt(variance / m);
  if (sd <= ZNORM_FLAT * (1.0 + fabs(mean))) {
    for (int i = 0; i < m; i++)
      x[i] = 0.0;
    return;
  }
  std_dev = sd + SPARTAN_EPS;

  double inv_std_dev = 1.0 / std_dev;
  for (int i = 0; i < m; i++) {
    x[i] = (x[i] - mean) * inv_std_dev;
  }
}

int rmean_init(RunningMean *rm, int m) {
  if (m <= 0)
    return -1;
  rm->mean = calloc((size_t)m, sizeof(double));
  if (!rm->mean)
    return -1;
  rm->n = 0;
  rm->m = m;
  return 0;
}

void rmean_free(RunningMean *rm) {
  free(rm->mean);
  rm->mean = NULL;
  rm->n = 0;
  rm->m = 0;
}

void rmean_update(RunningMean *rm, const double *x) {
  int m = rm->m;
  rm->n++;
  for (int i = 0; i < m; i++)
    rm->mean[i] += (x[i] - rm->mean[i]) / rm->n;
}

void pring_free(ProjRing *r) {
  if (!r)
    return;
  free(r->buf);
  free(r->s1);
  free(r->s2);
  memset(r, 0, sizeof(*r));
}

int pring_init(ProjRing *r, int cap, int k) {
  if (!r || cap < 2 || k < 1)
    return -1;
  memset(r, 0, sizeof(*r));
  r->buf = calloc((size_t)cap * k, sizeof(double));
  r->s1 = calloc((size_t)k, sizeof(double));
  r->s2 = calloc((size_t)k, sizeof(double));
  if (!r->buf || !r->s1 || !r->s2) {
    pring_free(r);
    return -1;
  }
  r->cap = cap;
  r->k = k;
  return 0;
}

void pring_push(ProjRing *r, const double *y) {
  double *row =
      &r->buf[(size_t)r->cursor *
              r->k];

  if (r->count == r->cap) {
    for (int j = 0; j < r->k; j++) {
      double old_val = row[j];
      r->s1[j] -= old_val;
      r->s2[j] -= old_val * old_val;
    }
  } else {
    r->count++;
  }

  for (int j = 0; j < r->k; j++) {
    row[j] = y[j];
    r->s1[j] += y[j];
    r->s2[j] += y[j] * y[j];
  }

  if (++r->cursor == r->cap) {
    r->cursor = 0;
  }
}

void pring_importances(const ProjRing *r, double *ev) {
  int n = r->count;
  if (n < 1) {
    for (int j = 0; j < r->k; j++)
      ev[j] = 1.0 / r->k;
    return;
  }
  double total = 0.0;
  for (int j = 0; j < r->k; j++) {
    double mean = r->s1[j] / n;
    double var =
        r->s2[j] / n -
        mean * mean; // Compute variance via E[Y^2] - (E[Y])^2 and clamp below
                     // at 0.0 to absorb floating-point cancellation
    if (var < 0.0)
      var = 0.0;

    ev[j] = var;
    total += var;
  }
  if (total < SPARTAN_EPS) {
    for (int j = 0; j < r->k; j++)
      ev[j] = 1.0 / r->k;
    return;
  }
  for (int j = 0; j < r->k; j++)
    ev[j] /= total;
}

void pring_refresh(ProjRing *r) {
  if (r == NULL) {
    return;
  }

  memset(r->s1, 0, (size_t)r->k * sizeof(double));
  memset(r->s2, 0, (size_t)r->k * sizeof(double));

  for (int i = 0; i < r->count; i++) {
    const double *row = &r->buf[(size_t)i * r->k];
    for (int j = 0; j < r->k; j++) {
      double val = row[j];
      r->s1[j] += val;
      r->s2[j] += val * val;
    }
  }
}

void pring_reset(ProjRing *r) {
  if (r == NULL || r->buf == NULL) {
    return;
  }
  r->cursor = 0;
  r->count = 0;
  memset(r->s1, 0, (size_t)r->k * sizeof(double));

  memset(r->s2, 0, (size_t)r->k * sizeof(double));

  memset(r->buf, 0, (size_t)r->cap * (size_t)r->k * sizeof(double));
}

int oja_init(OjaPCA *p, int k, int m) {
  if (k > m || k <= 0 || m <= 0)
    return -1;

  p->k = k;
  p->m = m;

  p->v = calloc((size_t)k * m, sizeof(double));
  if (!p->v)
    return -1;

  p->u = calloc((size_t)m, sizeof(double));
  if (!p->u) {
    free(p->v);
    p->v = NULL;
    return -1;
  }

  /* Start from k dense directions, pseudo-random with a fixed seed, made
   orthonormal. An axis start is blind to data that lives off its k axes:
   there V C = 0 and neither Oja nor warm_pca ever moves. A dense start
   sees every direction; the fixed seed makes every run the same. */
  unsigned long long s = 0x9E3779B97F4A7C15ULL;
  for (int i = 0; i < k * m; i++) {
    s ^= s << 13; /* xorshift64: a cheap, fixed sequence of 64-bit numbers */
    s ^= s >> 7;
    s ^= s << 17;
    p->v[i] = (double)(s >> 11) / 9007199254740992.0 -
              0.5; /* top 53 bits / 2^53: uniform in [-0.5, 0.5) */
  }
  gram_schmidt(p);

  return 0;
}

void oja_free(OjaPCA *p) {
  free(p->v);
  p->v = NULL;
  free(p->u);
  p->u = NULL;
  p->k = 0;
  p->m = 0;
}

void oja_update(OjaPCA *p, const double *xc, double lr) {
  int k = p->k, m = p->m;
  double *u = p->u;

  for (int i = 0; i < m; i++)
    u[i] = xc[i];

  for (int j = 0; j < k; j++) {
    double *vj = &p->v[j * m];
    double y = dot_product(u, vj, m);
    for (int i = 0; i < m; i++) {
      vj[i] += lr * y * (u[i] - y * vj[i]);
    }

    double d = dot_product(u, vj, m);

    for (int i = 0; i < m; i++) {
      u[i] -= d * vj[i];
    }
  }
}

void gram_schmidt(OjaPCA *p) {
  int k = p->k, m = p->m;

  for (int j = 0; j < k; j++) {
    double *vj = &p->v[j * m];

    for (int p_idx = 0; p_idx < j; p_idx++) {
      double *vp =
          &p->v[p_idx * m];
      double d = dot_product(vj, vp, m);
      for (int i = 0; i < m; i++) {
        vj[i] -= d * vp[i];
      }
    }

    double nrm = sqrt(dot_product(vj, vj, m));

    if (nrm < SPARTAN_EPS) {
      continue;
    }

    for (int i = 0; i < m; i++) {
      vj[i] = vj[i] / nrm;
    }
  }
}

void oja_orthonormality_error(const OjaPCA *p, double *max_dot,
                              double *max_len) {
  int k = p->k, m = p->m;
  double worst_dot = 0.0;
  double worst_len = 0.0;

  for (int j = 0; j < k; j++) {
    const double *vj = &p->v[j * m];

    double len = sqrt(dot_product(vj, vj, m));
    double len_err = fabs(len - 1.0);
    if (len_err > worst_len)
      worst_len = len_err;

    for (int i = j + 1; i < k; i++) {
      double d = fabs(dot_product(vj, &p->v[i * m], m));
      if (d > worst_dot)
        worst_dot = d;
    }
  }

  if (max_dot)
    *max_dot = worst_dot;
  if (max_len)
    *max_len = worst_len;
}

int oja_copy_from(OjaPCA *dst, const OjaPCA *src) {
  if (!dst || !src) {
    return -1;
  }
  if (!dst->v || !src->v) {
    return -1;
  }

  if (dst->k != src->k || dst->m != src->m) {
    return -2;
  }
  size_t total_elements = (size_t)src->k * (size_t)src->m;
  memcpy(dst->v, src->v, total_elements * sizeof(double));
  return 0;
}

int oja_permute_rows(OjaPCA *p, const int *perm) {
  if (!p || !p->v || !perm || p->k < 1 || p->m < 1)
    return -1;

  double *temporary = malloc((size_t)p->k * (size_t)p->m * sizeof(double));
  if (!temporary)
    return -1;
  for (int i = 0; i < p->k; i++) {
    int src_row = perm[i];
    if (src_row < 0 || src_row >= p->k) {
      free(temporary);
      return -1;
    }
    memcpy(
        &temporary[i * p->m], &p->v[src_row * p->m],
        (size_t)p->m *
            sizeof(double));
  }
  memcpy(p->v, temporary, (size_t)p->k * (size_t)p->m * sizeof(double));
  free(temporary);
  return 0;
}

int oja_blend(OjaPCA *dst, const OjaPCA *src, double beta) {
  if (!dst || !src || !dst->v || !src->v) {
    return -1;
  }
  if (dst->k != src->k || dst->m != src->m) {
    return -1;
  }
  if (!(beta >= 0.0) || !(beta <= 1.0)) {
    return -1;
  }

  size_t total = (size_t)src->k * (size_t)src->m;
  for (size_t i = 0; i < total; i++) {
    dst->v[i] = (1.0 - beta) * dst->v[i] + beta * src->v[i];
  }
  return 0;
}

#define SVD_MAX_SWEEPS 30

#define SVD_TOL 1e-14

int svd_values(double *a, int n, double *sv, double *jacc) {
  if (!a || !sv || n < 1) {
    return -1;
  }
  if (jacc) {
    memset(jacc, 0, (size_t)n * (size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) {
      jacc[i * n + i] = 1.0;
    }
  }

  for (int sweep = 0; sweep < SVD_MAX_SWEEPS; sweep++) {
    int rotated = 0;

    for (int p = 0; p < n - 1; p++) {
      for (int q = p + 1; q < n; q++) {
        double alpha = dot_product(
            &a[p * n], &a[p * n],
            n);
        double beta = dot_product(&a[q * n], &a[q * n], n);
        double gamma = dot_product(&a[p * n], &a[q * n], n);

        /* Already orthogonal to tolerance: skip. This test MUST come before
           the rotation is worked out, because that divides by gamma. */
        if (fabs(gamma) <= SVD_TOL * sqrt(alpha * beta)) {
          continue;
        }

        double zeta = (beta - alpha) / (2.0 * gamma);
        double t =
            (zeta >= 0.0 ? 1.0 : -1.0) /
            (fabs(zeta) +
             sqrt(1 +
                  (zeta *
                   zeta))); // Solve quadratic Jacobi tangent using sign-matched
                            // denominator to avoid catastrophic cancellation
        double c = 1 / sqrt(1 + (t * t));
        double s = c * t;

        for (int j = 0; j < n; j++) {
          double pj = a[p * n + j];
          double qj = a[q * n + j];
          a[p * n + j] = c * pj - s * qj;
          a[q * n + j] = s * pj + c * qj;
        }
        if (jacc) {
          for (int j = 0; j < n; j++) {
            double jjp = jacc[p * n + j];
            double jjq = jacc[q * n + j];
            jacc[p * n + j] = c * jjp - s * jjq;
            jacc[q * n + j] = s * jjp + c * jjq;
          }
        }

        rotated = 1;
      }
    }

    if (!rotated) {
      for (int i = 0; i < n; i++) {
        sv[i] = sqrt(dot_product(&a[i * n], &a[i * n], n));
      }
      return sweep + 1;
    }
  }

  return -1;
}

int subspace_angles(const OjaPCA *frozen, const OjaPCA *live, double *scratch,
                    double *angles, double *max_angle) {
  if (!scratch || !frozen || !live || !frozen->v || !live->v) {
    return -1;
  }
  if (frozen->k <= 0 || frozen->m <= 0 || frozen->k != live->k ||
      frozen->m != live->m) {
    return -1;
  }

  int k = frozen->k;
  int m = frozen->m;

  for (int i = 0; i < k; i++) {
    for (int j = 0; j < k; j++) {
      double result = dot_product(&frozen->v[i * m], &live->v[j * m], m);
      scratch[i * k + j] = result;
    }
  }

  double *sv =
      &scratch[(size_t)k *
               k];
  int sweeps = svd_values(scratch, k, sv, NULL);

  if (sweeps < 0) {
    return -2;
  }

  /* each singular value is a cosine. clamp before the arc cosine: a value
     one rounding step above one gives nan, and every comparison with nan is
     false, so a threshold test downstream would silently never fire. */
  double max_th = 0.0;
  for (int j = 0; j < k; j++) {
    double co_val = sv[j];
    if (co_val > 1.0)
      co_val = 1.0;
    if (co_val < 0.0)
      co_val = 0.0;
    double angle_theta = acos(co_val);
    if (angles) {
      angles[j] = angle_theta;
    }
    if (angle_theta > max_th)
      max_th = angle_theta;
  }
  if (max_angle) {
    *max_angle = max_th;
  }

  /* the largest angle comes from the smallest cosine, because the cosine
     decreases as the angle grows. */

  return 0;
}

int epoch_map(const OjaPCA *to, const OjaPCA *from, double *scratch,
              double *map, double *rot, double *sin_theta) {
  if (!scratch || !to || !from || !to->v || !from->v || !rot || !sin_theta) {
    return -1;
  }
  if (to->k <= 0 || to->m <= 0 || to->k != from->k || to->m != from->m) {
    return -1;
  }

  int k = to->k;
  int m = to->m;

  double *m_buf = scratch;
  double *jacc = &scratch[(size_t)k * k];
  double *sv = &scratch[2 * (size_t)k * k];

  for (int i = 0; i < k; i++) {
    for (int j = 0; j < k; j++) {
      m_buf[i * k + j] = dot_product(&to->v[i * m], &from->v[j * m], m);
    }
  }
  /* The bound translates with THIS, not with rot. It contracts, and for a
     lower bound a contraction is safe and in fact tighter: rot would add
     a second error term of 1 - cos(theta_max) on top. rot exists for the
     Lie layer, which needs a rotation. NULL when only rot is wanted. */
  if (map) {
    memcpy(map, m_buf, (size_t)k * (size_t)k * sizeof(double));
  }

  int sweeps = svd_values(m_buf, k, sv, jacc);
  if (sweeps < 0)
    return -2;

  /* Step 3: the largest angle, through the smallest cosine. Note this
     looks for a MINIMUM, the opposite of the loop at line 498. */
  double s_min = 1.0;
  for (int t = 0; t < k; t++) {
    double val = sv[t];
    if (val > 1.0)
      val = 1.0;
    if (val < 0.0)
      val = 0.0;
    if (val < s_min) {
      s_min = val;
    }
  }
  if (s_min < SPARTAN_EPS)
    return -3;
  *sin_theta = sqrt(1 - s_min * s_min);

  for (int i = 0; i < k; i++) {
    for (int j = 0; j < k; j++) {
      double acc = 0.0;
      for (int t = 0; t < k; t++) {
        acc += jacc[t * k + i] * (m_buf[t * k + j] / sv[t]);
      }
      rot[i * k + j] = acc;
    }
  }

  return 0;
}

int basis_det_sign(const OjaPCA *to, const OjaPCA *from, double *scratch) {
  if (!scratch || !to || !from || !to->v || !from->v) {
    return 0;
  }
  if (to->k <= 0 || to->m <= 0 || to->k != from->k || to->m != from->m) {
    return 0;
  }

  int k = to->k;
  int m = to->m;

  for (int i = 0; i < k; i++) {
    for (int j = 0; j < k; j++) {
      scratch[i * k + j] = dot_product(&to->v[i * m], &from->v[j * m], m);
    }
  }

  /* Gaussian elimination with partial pivoting. The determinant itself is
     never formed, only its sign: each row swap flips it, each pivot
     contributes its own. Multiplying the pivots together would risk
     overflow for a magnitude that is thrown away anyway. */
  int sign = 1;
  for (int c = 0; c < k; c++) {
    int piv = c;
    for (int r = c + 1; r < k; r++) {
      if (fabs(scratch[r * k + c]) > fabs(scratch[piv * k + c]))
        piv = r;
    }

    if (fabs(scratch[piv * k + c]) < SPARTAN_EPS)
      return 0;

    if (piv != c) {
      for (int j = 0; j < k; j++) {
        double tmp = scratch[c * k + j];
        scratch[c * k + j] = scratch[piv * k + j];
        scratch[piv * k + j] = tmp;
      }
      sign = -sign;
    }

    if (scratch[c * k + c] < 0.0)
      sign = -sign;

    for (int r = c + 1; r < k; r++) {
      double f = scratch[r * k + c] / scratch[c * k + c];
      for (int j = c; j < k; j++) {
        scratch[r * k + j] -= f * scratch[c * k + j];
      }
    }
  }

  return sign;
}
void word_box(const int *word, const double *bkpt, const int *alphabet, int k,
              double x_max, double *lo, double *hi) {
  for (int j = 0; j < k; j++) {
    int s = word[j];
    if (s == 0) {
      lo[j] = -x_max;
    } else {
      double v = bkpt[j * MAX_ALPHABET + s - 1];
      lo[j] = (v < -x_max) ? -x_max : v;
    }
    if (s == alphabet[j] - 1) {
      hi[j] = x_max;
    } else {
      double v = bkpt[j * MAX_ALPHABET + s];
      hi[j] = (v > x_max) ? x_max : v;
    }
  }
}
void box_through(const double *map, const double *lo, const double *hi, int k,
                 double *out_lo, double *out_hi) {
  for (int i = 0; i < k; i++) {
    double acc_lo = 0.0;
    double acc_hi = 0.0;
    for (int j = 0; j < k; j++) {
      double c = map[i * k + j];
      if (c >= 0.0) {
        acc_lo += c * lo[j];
        acc_hi += c * hi[j];
      } else {
        acc_lo += c * hi[j];
        acc_hi += c * lo[j];
      }
    }
    out_lo[i] = acc_lo;
    out_hi[i] = acc_hi;
  }
}
double residual_len(const double *y, int k, double x_norm) {
  double y_sq = dot_product(y, y, (size_t)k);
  double diff = x_norm * x_norm - y_sq;
  if (diff < 0.0)
    diff = 0.0;
  return sqrt(diff);
}
double cross_epoch_mindist(const double *q_lo, const double *q_hi,
                           const double *c_lo, const double *c_hi,
                           const double *s, int k, double sin_theta, double r) {
  double sum = 0.0;
  double sum_per_component = 0.0;
  for (int i = 0; i < k; i++) {
    double gap = 0.0;
    if (c_lo[i] - q_hi[i] > gap)
      gap = c_lo[i] - q_hi[i];
    if (q_lo[i] - c_hi[i] > gap)
      gap = q_lo[i] - c_hi[i];
    sum += gap * gap;
    if (s[i] * r < gap) {
      double minor_gap = gap - s[i] * r;
      sum_per_component += minor_gap * minor_gap;
    }
  }
  double dist_sphere = sqrt(sum) - sin_theta * r;
  double dist_component_chord = sqrt(sum_per_component);

  return (dist_sphere > dist_component_chord)
             ? ((dist_sphere > 0.0) ? dist_sphere : 0.0)
             : ((dist_component_chord > 0.0) ? dist_component_chord : 0.0);
}

int subspace_advance(const OjaPCA *from, const OjaPCA *to, double f,
                     OjaPCA *out, double *scratch) {
  if (!from || !to || !out || !scratch) {
    return -1;
  }
  if (!from->v || !to->v || !out->v) {
    return -1;
  }
  if (from->k <= 0 || from->m <= 0) {
    return -1;
  }
  if (from->k != to->k || from->m != to->m) {
    return -1;
  }
  if (out->k != from->k || out->m != from->m) {
    return -1;
  }
  if (out->v == from->v || out->v == to->v) {
    return -1;
  }

  int k = from->k;
  int m = from->m;

  double *m_buf = scratch;
  double *jacc = &scratch[(size_t)k * k];
  double *sv = &scratch[2 * (size_t)k * k];
  double *a = &scratch[2 * (size_t)k * k + k];
  double *b = &a[m];

  for (int i = 0; i < k; i++) {
    for (int j = 0; j < k; j++) {
      m_buf[i * k + j] = dot_product(&from->v[i * m], &to->v[j * m], m);
    }
  }

  int sweeps = svd_values(m_buf, k, sv, jacc);
  if (sweeps < 0) {
    return -2;
  }

  for (int j = 0; j < k; j++) {
    if (sv[j] < SPARTAN_EPS) {
      return -3;
    }
  }

  for (int j = 0; j < k; j++) {
    double cos_t = sv[j];
    if (cos_t > 1.0)
      cos_t = 1.0;
    if (cos_t < 0.0)
      cos_t = 0.0;

    for (int i = 0; i < m; i++) {
      a[i] = 0.0;
      b[i] = 0.0;
    }
    for (int t = 0; t < k; t++) {
      double ca = jacc[j * k + t];
      double cb = m_buf[j * k + t] / sv[j];
      const double *fr = &from->v[t * m];
      const double *tr = &to->v[t * m];
      for (int i = 0; i < m; i++) {
        a[i] += ca * fr[i];
        b[i] += cb * tr[i];
      }
    }

    double sin_t = sqrt(1.0 - cos_t * cos_t);
    double *dst = &out->v[j * m];

    /* Nothing to rotate toward, and w would be 0/0. */
    if (sin_t < SPARTAN_EPS) {
      for (int i = 0; i < m; i++) {
        dst[i] = a[i];
      }
      continue;
    }

    double theta = acos(cos_t);
    double ca = cos(f * theta);
    double cw = sin(f * theta);
    for (int i = 0; i < m; i++) {
      double w = (b[i] - cos_t * a[i]) / sin_t;
      dst[i] = ca * a[i] + cw * w;
    }
  }

  return 0;
}

int warm_pca(const double *X, int n, int m, OjaPCA *p) {
  if (!X || !p || !p->v || m != p->m || n < p->k)
    return -1;
  int k = p->k;
  double *A = malloc((size_t)k * n * sizeof(double));
  double *old = malloc((size_t)k * m * sizeof(double));
  double *c = calloc((size_t)m, sizeof(double));
  double *vc = malloc((size_t)k * sizeof(double));
  if (!A || !old || !c || !vc) {
    free(A);
    free(old);
    free(c);
    free(vc);
    return -1;
  }

  for (int r = 0; r < n; r++)
    for (int i = 0; i < m; i++)
      c[i] += X[(size_t)r * m + i];
  for (int i = 0; i < m; i++)
    c[i] /= n;

  double energy = 0.0;
  for (int r = 0; r < n; r++)
    for (int i = 0; i < m; i++) {
      double d = X[(size_t)r * m + i] - c[i];
      energy += d * d;
    }
  double mu = 1e-9 * energy;
  // No spread: every centred window is zero, so C = 0 and no direction beats
  // another; keep the caller's basis
  if (energy <= WARM_PCA_FLAT * n * m) {
    free(A);
    free(old);
    free(c);
    free(vc);
    return 0;
  }

  int pass;
  for (pass = 1; pass <= WARM_PCA_MAX_PASSES; pass++) {
    memcpy(old, p->v, (size_t)k * m * sizeof(double));

    for (int a = 0; a < k; a++) {
      vc[a] = dot_product(&old[a * m], c, m);
      for (int r = 0; r < n; r++)
        A[a * n + r] = dot_product(&old[a * m], &X[(size_t)r * m], m) - vc[a];
    }

    for (int a = 0; a < k; a++) {
      double *va = &p->v[a * m];
      double a_sum = 0.0;
      for (int i = 0; i < m; i++)
        va[i] = mu * old[a * m + i];
      for (int r = 0; r < n; r++) {
        double w = A[a * n + r];
        const double *xr = &X[(size_t)r * m];
        a_sum += w;
        for (int i = 0; i < m; i++)
          va[i] += w * xr[i];
      }
      for (int i = 0; i < m; i++)
        va[i] -= a_sum * c[i];
    }
    gram_schmidt(p);

    double kept = 0.0;
    for (int a = 0; a < k; a++)
      for (int b = 0; b < k; b++) {
        double d = dot_product(&p->v[a * m], &old[b * m], m);
        kept += d * d;
      }
    if (k - kept < WARM_PCA_TOL)
      break;
  }

  free(A);
  free(old);
  free(c);
  free(vc);
  return pass > WARM_PCA_MAX_PASSES ? -2 : pass;
}

static int cmp_double(const void *a, const void *b) {
  double x = *(const double *)a;
  double y = *(const double *)b;
  if (x < y)
    return -1;
  if (x > y)
    return 1;
  return 0;
}

void project(const OjaPCA *p, const double *x, double *y) {
  for (int j = 0; j < p->k; j++) {
    y[j] = dot_product(x, &p->v[j * p->m], p->m);
  }
}

void compute_breakpoints(const double *proj, int n, int k, const int *alphabet,
                         double *bkpt) {
  double *col = calloc((size_t)n, sizeof(double));
  if (!col)
    return;
  for (int j = 0; j < k; j++) {
    double target_depth = (double)n / alphabet[j];
    for (int r = 0; r < n; r++)
      col[r] = proj[r * k + j];
    qsort(col, n, sizeof(double), cmp_double);
    double bin_index = 0.0;
    for (int bp = 0; bp < alphabet[j] - 1; bp++) {
      bin_index += target_depth;
      bkpt[MAX_ALPHABET * j + bp] = col[(
          int)bin_index];
    }
    /* Last slot is a wall the search always stops at. */
    bkpt[MAX_ALPHABET * j + (alphabet[j] - 1)] = DBL_MAX;
  }
  free(col);
}

void estimate_eigenvalues(const double *proj, int n, int k, double *ev) {
  double sum = 0.0;
  for (int j = 0; j < k; j++) {
    double col_sum = 0.0;
    for (int r = 0; r < n; r++) {
      col_sum += proj[r * k + j];
    }
    double mean = col_sum / n;
    double diff_sum = 0.0;
    for (int r = 0; r < n; r++) {
      double diff = proj[r * k + j] - mean;
      diff_sum += diff * diff;
    }
    double variance = diff_sum / n;
    ev[j] = variance;
    sum += variance;
  }
  if (sum < SPARTAN_EPS) {
    for (int j = 0; j < k; j++) {
      ev[j] = 1.0 / k;
    }
    return;
  }
  for (int j = 0; j < k; j++) {
    ev[j] /= sum;
  }
}

void digitize(const double *y, const double *bkpt, int k, const int *alphabet,
              int *word) {
  for (int j = 0; j < k; j++) {
    int s = 0;
    while (s < alphabet[j] - 1 && y[j] > bkpt[j * MAX_ALPHABET + s]) {
      s++;
    }
    word[j] = s;
  }
}

static double regularization_term(int x, double ev_value, int ref_bit,
                                  double lamda) {
  int dev = x - ref_bit;
  return -lamda * (double)(dev * dev) * ev_value;
}

double daa_score(const double *ev, int k, int total_bits, double lamda,
                 const int *ref_bits, const int *bits) {
  int avg_bit = total_bits / k;
  double s = 0.0;
  for (int i = 0; i < k; i++) {
    int ref = ref_bits ? ref_bits[i] : avg_bit;
    s += bits[i] * ev[i] + regularization_term(bits[i], ev[i], ref, lamda);
  }
  return s;
}

static double bit_bid(int x, double ev_value, int ref_bit, double lamda) {
  return ev_value * (1.0 - lamda * (2.0 * (x - ref_bit) + 1.0));
}

int daa_exact(int k, int total_bits, double lamda, const int *ref_bits) {
  if (k <= 0)
    return 0;
  int avg_bit = total_bits / k;
  long cap = 0;
  for (int j = 0; j < k; j++) {
    int ref = ref_bits ? ref_bits[j] : avg_bit;
    for (int x = 0; x < MAX_BITS; x++)
      if (1.0 - lamda * (2.0 * (x - ref) + 1.0) >= 0.0)
        cap++;
  }
  return total_bits <= cap;
}

int daa_allocate(const double *ev, int k, int total_bits, double lamda,
                 const int *ref_bits, int *bits, double *score) {
  if (!ev || !bits || k <= 0 || total_bits < 1 || total_bits > k * MAX_BITS ||
      !daa_exact(k, total_bits, lamda, ref_bits))
    return -1;
  for (int j = 1; j < k; j++)
    if (ev[j] > ev[j - 1])
      return -1;
  int avg_bit = total_bits / k;

  for (int j = 0; j < k; j++)
    bits[j] = 0;

  for (int sold = 0; sold < total_bits; sold++) {
    int win = -1;
    double best = 0.0;
    for (int j = 0; j < k; j++) {
      if (bits[j] >= MAX_BITS)
        continue;
      int ref = ref_bits ? ref_bits[j] : avg_bit;
      double bid = bit_bid(bits[j], ev[j], ref, lamda);
      // higher bid wins; on an exact tie, fewer bits, then lower index
      // (j only grows, so a later j never wins a full tie)
      if (win < 0 || bid > best || (bid == best && bits[j] < bits[win])) {
        win = j;
        best = bid;
      }
    }
    bits[win]++;
  }

  if (score)
    *score = daa_score(ev, k, total_bits, lamda, ref_bits, bits);
  return 0;
}

double daa_gap(const double *ev, int k, int total_bits, double lamda,
               const int *ref_bits, const int *bits) {
  int avg_bit = total_bits / k;
  int min_bit = 0;
  int max_bit = total_bits - (k - 1) * min_bit;
  if (max_bit > MAX_BITS)
    max_bit = MAX_BITS;
  double best_bid = -DBL_MAX;
  double best_ask = DBL_MAX;
  for (int j = 0; j < k; j++) {
    int ref = ref_bits ? ref_bits[j] : avg_bit;
    if (bits[j] < max_bit) {
      double up = bit_bid(bits[j], ev[j], ref, lamda);
      if (up > best_bid)
        best_bid = up;
    }
    if (bits[j] > min_bit) {
      double down = bit_bid(bits[j] - 1, ev[j], ref, lamda);

      if (down < best_ask)
        best_ask = down;
    }
  }

  if (best_bid == -DBL_MAX || best_ask == DBL_MAX) {
    return 0.0;
  }

  // Above SPARTAN_EPS, not above 0. The bids come from the closed form, so
  // a tie is an exact 0 here; the margin is a second guard, for importances
  // that differ only by rounding. Before both, a gap of ~1e-17 at lamda = 1
  // opened type 1 epochs that re-solved to the same split (measured: 4 on
  // tsb_drift, total_bits 17)
  double gap = best_bid - best_ask;
  if (gap <= SPARTAN_EPS) {
    return 0;
  }
  return gap;
}

Config config_default(int k, int m) { return config_default_mv(k, 1, m); }

Config config_default_mv(int k, int d, int m_time) {
  Config c = {
      .k = k,
      .d = d,
      .m_time = m_time,
      .m = d * m_time,
      .stride = m_time,
      .step = 0.24,
      .beta = 0.1,
      .gs_period = 5,
      .total_bits = 2 * k,
      .lambda = 0.5,
      .theta_threshold_deg = 45.0,
  };
  c.ring_w = 512;
  c.warmup = c.ring_w;
  c.angle_period = c.gs_period;
  c.lr = c.step / c.m;
  c.theta_threshold = c.theta_threshold_deg * SPARTAN_DEG_TO_RAD;
  c.freeze_ahead = 0.0;
  c.cross_epoch = CROSS_EPOCH_SEARCH;
  c.window_znorm = 1;
  return c;
}
