#ifndef SPARTAN_QUERY_H
#define SPARTAN_QUERY_H

#define SPARTAN_FORM_SEARCH 0
#define SPARTAN_FORM_BOX 1
#define SPARTAN_FORM_JOIN 2

#define SPARTAN_METRIC_MINDIST 0
#define SPARTAN_METRIC_L1 1
#define SPARTAN_METRIC_BOTH \
  2

double residual_from_box(const double* lo, const double* hi, int k,
                         double x_max);

int spartan_distance_matrix(int form, int metric, int d, int m_time, int k,
                            int window_znorm, int n_epochs, const double* bases,
                            const double* bkpts, const int* alphabets, long nq,
                            const int* wq, const int* eq, const double* resq,
                            const double* xq, long nc, const int* wc,
                            const int* ec, const double* resc, const double* xc,
                            double* out);

#endif
