// Keep MUMPS' version-specific struct layout on the C side of the ABI.
#include <dmumps_c.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(MUMPS_INT) == sizeof(int), "MUMPS requires the standard integer ABI");

DMUMPS_STRUC_C *rs_dmumps_init(void) {
    DMUMPS_STRUC_C *s = calloc(1, sizeof(*s));
    if (!s) return NULL;
    s->job = -1;
    s->sym = 0;
    s->par = 1;
    s->comm_fortran = -987654; // USE_COMM_WORLD, sequential MUMPS
    dmumps_c(s);
    if (s->infog[0] < 0) { free(s); return NULL; }
    for (int i = 0; i < 4; ++i) s->icntl[i] = -1;
    return s;
}

int rs_dmumps_analyze(DMUMPS_STRUC_C *s, int n, int nz, int *row, int *col,
                      const char *dir, int memory_mb) {
    if (dir) {
        if (strlen(dir) >= sizeof(s->ooc_tmpdir)) return -10001;
        strcpy(s->ooc_tmpdir, dir);
        s->icntl[21] = 1; // ICNTL(22): out-of-core factors
    }
    s->icntl[22] = memory_mb; // ICNTL(23), 0 uses library default
    s->n = n;
    s->nz = nz;
    s->irn = row;
    s->jcn = col;
    s->job = 1;
    dmumps_c(s);
    return s->infog[0];
}

int rs_dmumps_factor(DMUMPS_STRUC_C *s, double *values) {
    s->a = values;
    s->job = 2;
    dmumps_c(s);
    return s->infog[0];
}

int rs_dmumps_solve(DMUMPS_STRUC_C *s, double *rhs) {
    s->rhs = rhs;
    s->nrhs = 1;
    s->lrhs = s->n;
    s->job = 3;
    dmumps_c(s);
    s->rhs = NULL;
    return s->infog[0];
}

void rs_dmumps_destroy(DMUMPS_STRUC_C *s) {
    s->job = -2;
    dmumps_c(s);
    free(s);
}
