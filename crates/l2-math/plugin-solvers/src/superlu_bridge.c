// Keep SuperLU's version-specific struct layouts (SuperMatrix, superlu_options_t,
// SuperLUStat_t, GlobalLU_t) strictly on the C side of the ABI.
#include <slu_ddefs.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int n;
    int_t nnz;
    int *perm_c;
    int *etree;
    int_t *col_ptrs;
    int_t *row_indices;
    superlu_options_t options;
} RsSuperluSymbolic;

typedef struct {
    int n;
    int *perm_c;
    int *perm_r;
    SuperMatrix L;
    SuperMatrix U;
    int has_factors;
} RsSuperluNumeric;

RsSuperluSymbolic *rs_superlu_analyze(int n, int nnz, const int *col_ptrs, const int *row_indices) {
    if (n <= 0 || nnz < 0 || !col_ptrs || (!row_indices && nnz > 0)) {
        return NULL;
    }
    RsSuperluSymbolic *sym = (RsSuperluSymbolic *)calloc(1, sizeof(*sym));
    if (!sym) return NULL;

    sym->n = n;
    sym->nnz = (int_t)nnz;
    set_default_options(&sym->options);
    // MMD_AT_PLUS_A is unconditionally built into SuperLU (unlike COLAMD/METIS which may be disabled).
    sym->options.ColPerm = MMD_AT_PLUS_A;
    sym->options.PrintStat = NO;

    sym->perm_c = (int *)malloc((size_t)n * sizeof(int));
    sym->etree = (int *)malloc((size_t)n * sizeof(int));
    sym->col_ptrs = (int_t *)malloc((size_t)(n + 1) * sizeof(int_t));
    sym->row_indices = nnz > 0 ? (int_t *)malloc((size_t)nnz * sizeof(int_t)) : NULL;
    double *dummy_vals = nnz > 0 ? (double *)calloc((size_t)nnz, sizeof(double)) : NULL;

    if (!sym->perm_c || !sym->etree || !sym->col_ptrs || (nnz > 0 && (!sym->row_indices || !dummy_vals))) {
        free(dummy_vals);
        free(sym->perm_c);
        free(sym->etree);
        free(sym->col_ptrs);
        free(sym->row_indices);
        free(sym);
        return NULL;
    }

    for (int i = 0; i <= n; ++i) sym->col_ptrs[i] = (int_t)col_ptrs[i];
    for (int i = 0; i < nnz; ++i) sym->row_indices[i] = (int_t)row_indices[i];

    // Build a temporary SuperMatrix wrapping the sparsity pattern to compute perm_c and etree.
    SuperMatrix A;
    SuperMatrix AC;
    dCreate_CompCol_Matrix(
        &A, n, n, sym->nnz, dummy_vals, sym->row_indices, sym->col_ptrs,
        SLU_NC, SLU_D, SLU_GE
    );

    get_perm_c((int)sym->options.ColPerm, &A, sym->perm_c);
    sp_preorder(&sym->options, &A, sym->perm_c, sym->etree, &AC);

    Destroy_CompCol_Permuted(&AC);
    Destroy_SuperMatrix_Store(&A);
    free(dummy_vals);
    return sym;
}

void rs_superlu_destroy_symbolic(RsSuperluSymbolic *sym) {
    if (!sym) return;
    free(sym->perm_c);
    free(sym->etree);
    free(sym->col_ptrs);
    free(sym->row_indices);
    free(sym);
}

int rs_superlu_factor(const RsSuperluSymbolic *sym, const double *values, RsSuperluNumeric **out_num) {
    if (!sym || !out_num || (sym->nnz > 0 && !values)) {
        return -1;
    }
    *out_num = NULL;

    RsSuperluNumeric *num = (RsSuperluNumeric *)calloc(1, sizeof(*num));
    if (!num) return -2;

    num->n = sym->n;
    num->perm_c = (int *)malloc((size_t)sym->n * sizeof(int));
    num->perm_r = (int *)malloc((size_t)sym->n * sizeof(int));
    double *vals_copy = sym->nnz > 0 ? (double *)malloc((size_t)sym->nnz * sizeof(double)) : NULL;
    int_t *col_copy = (int_t *)malloc((size_t)(sym->n + 1) * sizeof(int_t));
    int_t *row_copy = sym->nnz > 0 ? (int_t *)malloc((size_t)sym->nnz * sizeof(int_t)) : NULL;
    int *etree_copy = (int *)malloc((size_t)sym->n * sizeof(int));

    if (!num->perm_c || !num->perm_r || !col_copy || !etree_copy ||
        (sym->nnz > 0 && (!vals_copy || !row_copy))) {
        free(vals_copy);
        free(col_copy);
        free(row_copy);
        free(etree_copy);
        free(num->perm_c);
        free(num->perm_r);
        free(num);
        return -2;
    }

    memcpy(num->perm_c, sym->perm_c, (size_t)sym->n * sizeof(int));
    memcpy(etree_copy, sym->etree, (size_t)sym->n * sizeof(int));
    memcpy(col_copy, sym->col_ptrs, (size_t)(sym->n + 1) * sizeof(int_t));
    if (sym->nnz > 0) {
        memcpy(row_copy, sym->row_indices, (size_t)sym->nnz * sizeof(int_t));
        memcpy(vals_copy, values, (size_t)sym->nnz * sizeof(double));
    }

    superlu_options_t options = sym->options;
    options.Fact = DOFACT;

    SuperMatrix A;
    SuperMatrix AC;
    dCreate_CompCol_Matrix(
        &A, sym->n, sym->n, sym->nnz, vals_copy, row_copy, col_copy,
        SLU_NC, SLU_D, SLU_GE
    );
    sp_preorder(&options, &A, num->perm_c, etree_copy, &AC);

    SuperLUStat_t stat;
    StatInit(&stat);
    GlobalLU_t Glu;
    memset(&Glu, 0, sizeof(Glu));

    int panel_size = sp_ienv(1);
    int relax = sp_ienv(2);
    int_t info = 0;

    dgstrf(
        &options, &AC, relax, panel_size, etree_copy,
        NULL, 0, num->perm_c, num->perm_r,
        &num->L, &num->U, &Glu, &stat, &info
    );

    StatFree(&stat);
    Destroy_CompCol_Permuted(&AC);
    Destroy_SuperMatrix_Store(&A);
    free(vals_copy);
    free(col_copy);
    free(row_copy);
    free(etree_copy);

    if (info != 0) {
        Destroy_SuperNode_Matrix(&num->L);
        Destroy_CompCol_Matrix(&num->U);
        free(num->perm_c);
        free(num->perm_r);
        free(num);
        return (int)info;
    }

    num->has_factors = 1;
    *out_num = num;
    return 0;
}

int rs_superlu_solve(RsSuperluNumeric *num, double *rhs_and_out) {
    if (!num || !num->has_factors || !rhs_and_out) {
        return -1;
    }
    SuperMatrix B;
    dCreate_Dense_Matrix(&B, num->n, 1, rhs_and_out, num->n, SLU_DN, SLU_D, SLU_GE);

    SuperLUStat_t stat;
    StatInit(&stat);
    int info = 0;
    dgstrs(NOTRANS, &num->L, &num->U, num->perm_c, num->perm_r, &B, &stat, &info);
    StatFree(&stat);
    Destroy_SuperMatrix_Store(&B);
    return info;
}

void rs_superlu_destroy_numeric(RsSuperluNumeric *num) {
    if (!num) return;
    if (num->has_factors) {
        Destroy_SuperNode_Matrix(&num->L);
        Destroy_CompCol_Matrix(&num->U);
    }
    free(num->perm_c);
    free(num->perm_r);
    free(num);
}
