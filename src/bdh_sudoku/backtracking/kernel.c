// A fast form of the round of `kernel.py`. It gives the same numbers.
//
// The round of the model is:
//
//     x     = drive + relu(gx @ y)
//     a     = sigma @ x
//     y     = relu(gy @ a) * x
//     sigma = sigma + gs * outer(y_before, x)
//
// Most neurons do not change in a round. Thus this code keeps the sums of the last round and
// adds only the changes:
//
//     acc  = gx @ y         It changes when a y changes.
//     a    = sigma @ x      It changes when the x of a key changes or when a synapse changes.
//     gate = gy @ a         It changes when a changes.
//
// All numbers are 64-bit whole numbers. The code knows nothing about Sudoku. It gets the graphs,
// the first y of each run and a limit of rounds. A run stops at the first round that does not
// change the state (y and sigma). All later rounds would give the same state.

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int32_t n;     // The number of neurons.
    int32_t bias;  // The neuron with the constant input 1.
    // gx, grouped by the source neuron.
    const int32_t *xs_ptr, *xs_target, *xs_weight;
    // gy, grouped by the value neuron.
    const int32_t *ys_ptr, *ys_target, *ys_weight;
    // The synapses in the order of their key neuron. This is the order of sigma.
    const int32_t *sk_ptr, *sk_value;
    // The synapses grouped by their value neuron: the key and the position in sigma.
    const int32_t *sv_ptr, *sv_key, *sv_pos;
} graph_t;

typedef struct {
    int64_t *acc, *x, *a, *gate, *y, *sigma;
    // The neurons whose y changed in the last round, and the size of each change.
    int32_t *changed;
    int64_t *delta;
    int32_t n_changed;
    // The neurons whose x must be calculated again.
    int32_t *xdirty;
    uint8_t *xmark;
    int32_t n_xdirty;
    // The neurons whose y must be calculated again: in this round, and in the next round.
    int32_t *ydirty, *ynext;
    uint8_t *ymark, *nmark;
    int32_t n_ydirty, n_ynext;
    // The new y of the neurons that change in this round.
    int32_t *pending;
    int64_t *pending_y;
    // The value neurons with an output. `place` is the position of a neuron in `values`.
    int32_t *values, *place;
    int32_t n_values;
    int64_t x_active, y_active, max_sigma;
    uint64_t hash_x, hash_y, hash_sigma;
} state_t;

static inline uint64_t mix(int64_t index) {
    return (uint64_t)(index + 1) * 0x9E3779B97F4A7C15ULL;
}

static state_t *state_new(const graph_t *g) {
    int32_t n = g->n;
    int64_t synapses = g->sk_ptr[n];
    state_t *s = calloc(1, sizeof(state_t));
    s->acc = malloc(sizeof(int64_t) * n);
    s->x = malloc(sizeof(int64_t) * n);
    s->a = malloc(sizeof(int64_t) * n);
    s->gate = malloc(sizeof(int64_t) * n);
    s->y = malloc(sizeof(int64_t) * n);
    s->sigma = malloc(sizeof(int64_t) * (synapses > 0 ? synapses : 1));
    s->changed = malloc(sizeof(int32_t) * n);
    s->delta = malloc(sizeof(int64_t) * n);
    s->xdirty = malloc(sizeof(int32_t) * n);
    s->xmark = malloc(n);
    s->ydirty = malloc(sizeof(int32_t) * n);
    s->ynext = malloc(sizeof(int32_t) * n);
    s->ymark = malloc(n);
    s->nmark = malloc(n);
    s->pending = malloc(sizeof(int32_t) * n);
    s->pending_y = malloc(sizeof(int64_t) * n);
    s->values = malloc(sizeof(int32_t) * n);
    s->place = malloc(sizeof(int32_t) * n);
    return s;
}

static void state_free(state_t *s) {
    free(s->acc); free(s->x); free(s->a); free(s->gate); free(s->y); free(s->sigma);
    free(s->changed); free(s->delta); free(s->xdirty); free(s->xmark);
    free(s->ydirty); free(s->ynext); free(s->ymark); free(s->nmark);
    free(s->pending); free(s->pending_y); free(s->values); free(s->place);
    free(s);
}

// Put the state before the first round. `first` has the neurons whose first y is 1.
static void state_start(const graph_t *g, state_t *s, const int32_t *first, int64_t n_first) {
    int32_t n = g->n;
    memset(s->acc, 0, sizeof(int64_t) * n);
    memset(s->x, 0, sizeof(int64_t) * n);
    memset(s->a, 0, sizeof(int64_t) * n);
    memset(s->gate, 0, sizeof(int64_t) * n);
    memset(s->y, 0, sizeof(int64_t) * n);
    memset(s->sigma, 0, sizeof(int64_t) * g->sk_ptr[n]);
    memset(s->xmark, 0, n);
    memset(s->ymark, 0, n);
    memset(s->nmark, 0, n);
    s->n_changed = s->n_ydirty = s->n_ynext = s->n_values = 0;
    s->x_active = s->y_active = s->max_sigma = 0;
    s->hash_x = s->hash_y = s->hash_sigma = 0;
    for (int64_t c = 0; c < n_first; c++) {
        int32_t i = first[c];
        if (s->y[i]) continue;
        s->y[i] = 1;
        s->changed[s->n_changed] = i;
        s->delta[s->n_changed++] = 1;
        s->hash_y += mix(i);
        s->y_active++;
        if (g->sv_ptr[i + 1] > g->sv_ptr[i]) {
            s->place[i] = s->n_values;
            s->values[s->n_values++] = i;
        }
        // The first round calculates the y of these neurons again.
        s->nmark[i] = 1;
        s->ynext[s->n_ynext++] = i;
    }
    // The bias gets its constant input in the first round.
    s->xdirty[0] = g->bias;
    s->xmark[g->bias] = 1;
    s->n_xdirty = 1;
}

// Add `change` to the attention value of the neuron v, and to the gates that read it. `list`,
// `mark` and `count` are the list of the neurons whose y must be calculated again.
static inline void attention(const graph_t *g, state_t *s, int32_t v, int64_t change,
                             int32_t *list, uint8_t *mark, int32_t *count) {
    s->a[v] += change;
    for (int32_t e = g->ys_ptr[v]; e < g->ys_ptr[v + 1]; e++) {
        int32_t r = g->ys_target[e];
        s->gate[r] += (int64_t)g->ys_weight[e] * change;
        if (!mark[r]) {
            mark[r] = 1;
            list[(*count)++] = r;
        }
    }
}

// Do one round. Return 0 if the round did not change y or sigma.
static int state_round(const graph_t *g, state_t *s) {
    // x = drive + relu(gx @ y)
    for (int32_t c = 0; c < s->n_changed; c++) {
        int32_t j = s->changed[c];
        int64_t d = s->delta[c];
        for (int32_t e = g->xs_ptr[j]; e < g->xs_ptr[j + 1]; e++) {
            int32_t i = g->xs_target[e];
            s->acc[i] += (int64_t)g->xs_weight[e] * d;
            if (!s->xmark[i]) {
                s->xmark[i] = 1;
                s->xdirty[s->n_xdirty++] = i;
            }
        }
    }
    s->n_changed = 0;
    // The gates that the Hebbian rule of the last round changed are in `ynext`.
    {
        int32_t *list = s->ydirty;
        s->ydirty = s->ynext;
        s->ynext = list;
        s->n_ydirty = s->n_ynext;
        s->n_ynext = 0;
        for (int32_t c = 0; c < s->n_ydirty; c++) {
            s->nmark[s->ydirty[c]] = 0;
            s->ymark[s->ydirty[c]] = 1;
        }
    }
    // a = sigma @ x, with the sigma before this round.
    for (int32_t c = 0; c < s->n_xdirty; c++) {
        int32_t i = s->xdirty[c];
        s->xmark[i] = 0;
        int64_t x = (i == g->bias) + (s->acc[i] > 0 ? s->acc[i] : 0);
        int64_t dx = x - s->x[i];
        if (!dx) continue;
        s->x_active += (s->x[i] == 0) - (x == 0);
        s->x[i] = x;
        s->hash_x += (uint64_t)dx * mix(i);
        if (!s->ymark[i]) {
            s->ymark[i] = 1;
            s->ydirty[s->n_ydirty++] = i;
        }
        for (int32_t p = g->sk_ptr[i]; p < g->sk_ptr[i + 1]; p++)
            if (s->sigma[p])
                attention(g, s, g->sk_value[p], s->sigma[p] * dx, s->ydirty, s->ymark,
                          &s->n_ydirty);
    }
    s->n_xdirty = 0;
    // y = relu(gy @ a) * x. The new numbers wait, because the Hebbian rule uses the old y.
    int32_t n_pending = 0;
    for (int32_t c = 0; c < s->n_ydirty; c++) {
        int32_t i = s->ydirty[c];
        s->ymark[i] = 0;
        int64_t y = (s->gate[i] > 0 ? s->gate[i] : 0) * s->x[i];
        if (y != s->y[i]) {
            s->pending[n_pending] = i;
            s->pending_y[n_pending++] = y;
        }
    }
    s->n_ydirty = 0;
    // sigma = sigma + gs * outer(y_before, x)
    int wrote = 0;
    for (int32_t c = 0; c < s->n_values; c++) {
        int32_t v = s->values[c];
        for (int32_t q = g->sv_ptr[v]; q < g->sv_ptr[v + 1]; q++) {
            int64_t x = s->x[g->sv_key[q]];
            if (!x) continue;
            int64_t d = s->y[v] * x;
            int32_t p = g->sv_pos[q];
            s->sigma[p] += d;
            if (s->sigma[p] > s->max_sigma) s->max_sigma = s->sigma[p];
            s->hash_sigma += (uint64_t)d * mix(p);
            wrote = 1;
            // The attention of the next round starts from the new sigma and this x.
            attention(g, s, v, d * x, s->ynext, s->nmark, &s->n_ynext);
        }
    }
    for (int32_t c = 0; c < n_pending; c++) {
        int32_t i = s->pending[c];
        int64_t y = s->pending_y[c];
        s->changed[s->n_changed] = i;
        s->delta[s->n_changed++] = y - s->y[i];
        s->hash_y += (uint64_t)(y - s->y[i]) * mix(i);
        s->y_active += (s->y[i] == 0) - (y == 0);
        if (g->sv_ptr[i + 1] > g->sv_ptr[i]) {
            if (s->y[i] == 0) {
                s->place[i] = s->n_values;
                s->values[s->n_values++] = i;
            } else if (y == 0) {
                int32_t last = s->values[--s->n_values];
                s->values[s->place[i]] = last;
                s->place[last] = s->place[i];
            }
        }
        s->y[i] = y;
    }
    return wrote || s->n_changed > 0;
}

// Run `count` puzzles. For each one:
// - `rounds` gets the number of the first round that did not change the state, or -1 if the
//   limit `max_rounds` came first.
// - `watched` gets, for each neuron of `watch`, the number of rounds in which it had an output.
// - `active` gets 1 for each neuron of `read` that has an output at the end.
// - `totals` gets 3 numbers: the sum of the numbers of neurons with x > 0 in each round, the same
//   for y, and the largest synapse.
void bdh_run(const graph_t *g, int64_t count, const int64_t *first_ptr, const int32_t *first,
             int64_t max_rounds, int32_t n_watch, const int32_t *watch, int32_t n_read,
             const int32_t *read, int64_t *rounds, int64_t *watched, uint8_t *active,
             int64_t *totals) {
    state_t *s = state_new(g);
    for (int64_t puzzle = 0; puzzle < count; puzzle++) {
        state_start(g, s, first + first_ptr[puzzle], first_ptr[puzzle + 1] - first_ptr[puzzle]);
        int64_t *seen = watched + puzzle * n_watch;
        int64_t sum_x = 0, sum_y = 0, round = 0;
        for (int32_t w = 0; w < n_watch; w++) seen[w] = 0;
        rounds[puzzle] = -1;
        while (round < max_rounds) {
            round++;
            if (!state_round(g, s)) {
                rounds[puzzle] = round;
                break;
            }
            sum_x += s->x_active;
            sum_y += s->y_active;
            for (int32_t w = 0; w < n_watch; w++) seen[w] += s->y[watch[w]] > 0;
        }
        for (int32_t r = 0; r < n_read; r++) active[puzzle * n_read + r] = s->y[read[r]] > 0;
        totals[puzzle * 3] = sum_x;
        totals[puzzle * 3 + 1] = sum_y;
        totals[puzzle * 3 + 2] = s->max_sigma;
    }
    state_free(s);
}

// Run one puzzle for `n_rounds` rounds. After each round, write 3 checksums: of x, of y and of
// sigma. The test compares them with the checksums of the reference kernel.
void bdh_trace(const graph_t *g, const int32_t *first, int64_t n_first, int64_t n_rounds,
               uint64_t *sums) {
    state_t *s = state_new(g);
    state_start(g, s, first, n_first);
    for (int64_t round = 0; round < n_rounds; round++) {
        state_round(g, s);
        sums[round * 3] = s->hash_x;
        sums[round * 3 + 1] = s->hash_y;
        sums[round * 3 + 2] = s->hash_sigma;
    }
    state_free(s);
}

// Run one puzzle for `n_rounds` rounds. After each round, write the y of each neuron of `read`.
void bdh_record(const graph_t *g, const int32_t *first, int64_t n_first, int64_t n_rounds,
                int32_t n_read, const int32_t *read, int64_t *y) {
    state_t *s = state_new(g);
    state_start(g, s, first, n_first);
    for (int64_t round = 0; round < n_rounds; round++) {
        state_round(g, s);
        for (int32_t r = 0; r < n_read; r++) y[round * n_read + r] = s->y[read[r]];
    }
    state_free(s);
}
