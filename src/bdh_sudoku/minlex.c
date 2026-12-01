/*
 * The canonical form of Sudoku solutions.
 *
 * The canonical form is the smallest grid, in the order of the 81 digits, that the symmetries of
 * symmetry.py can make. The search does not try all symmetries, because a solution has these
 * properties:
 *
 * - Row 0 of the new grid has each digit one time. The best exchange of the digits makes this row
 *   1 2 3 4 5 6 7 8 9. Thus the top row and the order of the columns give the exchange.
 * - The digits in column 0 are all different. The best order of the other rows makes the first
 *   digits increase in each band, and from the second band to the third band.
 *
 * Thus the search tries only 2 * 9 * 1296 cases: with or without the transpose, each top row, and
 * each order of the columns.
 */

#include <stdint.h>
#include <string.h>

static const int ORDERS[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};

/* Write the three rows of a band in the order of their first digits. */
static void sort_band(int band, const uint8_t first[9], int rows[3])
{
    for (int i = 0; i < 3; i++) {
        int row = 3 * band + i;
        int j = i;
        for (; j > 0 && first[rows[j - 1]] > first[row]; j--) rows[j] = rows[j - 1];
        rows[j] = row;
    }
}

/* Write the two bands that are not the top band in the order of their first digits. */
static void sort_lower_bands(int top_band, const uint8_t first[9], int rows[6])
{
    int second[3], third[3];
    sort_band((top_band + 1) % 3, first, second);
    sort_band((top_band + 2) % 3, first, third);
    int in_order = first[second[0]] < first[third[0]];
    memcpy(rows, in_order ? second : third, sizeof(second));
    memcpy(rows + 3, in_order ? third : second, sizeof(third));
}

static void canonical_form(const uint8_t *solution, uint8_t *best)
{
    for (int c = 0; c < 9; c++) best[c] = (uint8_t)(c + 1);
    memset(best + 9, 10, 72);
    for (int transpose = 0; transpose < 2; transpose++) {
        uint8_t grid[9][9];
        for (int r = 0; r < 9; r++)
            for (int c = 0; c < 9; c++)
                grid[r][c] = transpose ? solution[9 * c + r] : solution[9 * r + c];
        for (int top = 0; top < 9; top++) {
            for (int order = 0; order < 1296; order++) {
                const int *stacks = ORDERS[order % 6];
                const int inside[3] = {order / 6 % 6, order / 36 % 6, order / 216};
                int columns[9], rows[9];
                uint8_t digits[10], first[9];
                for (int c = 0; c < 9; c++) {
                    columns[c] = 3 * stacks[c / 3] + ORDERS[inside[c / 3]][c % 3];
                    digits[grid[top][columns[c]]] = (uint8_t)(c + 1);
                }
                for (int r = 0; r < 9; r++) first[r] = digits[grid[r][columns[0]]];
                /* The first digit of the top row is 1. Thus the top row is the first row. */
                sort_band(top / 3, first, rows);

                int smaller = 0;
                for (int r = 1; r < 9; r++) {
                    if (r == 3) sort_lower_bands(top / 3, first, rows + 3);
                    uint8_t line[9];
                    for (int c = 0; c < 9; c++) line[c] = digits[grid[rows[r]][columns[c]]];
                    if (!smaller) {
                        int difference = memcmp(line, best + 9 * r, 9);
                        if (difference > 0) break;
                        smaller = difference < 0;
                    }
                    if (smaller) memcpy(best + 9 * r, line, 9);
                }
            }
        }
    }
}

/* Write the canonical forms of `count` solutions. Each grid has 81 bytes. */
void canonical_forms(int64_t count, const uint8_t *solutions, uint8_t *forms)
{
    for (int64_t i = 0; i < count; i++) canonical_form(solutions + 81 * i, forms + 81 * i);
}
