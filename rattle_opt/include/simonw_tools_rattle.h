/* SPDX-License-Identifier: MIT */
#ifndef SIMONW_TOOLS_RATTLE_H
#define SIMONW_TOOLS_RATTLE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Real-to-complex Hermitian unpack for half-size FFT output of length `h >= 1`:
 *   zr_len == zi_len == twr_len == twi_len == h
 *   out_r_len == out_i_len == h + 1
 * All buffers non-NULL and non-aliasing. Non-FMA IEEE-754 binary64 (0 ULP to JS).
 */
void simonw_r2c_unpack_base(
    const double* zr_ptr, size_t zr_len,
    const double* zi_ptr, size_t zi_len,
    const double* twr_ptr, size_t twr_len,
    const double* twi_ptr, size_t twi_len,
    double* out_r_ptr, size_t out_r_len,
    double* out_i_ptr, size_t out_i_len,
    size_t h);

void simonw_r2c_unpack_opt(
    const double* zr_ptr, size_t zr_len,
    const double* zi_ptr, size_t zi_len,
    const double* twr_ptr, size_t twr_len,
    const double* twi_ptr, size_t twi_len,
    double* out_r_ptr, size_t out_r_len,
    double* out_i_ptr, size_t out_i_len,
    size_t h);

/*
 * Inverse Hermitian conjugate-pack for one-sided spectrum of length `h + 1` (`h >= 1`):
 *   in_r_len == in_i_len == h + 1
 *   twr_len == twi_len == zr_len == zi_len == h
 * Produces conj(Z[0..h-1]) ready for forward ComplexFFT(h).
 */
void simonw_c2r_pack_conj_base(
    const double* in_r_ptr, size_t in_r_len,
    const double* in_i_ptr, size_t in_i_len,
    const double* twr_ptr, size_t twr_len,
    const double* twi_ptr, size_t twi_len,
    double* zr_ptr, size_t zr_len,
    double* zi_ptr, size_t zi_len,
    size_t h);

void simonw_c2r_pack_conj_opt(
    const double* in_r_ptr, size_t in_r_len,
    const double* in_i_ptr, size_t in_i_len,
    const double* twr_ptr, size_t twr_len,
    const double* twi_ptr, size_t twi_len,
    double* zr_ptr, size_t zr_len,
    double* zi_ptr, size_t zi_len,
    size_t h);

/*
 * Stockham radix-4 twiddled DIT stage (`q >= 1`, `m >= 1`, `n = q * 4 * m`):
 *   src_r_len == src_i_len == dst_r_len == dst_i_len == q * 4 * m
 *   tw{1,2,3}{r,i}_len == m
 * All buffers non-NULL and non-aliasing.
 */
void simonw_stockham_r4_stage_base(
    const double* src_r_ptr, size_t src_r_len,
    const double* src_i_ptr, size_t src_i_len,
    double* dst_r_ptr, size_t dst_r_len,
    double* dst_i_ptr, size_t dst_i_len,
    const double* tw1r_ptr, size_t tw1r_len,
    const double* tw1i_ptr, size_t tw1i_len,
    const double* tw2r_ptr, size_t tw2r_len,
    const double* tw2i_ptr, size_t tw2i_len,
    const double* tw3r_ptr, size_t tw3r_len,
    const double* tw3i_ptr, size_t tw3i_len,
    size_t q, size_t m);

void simonw_stockham_r4_stage_opt(
    const double* src_r_ptr, size_t src_r_len,
    const double* src_i_ptr, size_t src_i_len,
    double* dst_r_ptr, size_t dst_r_len,
    double* dst_i_ptr, size_t dst_i_len,
    const double* tw1r_ptr, size_t tw1r_len,
    const double* tw1i_ptr, size_t tw1i_len,
    const double* tw2r_ptr, size_t tw2r_len,
    const double* tw2i_ptr, size_t tw2i_len,
    const double* tw3r_ptr, size_t tw3r_len,
    const double* tw3i_ptr, size_t tw3i_len,
    size_t q, size_t m);

/*
 * Stockham radix-4 unit-twiddle fast stage (`m == 1`, `q >= 1`, `n = q * 4`):
 *   src_r_len == src_i_len == dst_r_len == dst_i_len == q * 4
 * Zero twiddle loads or multiplies.
 */
void simonw_stockham_r4_m1_stage_opt(
    const double* src_r_ptr, size_t src_r_len,
    const double* src_i_ptr, size_t src_i_len,
    double* dst_r_ptr, size_t dst_r_len,
    double* dst_i_ptr, size_t dst_i_len,
    size_t q);

#ifdef __cplusplus
}
#endif

#endif /* SIMONW_TOOLS_RATTLE_H */
