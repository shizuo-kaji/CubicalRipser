# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Evaluate a fixed Wasserstein matching whose distances span extreme scales."""

import math

import torch


def _log_abs_difference(a, b):
    delta = a - b
    # Subtract first to retain small differences at large offsets. Halve first
    # only for opposite-sign endpoints whose finite difference overflows.
    half_delta = a * 0.5 - b * 0.5
    log_abs = torch.where(
        delta.isinf(), half_delta.abs().log() + math.log(2.0), delta.abs().log()
    )
    return delta, log_abs


class _MatchedDistance(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, diagonal, p, q, power):
        # Only matched coordinates cross devices. CPU also supports float64
        # when the input device (e.g. MPS) does not.
        a, b, bars = (v.to(device="cpu", dtype=torch.float64) for v in (x, y, diagonal))
        delta, log_abs = _log_abs_difference(a, b)
        largest_coord = log_abs.amax(dim=1, keepdim=True)
        point_sign = delta.sign()
        if math.isinf(q):
            correction = torch.zeros_like(largest_coord)
            # cdist gives every tied maximum the full gradient. Compare raw
            # magnitudes: adjacent floats can have identical logarithms.
            magnitude = torch.where(
                delta.isinf().any(dim=1, keepdim=True), (a * 0.5 - b * 0.5).abs(), delta.abs()
            )
            maximum = magnitude.amax(dim=1, keepdim=True)
            point_sign = point_sign.masked_fill(magnitude != maximum, 0.0)
        else:
            scaled = (log_abs - largest_coord) * q
            correction = torch.logsumexp(scaled, dim=1, keepdim=True)
            correction = correction.masked_fill(largest_coord.isneginf(), 0.0)

        gap, log_gap = _log_abs_difference(bars[:, 1], bars[:, 0])
        if power:
            # Evaluate r**p directly. For p=q, even a ground norm too large
            # for float64 leaves just the sum of its coordinate powers.
            ratio = p / q
            correction_p = (ratio * correction).masked_fill(correction == 0, 0.0)
            log_point_p = p * largest_coord + correction_p
            log_factor_p = math.log(2.0) * (ratio - p)
            log_diagonal_p = (p * log_gap + log_factor_p).masked_fill(gap == 0, -torch.inf)
            log_value = torch.logsumexp(torch.cat((log_point_p.flatten(), log_diagonal_p)), dim=0)

            log_point_grad = math.log(p) + (p - 1.0) * largest_coord + correction_p - correction
            if not math.isinf(q):
                log_point_grad = log_point_grad + (q - 1.0) * (log_abs - largest_coord)
            log_diagonal_grad = math.log(p) + (p - 1.0) * log_gap + log_factor_p
        else:
            log_point = largest_coord + correction / q
            log_factor = math.log(2.0) * (1.0 / q - 1.0)
            log_diagonal = (log_gap + log_factor).masked_fill(gap == 0, -torch.inf)
            log_costs = torch.cat((log_point.flatten(), log_diagonal))
            largest = log_costs.max() if log_costs.numel() else log_costs.new_zeros(())
            largest = largest.masked_fill(largest.isneginf(), 0.0)
            log_sum = torch.logsumexp(p * (log_costs - largest), dim=0)
            log_value = largest + log_sum / p
            # Compute log((r/W)**(p-1)) from the centered costs. Subtracting
            # two rounded logs first would lose the 1/k gradient of k tied
            # matches at very large p.
            common = log_sum / p - log_sum
            log_point_grad = (p - 1.0) * (log_point - largest) + common
            if not math.isinf(q):
                ground_grad = (q - 1.0) * (log_abs - largest_coord) + correction / q - correction
                log_point_grad = log_point_grad + ground_grad
            log_diagonal_grad = (p - 1.0) * (log_diagonal - largest) + common + log_factor
        ctx.save_for_backward(point_sign, log_point_grad, gap.sign(), log_diagonal_grad)
        return log_value.exp().to(x)

    @staticmethod
    def backward(ctx, grad_output):
        point_sign, log_point_grad, gap_sign, log_diagonal_grad = ctx.saved_tensors
        seed = grad_output.to(log_point_grad)

        def scaled_gradient(sign, log_grad):
            # Multiplying by the upstream gradient before exponentiation lets
            # a small seed offset a large coordinate derivative.
            value = (log_grad + seed.abs().log()).exp() * sign * seed.sign()
            return torch.where((sign != 0) & (seed != 0), value, 0.0)

        point_grad = scaled_gradient(point_sign, log_point_grad).to(grad_output)
        gap_grad = scaled_gradient(gap_sign, log_diagonal_grad).to(grad_output)
        return point_grad, -point_grad, torch.stack((-gap_grad, gap_grad), dim=1), None, None, None


def matched_distance(x, y, diagonal, p, q, power):
    """Return the selected matching's value and first derivative in the input dtype/device."""
    return _MatchedDistance.apply(x, y, diagonal, p, q, power)
