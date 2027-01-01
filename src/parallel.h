// SPDX-License-Identifier: LGPL-3.0-or-later
/* parallel.h

This file is part of CubicalRipser
Copyright 2017-2018 Takeki Sudo and Kazushi Ahara.
Modified by Shizuo Kaji

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more details.
You should have received a copy of the GNU Lesser General Public License along
with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#pragma once

// std::thread rather than OpenMP: mixing another libomp into a Python process
// that has already loaded one (via numpy/torch) is a known source of crashes.
// ph_2d.cpp runs its H0/H1 split through parallel_blocks too.

#include <algorithm>
#include <cfenv>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "interrupt.h"

namespace cubicalripser {

// Number of workers for a job of `n` items.
//   requested  1 -> always sequential (byte-for-byte the old code path)
//              0 -> auto: hardware concurrency, overridable by CRIPSER_NUM_THREADS
//             >1 -> that many, capped by hardware concurrency
// Returns 1 when the job is too small to pay for thread startup, so small
// inputs keep their current timing exactly.
inline unsigned worker_count(int requested, size_t n, size_t min_items_per_worker) {
  if (requested == 1 || n < 2 * min_items_per_worker) {
    return 1;
  }
  if (requested <= 0) {
    static const int env_threads = [] {
      const char *raw = std::getenv("CRIPSER_NUM_THREADS");
      if (raw == nullptr) return 0;
      const long parsed = std::strtol(raw, nullptr, 10);
      return (parsed > 0 && parsed < 4096) ? static_cast<int>(parsed) : 0;
    }();
    requested = env_threads;
  }
  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) {
    hw = 1;
  }
  const unsigned want =
      (requested <= 0) ? hw
                       : std::min(static_cast<unsigned>(requested), hw);
  const unsigned by_work = static_cast<unsigned>(n / min_items_per_worker);
  return std::max(1u, std::min(want, by_work));
}

// Split [0, n) into `workers` contiguous blocks and run fn(worker, begin, end).
// With one worker fn is invoked inline and no thread is created.
// An fn that calls check_interrupt gives its interrupt here too, so that the
// calling thread, the only one that can ask whether to stop, goes on asking
// while it waits for the others.
// The threads take over the floating-point environment of the caller, which on
// Windows a new thread does not: some libraries make it treat subnormal
// numbers as zero.
template <typename Fn>
void parallel_blocks(size_t n, unsigned workers, Fn &&fn, Interrupt *interrupt = nullptr) {
  if (n == 0) {
    return;
  }
  if (workers <= 1) {
    fn(0u, size_t{0}, n);
    return;
  }

  const size_t chunk = (n + workers - 1) / workers;
  std::vector<std::exception_ptr> errors(workers);
  std::mutex mutex;
  std::condition_variable done;
  unsigned finished = 0; // threads, counted only with an interrupt
  std::vector<std::thread> pool;
  pool.reserve(workers - 1);
  // The first block without a thread, when the system refuses one: it and
  // the blocks after it run here.  No block waits for another.
  unsigned spawned = workers;
  std::fenv_t environment;
  std::fegetenv(&environment);

  for (unsigned t = 1; t < workers; ++t) {
    const size_t begin = std::min(n, chunk * t);
    const size_t end = std::min(n, begin + chunk);
    if (begin >= end) {
      break;
    }
    // An exception escaping a std::thread calls std::terminate, which would
    // take the host Python process down; capture and rethrow after joining.
    // So would unwinding past the threads already started, were the
    // std::system_error of a refused thread let through.
    try {
      pool.emplace_back([&, t, begin, end] {
        std::fesetenv(&environment);
        try {
          fn(t, begin, end);
        } catch (...) {
          errors[t] = std::current_exception();
        }
        if (interrupt != nullptr) {
          const std::lock_guard<std::mutex> lock(mutex);
          ++finished;
          done.notify_one();
        }
      });
    } catch (...) {
      spawned = t;
      break;
    }
  }
  try {
    fn(0u, size_t{0}, std::min(n, chunk));
  } catch (...) {
    errors[0] = std::current_exception();
  }
  for (unsigned t = spawned; t < workers; ++t) {
    const size_t begin = std::min(n, chunk * t);
    const size_t end = std::min(n, begin + chunk);
    if (begin >= end) {
      break;
    }
    try {
      fn(t, begin, end);
    } catch (...) {
      errors[t] = std::current_exception();
    }
  }
  while (interrupt != nullptr) {
    {
      std::unique_lock<std::mutex> lock(mutex);
      if (done.wait_for(lock, std::chrono::milliseconds(100),
                        [&] { return finished == pool.size(); }))
        break;
    }
    try {
      interrupt->check();
    } catch (...) {
      errors[0] = std::current_exception(); // the others stop at their next call
      break;
    }
  }
  for (auto &thread : pool) {
    thread.join();
  }
  for (auto &error : errors) {
    if (error) {
      std::rethrow_exception(error);
    }
  }
}

// One stable LSD radix pass over [0, n).
//
// `digit_of(i)` yields the bucket of element i; `place(i, pos)` moves element i
// to destination slot pos.  Elements are visited in increasing i within each
// block, and block t's slice of a bucket is placed after every earlier block's,
// so the resulting permutation is exactly the one a single-threaded stable LSD
// pass produces -- for any worker count.
//
// `histogram` is caller-owned scratch of size workers * buckets; reusing it
// across passes keeps this allocation-free in the inner loop.
// Returns false when every item fell into a single bucket (so the scatter pass
// is skipped and the caller's source buffer is already sorted for this digit).
template <typename DigitOf, typename Place>
bool radix_pass(size_t n, unsigned buckets, unsigned workers,
                std::vector<uint32_t> &histogram, DigitOf digit_of,
                Place place, Interrupt *interrupt = nullptr) {
  constexpr size_t block = size_t{1} << 20; // between two looks at interrupt
  histogram.assign(static_cast<size_t>(workers) * buckets, 0u);

  // __restrict matters here: without it the compiler must assume the histogram
  // may alias the arrays that `place` writes to, and reloads the bucket cursor
  // on every element.  That alone costs ~10% on the single-threaded path.
  parallel_blocks(n, workers, [&](unsigned worker, size_t begin, size_t end) {
    uint32_t *__restrict counts =
        histogram.data() + static_cast<size_t>(worker) * buckets;
    for (size_t i = begin; i < end;) {
      check_interrupt(interrupt);
      for (const size_t stop = i + std::min(block, end - i); i < stop; ++i) {
        ++counts[digit_of(i)];
      }
    }
  }, interrupt);

  // Exclusive prefix sum in (bucket, worker) order.
  size_t offset = 0;
  for (unsigned bucket = 0; bucket < buckets; ++bucket) {
    size_t bucket_total = 0;
    for (unsigned worker = 0; worker < workers; ++worker) {
      uint32_t &slot = histogram[static_cast<size_t>(worker) * buckets + bucket];
      const uint32_t count = slot;
      bucket_total += count;
      slot = static_cast<uint32_t>(offset);
      offset += count;
    }
    if (bucket_total == n) {
      return false;
    }
  }

  parallel_blocks(n, workers, [&](unsigned worker, size_t begin, size_t end) {
    uint32_t *__restrict cursor =
        histogram.data() + static_cast<size_t>(worker) * buckets;
    for (size_t i = begin; i < end;) {
      check_interrupt(interrupt);
      for (const size_t stop = i + std::min(block, end - i); i < stop; ++i) {
        place(i, cursor[digit_of(i)]++);
      }
    }
  }, interrupt);
  return true;
}

} // namespace cubicalripser
