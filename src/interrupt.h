// SPDX-License-Identifier: LGPL-3.0-or-later
/* interrupt.h

Stops a long computation when its caller asks for it (Ctrl-C in Python).

The computation calls check_interrupt between blocks of its work, on every
thread.  The thread that started it asks the caller about ten times a second
whether to stop, also while it waits for the others (parallel.h); once the answer is yes, every thread throws Interrupted at
its next call.  Without a caller to ask (the CLI and the C API), a call only
tests a pointer.

This file is part of CubicalRipser
Modified by Shizuo Kaji

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more details.
You should have received a copy of the GNU Lesser General Public License along
with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#pragma once

#include <atomic>
#include <chrono>
#include <exception>
#include <thread>

namespace cubicalripser {

struct Interrupted : std::exception {
  const char *what() const noexcept override { return "interrupted"; }
};

class Interrupt {
public:
  // requested() returns true to stop.  It is called only on the thread that
  // constructs this.
  explicit Interrupt(bool (*requested)()) : requested_(requested) {}

  void check() {
    if (stop_.load(std::memory_order_relaxed))
      throw Interrupted();
    if (std::this_thread::get_id() != owner_)
      return;
    const auto now = std::chrono::steady_clock::now();
    if (now - last_ < std::chrono::milliseconds(100))
      return;
    last_ = now;
    if (requested_()) {
      stop_.store(true, std::memory_order_relaxed);
      throw Interrupted();
    }
  }

private:
  bool (*const requested_)();
  const std::thread::id owner_ = std::this_thread::get_id();
  std::chrono::steady_clock::time_point last_ = std::chrono::steady_clock::now();
  std::atomic<bool> stop_{false};
};

inline void check_interrupt(Interrupt *interrupt) {
  if (interrupt != nullptr)
    interrupt->check();
}

} // namespace cubicalripser
