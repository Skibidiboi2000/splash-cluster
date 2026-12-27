#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <thread>
#include <vector>

namespace splash::test {

// Runs body(0) to body(count - 1) on every CPU core, then throws what the first of them that failed threw.
template <class F> void atOnce(size_t count, const F &body) {
  std::vector<std::exception_ptr> failures(count);
  std::atomic<size_t> next = 0;
  std::vector<std::thread> threads;
  for (size_t i = 0; i < std::min<size_t>(count, std::max(1U, std::thread::hardware_concurrency())); ++i)
    threads.emplace_back([&] {
      for (size_t at; (at = next++) < count;) {
        try {
          body(at);
        } catch (...) {
          failures[at] = std::current_exception();
        }
      }
    });
  for (std::thread &thread : threads)
    thread.join();
  for (const std::exception_ptr &failure : failures)
    if (failure) std::rethrow_exception(failure);
}

} // namespace splash::test
