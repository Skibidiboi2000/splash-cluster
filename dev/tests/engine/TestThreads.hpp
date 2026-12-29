#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <thread>
#include <utility>
#include <vector>

namespace splash::test {
namespace detail {

template <class F, class MakeThread>
void atOnce(size_t count, size_t workers, const F &body, MakeThread makeThread) {
  std::vector<std::exception_ptr> failures(count);
  std::atomic<size_t> next = 0;
  std::vector<std::jthread> threads;
  for (size_t i = 0; i < std::min(count, workers); ++i) {
    threads.push_back(makeThread([&] {
      for (size_t at; (at = next++) < count;) {
        try {
          body(at);
        } catch (...) {
          failures[at] = std::current_exception();
        }
      }
    }));
  }
  for (std::jthread &thread : threads)
    thread.join();
  for (const std::exception_ptr &failure : failures)
    if (failure) std::rethrow_exception(failure);
}

} // namespace detail

template <class F> void atOnce(size_t count, const F &body) {
  detail::atOnce(count, std::max<size_t>(1, std::thread::hardware_concurrency()), body,
                 [](auto &&work) { return std::jthread(std::forward<decltype(work)>(work)); });
}

} // namespace splash::test
