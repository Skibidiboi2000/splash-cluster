#include "TestChecks.hpp"
#include "TestRegistry.hpp"
#include "TestThreads.hpp"

#include <atomic>
#include <system_error>
#include <thread>
#include <utility>

using namespace splash;

namespace {

void testCreationFailureJoinsStartedThreads() {
  std::atomic<size_t> ran = 0;
  size_t creations = 0;
  const auto makeThread = [&](auto &&work) -> std::jthread {
    if (creations++ == 1)
      throw std::system_error(
          std::make_error_code(std::errc::resource_unavailable_try_again));
    return std::jthread(std::forward<decltype(work)>(work));
  };
  bool threw = false;
  try {
    splash::test::detail::atOnce(4, 2, [&](size_t) { ++ran; }, makeThread);
  } catch (const std::system_error &) {
    threw = true;
  }
  splash::test::require(threw, "the injected thread creation failure did not escape");
  splash::test::require(ran.load() == 4, "a started thread was destroyed joinable");
}

} // namespace

int main(int argc, char **argv) {
  static constexpr test::TestCase kTests[] = {
      {"testCreationFailureJoinsStartedThreads", testCreationFailureJoinsStartedThreads},
  };
  const test::TestGroup groups[] = {{"threads", kTests}};
  return test::runTests("thread-helper", groups, argc, argv);
}
