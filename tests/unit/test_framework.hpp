#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace loom_test {

inline int& fail_count() {
    static int c = 0;
    return c;
}

inline void check_impl(bool cond, const char* expr, const char* file, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", file, line, expr);
        ++fail_count();
    }
}

inline void check_near_impl(double a, double b, double tol, const char* file, int line) {
    if (std::fabs(a - b) > tol) {
        std::fprintf(stderr, "FAIL [%s:%d]: |%.8f - %.8f| > %.8f\n", file, line, a, b, tol);
        ++fail_count();
    }
}

} // namespace loom_test

#define CHECK(expr) ::loom_test::check_impl(static_cast<bool>(expr), #expr, __FILE__, __LINE__)
#define CHECK_NEAR(a, b, tol) ::loom_test::check_near_impl((a), (b), (tol), __FILE__, __LINE__)
#define TEST_MAIN_END() \
    do { \
        if (::loom_test::fail_count() != 0) { \
            std::fprintf(stderr, "%d check(s) failed\n", ::loom_test::fail_count()); \
            return 1; \
        } \
        std::printf("ALL CHECKS PASSED\n"); \
        return 0; \
    } while (0)
