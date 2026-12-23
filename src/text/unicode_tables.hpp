#pragma once

#include <cstdint>

namespace loom::text_internal {

// Unicode general-category helpers backed by generated range tables
// (src/text/unicode_tables.cpp).
bool is_unicode_letter(uint32_t cp);
bool is_unicode_number(uint32_t cp);
bool is_unicode_mark(uint32_t cp);
bool is_unicode_whitespace(uint32_t cp);

} // namespace loom::text_internal
