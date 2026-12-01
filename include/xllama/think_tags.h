// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

#include <string_view>

namespace xllama {

// The same two delimiters, for every family.
//   LFM / Qwen / SmolLM3 / Gemma 4: "<" "think" ">", "<" "/" "think" ">"
//   Mistral / Ministral:          "[" "THINK" "]", "[" "/" "THINK" "]"
// Kept as token-concatenated literals: a reply that contains the literal
// opener must not be able to break a Markdown renderer, and the source must
// not contain the delimiter as a contiguous string.
inline constexpr std::string_view kThinkOpen = "<"
                                               "think"
                                               ">";
inline constexpr std::string_view kThinkClose = "<"
                                                "/"
                                                "think"
                                                ">";
inline constexpr std::string_view kThinkOpenUpper = "["
                                                    "THINK"
                                                    "]";
inline constexpr std::string_view kThinkCloseUpper = "["
                                                     "/"
                                                     "THINK"
                                                     "]";

} // namespace xllama