// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Vision bridge: the API layer calls this interface when a chat request
// contains image content. The implementation lives in src/bridge/vision_session.cpp
// and uses llama.cpp's libmtmd (tools/mtmd) plus the GGUF multimodal projector.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace xllama {

struct VisionRequest {
    // Prompt already rendered with the model's chat template. The media marker
    // must be present where the image belongs (mtmd_default_marker()).
    std::string prompt;
    // Encoded image bytes (PNG/JPEG). The implementation decodes them to RGB.
    std::vector<std::uint8_t> image;
    int max_tokens = 256;
};

struct VisionResult {
    bool ok = false;
    std::string text;
    std::string error;
};

// True when a multimodal model + mmproj is configured and loaded.
bool vision_available();

// Load the model + mmproj on first use. Returns false and fills |error| on failure.
bool vision_load(const std::string& gguf_path, const std::string& mmproj_path,
                 std::string* error);

// Run one image+text turn. Thread-safe only if the caller serialises calls.
bool vision_generate(const VisionRequest& request, VisionResult* result);

void vision_unload();

} // namespace xllama
